"""End-to-end CPU checks through real tiny native Qwen attention and cache."""
import copy
import importlib
import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
from looped_delta_ngram.memory.bidirectional_attention import BidirectionalExcessAttentionPool
from looped_delta_ngram.memory.excess_attention import AttentionSumCapture
from looped_delta_ngram.memory.v4 import TokenNormalizer
from looped_delta_ngram.memory.v6 import V6Config, V6Memory
from prepare_v6_model_manifest import compare_tokenizers, check_geometry, GEOMETRY, TOKENIZER_FILES
from v6_runtime import V6Runner


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


class CharacterTokenizer:
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(character)+3 for character in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(int(value)-3) if int(value) >= 3 else "" for value in ids)

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i+1) for i in range(len(text))]}

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "User: " + messages[0]["content"] + "\nAssistant: "

    def convert_ids_to_tokens(self, value):
        return self.decode([value])


def tiny_pilot(*, recompute=False, seed=148):
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        max_position_embeddings=2048, attention_dropout=0.0, eos_token_id=2, bos_token_id=1)
    config._attn_implementation = "sdpa"
    return FrozenQwenPilot(Qwen3ForCausalLM(config), CharacterTokenizer(), "cpu",
                           qa_checkpointing=recompute)


def tiny_runner(arm="R", *, recompute=False):
    pilot = tiny_pilot(recompute=recompute)
    memory = V6Memory(V6Config(hidden_size=16, row_dim=16, writer_width=12, head_dim=4,
                               buckets=1024, idf_enabled=False, c_max=3.0, epsilon=.03),
                       TokenNormalizer(pilot.tokenizer))
    memory.W1.add_module("excess_pool", BidirectionalExcessAttentionPool(torch.zeros(512, 512), .2, .2))
    capture = AttentionSumCapture(pilot.base.model, expected_layers=2,
                                   expected_query_heads=4, expected_kv_heads=2)
    return V6Runner(pilot, memory, arm=arm, attention_capture=capture, cache_sources=2)


def question():
    return {"id": "q", "question": "A?", "answer": "red", "kind": "memory",
            "needs_recall": True, "recall": ["A red key."]}


def test_empty_identity_and_native_cached_decode_match_full_forward():
    pilot = tiny_pilot()
    ids = pilot.ids("A red key")
    embeddings = pilot.embeddings(ids)
    with torch.no_grad():
        plain, _ = pilot.run_base(embeddings)
        zero, _ = pilot.run_base(embeddings, residual=torch.zeros(len(ids), 16))
        assert torch.equal(plain, zero)
        residual = torch.randn(len(ids), 16)*.03
        full, _ = pilot.run_base(embeddings, residual=residual)
        prefix, cache = pilot.run_base(embeddings[:-1], residual=residual[:-1])
        last, _ = pilot.run_base(embeddings[-1:], cache, residual=residual[-1:])
    torch.testing.assert_close(last[-1], full[-1], atol=1e-6, rtol=1e-5)
    assert not list(pilot.base.model.layers[1]._forward_pre_hooks)
    assert set(dict(pilot.named_children())) == {"base"}


def test_activation_recomputation_preserves_loss_and_residual_gradient():
    direct, recompute = tiny_pilot(), tiny_pilot(recompute=True)
    ids = direct.ids("A key")
    left = (torch.randn(len(ids), 16)*.1).requires_grad_()
    right = left.detach().clone().requires_grad_()
    target = torch.tensor([10, 11, 12, 13, 14])
    h1, _ = direct.run_base(direct.embeddings(ids), residual=left)
    h2, cache = recompute.run_base(recompute.embeddings(ids), residual=right)
    loss1 = torch.nn.functional.cross_entropy(direct.logit(h1), target)
    loss2 = torch.nn.functional.cross_entropy(recompute.logit(h2), target)
    loss1.backward()
    loss2.backward()
    torch.testing.assert_close(loss1, loss2, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(left.grad, right.grad, atol=1e-7, rtol=1e-5)
    assert cache is None and torch.count_nonzero(right.grad)
    assert all(p.grad is None and not p.requires_grad for p in recompute.base.parameters())
    assert not list(recompute.base.model.layers[1]._forward_pre_hooks)


@pytest.mark.parametrize("arm", ["R", "X"])
def test_source_writes_reach_both_pool_parameters_and_full_answer_supervision(arm):
    runner = tiny_runner(arm)
    before = {name: value.detach().clone() for name, value in runner.pilot.base.named_parameters()}
    try:
        blocks = [runner.pilot.ids("A red key."), runner.pilot.ids("A tall tree.")]
        state = runner.write_blocks(blocks)
        assert runner.memory_encoder_calls == 1
        loss = runner.question_loss(state, question())
        assert loss.action_supervised and loss.loss_sum is loss.full_loss_sum
        assert loss.action_loss_sum.requires_grad
        loss.loss_sum.backward()
        pool = runner.writer.excess_pool
        assert pool.rho_forward.grad is not None and pool.rho_forward.grad.abs() > 0
        assert pool.rho_backward.grad is not None and pool.rho_backward.grad.abs() > 0
        assert runner.writer.pool_score.weight.grad is None and not runner.writer.pool_score.weight.requires_grad
        assert all(parameter.grad is None for parameter in runner.pilot.base.parameters())
        for name, parameter in runner.pilot.base.named_parameters():
            assert torch.equal(before[name], parameter)
        answer = loss.format_diagnostics["answer_tokens"]
        assert answer["tokens"] == 3 and answer["excludes_eos"]
        assert answer["top1_correct"] <= answer["tokens"]
        if arm == "X":
            assert loss.target_tokens == 4
            assert answer["indices"] == [0, 1, 2]
        with pytest.raises(ValueError, match="every target token"):
            runner.question_loss(state, question(), action_supervised=False)
    finally:
        runner.close()


def test_readout_does_not_change_initial_writer_or_model_and_source_cache_is_safe():
    left, right = tiny_runner("R"), tiny_runner("X")
    try:
        assert left.prompt_text("A?") != right.prompt_text("A?")
        for name, tensor in left.writer.state_dict().items():
            assert torch.equal(tensor, right.writer.state_dict()[name])
        block = left.pilot.ids("A red key.")
        state = left.write_blocks([block])
        h_empty, _ = left.encode(block, left.empty())
        assert left.cache_hits == 1
        calls = left.encoder_calls
        h_memory, _ = left.encode(block, state)
        left.encode(block, state)
        assert left.encoder_calls == calls+2 and left.memory_encoder_calls == 2
        assert not h_empty.requires_grad and not h_memory.requires_grad
        assert set(dict(left.writer.named_parameters())) == set(dict(right.writer.named_parameters()))
    finally:
        left.close()
        right.close()


def test_tokenizer_identity_is_byte_exact_and_model_geometry_rejects_finetune_quantization(tmp_path):
    reference, candidate = tmp_path/"reference", tmp_path/"candidate"
    reference.mkdir()
    candidate.mkdir()
    for name in TOKENIZER_FILES:
        (reference/name).write_bytes(b"identical")
        (candidate/name).write_bytes(b"identical")
    assert compare_tokenizers(reference, candidate)["all_files_identical"]
    (candidate/"tokenizer_config.json").write_bytes(b"different chat template")
    assert compare_tokenizers(reference, candidate)["status"] == "mismatch"
    config = {**GEOMETRY, "architectures": ["Qwen3ForCausalLM"]}
    check_geometry(config)
    with pytest.raises(ValueError, match="unquantized"):
        check_geometry({**config, "quantization_config": {"quant_method": "awq"}})
    with pytest.raises(ValueError, match="geometry"):
        check_geometry({**config, "num_hidden_layers": 28})

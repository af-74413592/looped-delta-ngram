"""Independent causal-order and gradient audits of the assembled runner."""
from copy import deepcopy
from types import MethodType

import pytest
import torch
from torch.nn import functional as F

from bucket_delta.addressing import DictKeyFrequency, TokenNormalizer
from bucket_delta.backbone import FrozenQwen
from bucket_delta.config import MemoryConfig
from bucket_delta.features import SourceFeatures
from bucket_delta.memory import BucketMemory
from bucket_delta.runner import LossResult, MemoryRunner, plan_raw_episode
from bucket_delta.text import encode_target, question_prompt, target_text


class AuditTokenizer:
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def convert_ids_to_tokens(self, token_id):
        return chr(token_id)

    def get_vocab(self):
        return {chr(i): i for i in range(256)}

    def apply_chat_template(self, messages, **kwargs):
        return "Question:a\nAssistant:\n"

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if i != self.eos_token_id)


def tiny_runner(*, checkpoint_reader=False):
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    with torch.random.fork_rng():
        torch.manual_seed(40)
        config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, max_position_embeddings=256, eos_token_id=2, attention_dropout=0.)
        config._attn_implementation = "sdpa"
        backbone = FrozenQwen(Qwen3ForCausalLM(config), AuditTokenizer())
    memory_config = MemoryConfig(hidden_size=16, writer_width=4, head_dim=3,
        heads=2, value_dim=4, key_dim=3, buckets=101, cap_max=3., cap_frequency_scale=1.)
    pool = SourceFeatures(torch.zeros(9, 9), .2, .3)
    memory = BucketMemory(memory_config, TokenNormalizer(backbone.tokenizer),
                          DictKeyFrequency(10, {}), source_features=pool)
    with torch.no_grad():
        g = torch.Generator().manual_seed(91)
        memory.reader.up.weight.copy_(torch.randn(memory.reader.up.weight.shape, generator=g) * .1)
    return MemoryRunner(backbone, memory, source_prefix="P", write_block_tokens=8,
                        checkpoint_reader=checkpoint_reader, lm_head_chunk_tokens=3)


def test_source_observations_no_grad_but_pool_and_writer_train():
    runner = tiny_runner()
    calls = []
    native_forward = runner.backbone.forward

    def record_forward(*args, **kwargs):
        calls.append((torch.is_grad_enabled(), kwargs.get("capture_attention")))
        return native_forward(*args, **kwargs)

    runner.backbone.forward = record_forward
    state = runner.write_block(runner.memory.empty(), [97, 98, 97, 99])
    assert calls == [(False, True)]
    assert all(row.matrix.requires_grad for row in state.rows.values())
    result = runner.score_tokens(state, [97, 98, 97], [99, 2])
    result.loss.backward()
    assert calls[-1] == (True, False)
    assert runner.memory.source_features.rho_forward.grad.abs() > 0
    assert runner.memory.source_features.rho_backward.grad.abs() > 0
    assert runner.memory.reader.up.weight.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in runner.backbone.base.parameters())


def test_reader_checkpoint_replay_keeps_loss_all_memory_gradients_and_source_state():
    plain = tiny_runner(checkpoint_reader=False)
    recomputed = deepcopy(plain)
    recomputed.checkpoint_reader = True
    states, results = [], []
    for runner in (plain, recomputed):
        state = runner.write_sources(["aba", "cab"])
        snapshot = {key: value.matrix.detach().clone() for key, value in state.rows.items()}
        result = runner.score_tokens(state, [97, 98, 97], [99, 97, 2])
        result.loss.backward()
        for key, value in state.rows.items():
            torch.testing.assert_close(value.matrix.detach(), snapshot[key], atol=0, rtol=0)
        states.append(state)
        results.append(result)
    torch.testing.assert_close(results[0].loss, results[1].loss, atol=0, rtol=0)
    for (name, p), (_, q) in zip(plain.memory.named_parameters(), recomputed.memory.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-7, rtol=3e-6)
    assert not recomputed.backbone._inside_forward
    assert len(recomputed.backbone.base.model.layers[1]._forward_pre_hooks) == 1
    assert not recomputed.backbone.base.model.layers[0]._forward_pre_hooks
    assert recomputed.backbone._injector is None and recomputed.backbone._key_hidden is None


def test_joint_target_ce_includes_first_token_and_eos_at_correct_offsets():
    runner = tiny_runner()
    record = {"kind": "qa", "source_blocks": ["aba"], "question": {
        "question": "a?", "answer": "b", "needs_recall": True, "recall": ["aba"]}}
    actual = runner.qa_loss(record)
    prompt = question_prompt(runner.backbone.tokenizer, record["question"]["question"])
    encoded = encode_target(runner.backbone.tokenizer, prompt, target_text(record["question"]))
    prefix, targets = encoded["prompt_ids"], encoded["target_ids"]
    output, _ = runner._forward(actual.state, prefix + targets[:-1])
    gold = torch.tensor(targets)
    expected = F.cross_entropy(runner.backbone.logits(output.hidden[len(prefix)-1:]), gold, reduction="sum")
    assert actual.target_tokens == len(targets) and targets[-1] == runner.backbone.eos
    torch.testing.assert_close(actual.loss_sum, expected, atol=2e-5, rtol=2e-6)


def test_raw_event_stream_scores_before_current_write_and_skips_last_write():
    runner = object.__new__(MemoryRunner)
    runner.memory = type("Memory", (), {"empty": lambda self: (), "state_statistics": lambda self, state: {}})()
    runner.backbone = type("Backbone", (), {"eos": 2})()
    runner.write_block_tokens = 2
    actions = []

    def write(self, state, ids):
        ids = tuple(ids)
        actions.append(("write", state, ids))
        return state + ids

    def score(self, state, prefix, targets, *, prompt_scope):
        assert prompt_scope == "prefix_hits"
        targets = tuple(targets)
        actions.append(("score", state, tuple(prefix), targets))
        return LossResult(torch.tensor(float(len(targets)), requires_grad=True), len(targets), state, {"read_scopes": {}})

    runner.write_block = MethodType(write, runner)
    runner.score_tokens = MethodType(score, runner)
    episode = {"kind": "event_stream", "articles": [
        {"token_ids": [10, 11, 12, 13, 14]}, {"token_ids": [20, 21, 22, 23, 24]}]}
    result = runner.raw_loss({"episode": episode, "prediction_block_tokens": 3, "prefix_tokens": 2})
    assert [a[0] for a in actions] == ["write", "write", "write", "score", "write", "write", "score"]
    scores = [a for a in actions if a[0] == "score"]
    assert scores[0] == ("score", (10, 11, 12, 13, 14), (2,), (20, 21, 22))
    assert scores[1] == ("score", (10, 11, 12, 13, 14, 20, 21, 22), (21, 22), (23, 24))
    assert result.state == (10, 11, 12, 13, 14, 20, 21, 22)
    assert result.target_tokens == 5 and result.metrics["scored_blocks"] == 2


def test_document_plan_has_only_first_prediction_chunk_as_warmup():
    plan = plan_raw_episode({"kind": "document", "articles": [{"token_ids": list(range(9))}]},
                            prediction_block_tokens=4, prefix_tokens=2)
    assert [c["scored"] for c in plan] == [False, True, True]
    assert plan[1]["prefix_ids"] == (2, 3) and plan[2]["prefix_ids"] == (6, 7)
    assert plan[-1]["target_ids"] == (8,)


def test_raw_multi_chunk_loss_backpropagates_without_mutating_prior_read_graphs():
    runner = tiny_runner(checkpoint_reader=True)
    record = {"kind": "raw", "prediction_block_tokens": 3, "prefix_tokens": 2,
              "episode": {"kind": "document", "articles": [
                  {"token_ids": [97, 98, 97, 99, 97, 98, 97, 98]}]}}
    result = runner.raw_loss(record)
    assert result.target_tokens == 5 and result.metrics["scored_blocks"] == 2
    assert result.state.write_blocks == 2  # Warmup and middle chunk; never the final two tokens.
    result.loss.backward()
    assert runner.memory.reader.up.weight.grad.abs().sum() > 0
    assert runner.memory.reader.W1.weight.grad.abs().sum() > 0
    assert runner.memory.reader.W2.weight.grad.abs().sum() > 0
    assert runner.memory.reader.gate.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in runner.backbone.base.parameters())


def test_cached_generation_matches_full_replay_with_memory_queries():
    runner = tiny_runner()
    with torch.no_grad():
        state = runner.write_sources(["aba", "cab"])
    question = {"question": "a?"}
    cached = runner.generate(state, question, max_new_tokens=7, use_cache=True)
    replay = runner.generate(state, question, max_new_tokens=7, use_cache=False)
    assert cached == replay


def train_fixture_records():
    return [{"split": "train", "id": f"audit-{i}", "kind": "qa",
             "source_blocks": ["aba" if i == 0 else "cab"],
             "question": {"question": "a?", "answer": "b", "needs_recall": False}}
            for i in range(2)]


@pytest.mark.parametrize("bounded", [False, True])
def test_training_resume_matches_uninterrupted_optimizer_update(tmp_path, bounded):
    from bucket_delta.training import train_records
    settings = dict(steps=2, learning_rate=3e-4, weight_decay=.01,
                    gradient_clip=1., checkpoint_every=1)
    contract = {"schema": "audit", "records": [r["id"] for r in train_fixture_records()]}
    uninterrupted = tiny_runner(checkpoint_reader=True)
    interrupted = deepcopy(uninterrupted)
    resumed = deepcopy(uninterrupted)

    class InterruptedSchedule:
        def __len__(self):
            return 2
        def __getitem__(self, index):
            if index == 1:
                raise RuntimeError("audit simulated interruption between updates")
            return train_fixture_records()[index]

    full = train_records(uninterrupted, train_fixture_records(), tmp_path / "full",
                         settings=settings, contract=contract)
    if bounded:
        receipt = train_records(interrupted, InterruptedSchedule(), tmp_path / "resume",
                                settings=settings, contract=contract, stop_after_step=1)
        assert receipt["completed_steps"] == 1 and receipt["planned_steps"] == 2
        assert receipt["contract_sha256"] == full["contract_sha256"]
        assert not receipt["reached_planned_end"] and full["reached_planned_end"]
        assert not (tmp_path / "resume" / "step-000002.pt").exists()
    else:
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train_records(interrupted, InterruptedSchedule(), tmp_path / "resume",
                          settings=settings, contract=contract)
    restored = train_records(resumed, train_fixture_records(), tmp_path / "resume",
        settings=settings, contract=contract, resume=tmp_path / "resume" / "step-000001.pt")
    assert restored["start_step"] == 1 and restored["completed_steps"] == 2
    for name, value in uninterrupted.memory.state_dict().items():
        torch.testing.assert_close(value, resumed.memory.state_dict()[name], atol=0, rtol=0)
    full_payload = torch.load(full["checkpoint"], map_location="cpu", weights_only=True)
    resumed_payload = torch.load(restored["checkpoint"], map_location="cpu", weights_only=True)
    assert full_payload["optimizer"]["param_groups"] == resumed_payload["optimizer"]["param_groups"]
    for identifier, entries in full_payload["optimizer"]["state"].items():
        for name, value in entries.items():
            actual = resumed_payload["optimizer"]["state"][identifier][name]
            if torch.is_tensor(value):
                torch.testing.assert_close(value, actual, atol=0, rtol=0)
            else:
                assert value == actual
    assert all(p.grad is None and not p.requires_grad for p in resumed.backbone.base.parameters())


def test_training_rejects_unfrozen_backbone_before_creating_run(tmp_path):
    from bucket_delta.training import train_records
    runner = tiny_runner()
    next(runner.backbone.base.parameters()).requires_grad_(True)
    output = tmp_path / "must-not-create"
    with pytest.raises(ValueError, match="frozen"):
        train_records(runner, train_fixture_records(), output,
            settings=dict(steps=1, learning_rate=3e-4, weight_decay=.01,
                          gradient_clip=1., checkpoint_every=1), contract={"schema": "audit"})
    assert not output.exists()

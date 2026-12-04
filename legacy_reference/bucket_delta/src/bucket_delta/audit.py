"""Small, offline integration fixture; never a scientific model benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .addressing import DictKeyFrequency, TokenNormalizer
from .backbone import FrozenQwen
from .checkpoint import load_checkpoint
from .config import MemoryConfig
from .features import SourceFeatures
from .memory import BucketMemory
from .runner import MemoryRunner
from .training import JsonlSchedule, train_records


class CharacterTokenizer:
    """ASCII-only deterministic tokenizer for the random tiny CPU model."""
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        if any(ord(character) >= 128 for character in text):
            raise ValueError("the tiny audit uses ASCII text only")
        return [ord(character) for character in text]

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text),
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant:"

    def convert_ids_to_tokens(self, token_id):
        return chr(token_id)

    def get_vocab(self):
        return {chr(index): index for index in range(128)}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(chr(index) for index in ids if not skip_special_tokens or index != self.eos_token_id)


def tiny_runner(*, checkpoint_reader=True) -> MemoryRunner:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model_config = Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=1024, eos_token_id=2, attention_dropout=0.0)
        model_config._attn_implementation = "sdpa"
        backbone = FrozenQwen(Qwen3ForCausalLM(model_config), CharacterTokenizer())
    config = MemoryConfig(hidden_size=16, writer_width=12, head_dim=4, heads=2,
        value_dim=12, key_dim=4, buckets=1024, cap_max=4.0,
        cap_frequency_scale=0.1, budget=10.0)
    normalizer = TokenNormalizer(backbone.tokenizer)
    frequencies = DictKeyFrequency(1000, {}, vocabulary_sha256=normalizer.vocabulary_fingerprint())
    features = SourceFeatures(torch.zeros(160, 160), 0.1, 0.1, right_window=4)
    memory = BucketMemory(config, normalizer, frequencies, source_features=features)
    return MemoryRunner(backbone, memory, source_prefix="prefix:\n", write_block_tokens=64,
                        checkpoint_reader=checkpoint_reader, lm_head_chunk_tokens=32)


def tiny_records() -> list[dict]:
    question = {"question": "Where is Ada?", "answer": "Rome", "needs_recall": True,
                "recall": ["Ada lives in Rome."]}
    qa = {"id": "qa-ada", "split": "train", "kind": "qa",
          "source_blocks": ["Ada lives in Rome.", "Bob lives in Lima."], "question": question}
    text = "Ada lives in Rome. Bob lives in Lima. Ada lives in Rome."
    raw = {"id": "raw-ada", "split": "train", "kind": "raw", "prediction_block_tokens": 16,
        "prefix_tokens": 8, "episode": {"kind": "document", "articles": [
            {"id": "article", "token_ids": [ord(character) for character in text]}]}}
    return [qa, raw, {**qa, "id": "qa-ada-repeat"}, {**raw, "id": "raw-ada-repeat"}]


def run_cpu_audit(output_dir) -> dict:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("CPU audit requires a new output directory")
    output.mkdir(parents=True)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runner = tiny_runner()
        records = tiny_records()
        schedule_file = output / "schedule.jsonl"
        schedule_file.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        schedule = JsonlSchedule(schedule_file)
        base_before = {name: parameter.detach().clone() for name, parameter in runner.backbone.base.named_parameters()}
        state = runner.write_sources(records[0]["source_blocks"])
        ids = runner.backbone.ids("Ada lives in Rome.")
        _, read = runner._forward(state, ids)
        initial_norm = float(read.residual.detach().norm())
        if not bool(torch.isfinite(read.residual).all()) or initial_norm <= 0:
            raise AssertionError("initial written memory must produce finite nonzero residuals")
        first = runner.qa_loss(records[0])
        first.loss.backward()
        initial_head_gradient = float(runner.memory.reader.up.weight.grad.norm())
        if initial_head_gradient <= 0:
            raise AssertionError("value projection did not receive its first gradient")
        runner.memory.zero_grad(set_to_none=True)
        contract = {"schema": "bucket_delta_cpu_audit_v1", "schedule_sha256": schedule.sha256,
                    "seed": 17, "model": "random_tiny_qwen3_not_a_benchmark"}
        settings = {"steps": 4, "learning_rate": 3e-4, "weight_decay": .01,
                    "gradient_clip": 1., "checkpoint_every": 2}
        complete = train_records(runner, schedule, output / "complete", settings=settings, contract=contract)
        staged = tiny_runner()
        train_records(staged, schedule, output / "resumed", settings={**settings, "steps": 2}, contract=contract)
        resumed = tiny_runner()
        train_records(resumed, schedule, output / "resumed", settings=settings, contract=contract,
                      resume=output / "resumed" / "step-000002.pt")
        resume_exact = all(torch.equal(value, resumed.memory.state_dict()[name])
                           for name, value in runner.memory.state_dict().items())
        frozen = all(torch.equal(parameter, base_before[name])
                     for name, parameter in runner.backbone.base.named_parameters())
        if not resume_exact or not frozen:
            raise AssertionError("resume or backbone freeze audit failed")
        with torch.no_grad():
            learned_state = runner.write_sources(records[0]["source_blocks"])
            _, learned_read = runner._forward(learned_state, ids)
            nonzero = float(learned_read.residual.norm())
            generated_cached = runner.generate(learned_state, records[0]["question"], max_new_tokens=4)
            generated_full = runner.generate(learned_state, records[0]["question"], max_new_tokens=4, use_cache=False)
        if nonzero <= 0 or generated_cached["token_ids"] != generated_full["token_ids"]:
            raise AssertionError("learned read or generation cache equivalence failed")
        report = {"schema": "bucket_delta_cpu_audit_v1", "status": "passed", "device": "cpu",
            "model": "random tiny Qwen3; no pretrained model downloaded",
            "initial_residual_norm": initial_norm, "initial_value_head_gradient_norm": initial_head_gradient,
            "qa_updates": 2, "raw_updates": 2, "optimizer_resume_bitexact": resume_exact,
            "backbone_unchanged": frozen, "learned_residual_norm": nonzero,
            "cached_generation_equal": True, "checkpoint": complete["checkpoint"],
            "real_8b_run": False, "test_executed": False}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        torch.set_num_threads(threads)

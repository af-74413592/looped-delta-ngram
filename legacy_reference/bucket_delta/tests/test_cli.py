"""Real offline HF serialization through prepare, train and VAL CLI entrypoints."""
import json
import math
import os
from pathlib import Path

import pytest
import torch

from bucket_delta.addressing import TokenNormalizer
from bucket_delta.cli import main
from bucket_delta.training import JsonlSchedule, model_weight_identity


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    # These make an accidental attempt to fetch a remote model fail rather
    # than silently using the network in this local integration test.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    root = tmp_path / "model"
    root.mkdir()
    vocabulary = {word: index for index, word in enumerate([
        "[PAD]", "[UNK]", "[EOS]", "a", "b", "c", "source", "Question", ":",
        "Answer", "Recall", "Assistant", "where", "?", ".", "the", "is", "unknown"])}
    token_engine = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    token_engine.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=token_engine,
        unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
        chat_template="{{ messages[0]['content'] }}\nAssistant:\n",
        model_max_length=512)
    tokenizer.save_pretrained(root)
    with torch.random.fork_rng():
        torch.manual_seed(127)
        model_config = Qwen3Config(vocab_size=len(vocabulary), hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, max_position_embeddings=512,
            attention_dropout=0., eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False)
        model = Qwen3ForCausalLM(model_config)
        model.save_pretrained(root, safe_serialization=True, max_shard_size="10KB")
    assert (root / "model.safetensors.index.json").is_file()
    assert not (root / "model.safetensors").exists()
    pool_path = tmp_path / "pool.pt"
    torch.save({"schema": "bucket_delta_pool_v1", "baseline": torch.zeros(64, 64),
        "prefix_ids": tokenizer.encode("source", add_special_tokens=False),
        "kappa_forward_init": .1, "kappa_backward_init": .2}, pool_path)
    frequency_path = tmp_path / "frequencies.json"
    dump(frequency_path, {"schema": "bucket_delta_dictionary_frequency_v1", "documents": 10,
        "vocabulary_sha256": TokenNormalizer(tokenizer).vocabulary_fingerprint(), "entries": []})
    question = {"question": "where is a?", "needs_recall": True,
                "recall": ["a b a"], "answer": "b"}
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    record = {"kind": "qa", "source_blocks": ["a b a"], "question": question}
    dump(train_path, {**record, "split": "train", "id": "train-a"})
    dump(val_path, {**record, "split": "val", "id": "val-a"})
    config_path = tmp_path / "run.json"
    dump(config_path, {"schema": "bucket_delta_run_v1", "model_path": str(root),
        "pool_calibration": str(pool_path), "frequencies": str(frequency_path),
        "schedule": str(train_path), "require_8b": False, "model_dtype": "float32",
        "device": "cpu", "source_prefix": "source", "write_block_tokens": 8,
        "checkpoint_reader": True, "lm_head_chunk_tokens": 3,
        "memory": {"hidden_size": 16, "writer_width": 8, "head_dim": 4,
            "heads": 2, "value_dim": 8, "key_dim": 4, "buckets": 101,
            "cap_max": 3., "cap_frequency_scale": 1., "budget": 10., "seed": 17},
        "training": {"steps": 1, "learning_rate": 3e-4, "weight_decay": .01,
                     "gradient_clip": 1., "checkpoint_every": 1}})
    return {"root": tmp_path, "model": root, "config": config_path,
            "train": train_path, "val": val_path, "prepared": tmp_path / "prepared.json"}


def prepare(local_run):
    main(["prepare", "--config", str(local_run["config"]),
          "--output", str(local_run["prepared"])])
    return json.loads(local_run["prepared"].read_text(encoding="utf-8"))


def test_train_interleaves_and_resumes_validation_on_resident_runner(local_run, monkeypatch):
    import random
    from bucket_delta import evaluation
    config = json.loads(local_run["config"].read_text())
    config["training"].update(steps=3, checkpoint_every=2)
    dump(local_run["config"], config)
    record = json.loads(local_run["train"].read_text())
    local_run["train"].write_text("".join(json.dumps({**record,"id":f"train-{i}"})+"\n" for i in range(3)))
    plan = local_run["root"] / "plan.json"
    dump(plan, {"label":"fixed"})
    prepare(local_run)
    calls = []
    def evaluated(runner, records, **kw):
        assert not runner.memory.training and kw == {
            "generate":True,"max_new_tokens":256,"scoring_plan":{"label":"fixed"}}
        calls.append(id(runner))
        torch.rand(3)
        random.random()
        return [{"id":r["id"]} for r in records], {"questions":len(records)}
    monkeypatch.setattr(evaluation, "evaluate_records", evaluated)
    run = local_run["root"] / "interleaved"
    opts = ["train","--prepared",str(local_run["prepared"]),"--output",str(run),
            "--validation-data",str(local_run["val"]),"--validation-plan",str(plan)]
    main([*opts,"--stop-after-step","2"])
    main([*opts,"--resume",str(run/"step-000002.pt")])
    assert len(calls)==2
    assert sorted(p.name for p in (run/"validation").iterdir()) == ["step_000002","step_000003"]
    result = json.loads((run/"validation/step_000003/summary.json").read_text())
    assert result["checkpoint_step"]==3 and result["max_new_tokens"]==256 and result["split"]=="val"
    control = local_run["root"] / "plain"
    main(["train","--prepared",str(local_run["prepared"]),"--output",str(control)])
    def saved(directory):
        return torch.load(directory/"step-000003.pt",weights_only=False,map_location="cpu")
    tested, original = saved(run), saved(control)
    assert tested["content_sha256"] == original["content_sha256"]


def test_train_cli_keeps_full_contract_when_bounded(local_run):
    config = json.loads(local_run["config"].read_text(encoding="utf-8"))
    config["training"].update(steps=2, checkpoint_every=2)
    dump(local_run["config"], config)
    record = json.loads(local_run["train"].read_text(encoding="utf-8"))
    with local_run["train"].open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**record, "id": "train-b"}) + "\n")
    prepared = prepare(local_run)
    output = local_run["root"] / "train-bounded"
    options = ["train", "--prepared", str(local_run["prepared"]), "--output", str(output)]
    main([*options, "--stop-after-step", "1"])
    first = output / "step-000001.pt"
    assert first.is_file() and not (output / "step-000002.pt").exists()
    main([*options, "--resume", str(first)])
    segments = sorted((json.loads(path.read_text()) for path in output.glob("receipt-*.json")),
                      key=lambda receipt: receipt["start_step"])
    assert [(r["start_step"], r["completed_steps"], r["reached_planned_end"]) for r in segments] == [
        (0, 1, False), (1, 2, True)]
    for receipt in segments:
        checkpoint = torch.load(receipt["checkpoint"], weights_only=True)
        assert checkpoint["contract"]["config"]["training"]["steps"] == receipt["planned_steps"] == 2
        assert checkpoint["contract_sha256"] == receipt["contract_sha256"] == prepared["contract_sha256"]


@pytest.mark.parametrize("invalid", ["0", "12289"])
def test_train_cli_rejects_invalid_bound_before_model_loading(monkeypatch, tmp_path, invalid):
    from bucket_delta import cli, training

    monkeypatch.setattr(cli, "_prepared", lambda path: ({"training": {"steps": 12288}}, (), {}))
    monkeypatch.setattr(training, "build_runner", lambda *args, **kwargs: pytest.fail("model loaded"))
    with pytest.raises(ValueError, match="absolute step"):
        main(["train", "--prepared", "full.json", "--output", str(tmp_path), "--stop-after-step", invalid])


def test_real_local_cli_prepare_train_and_teacher_forced_evaluate(local_run):
    prepared = prepare(local_run)
    assert prepared["model_loaded"] is False
    identity = prepared["contract"]["model_weights"]
    assert len(identity) > 1 and all(name.endswith(".safetensors") for name in identity)
    output = local_run["root"] / "training"
    main(["train", "--prepared", str(local_run["prepared"]), "--output", str(output)])
    checkpoint = output / "step-000001.pt"
    assert checkpoint.is_file()
    receipts = list(output.glob("receipt-*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["completed_steps"] == 1 and receipt["test_executed"] is False
    rows = [json.loads(line) for line in Path(receipt["metrics"]).read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["step"] == 1 and math.isfinite(rows[0]["objective"])
    eval_output = local_run["root"] / "evaluation"
    argv = ["evaluate", "--prepared", str(local_run["prepared"]), "--checkpoint", str(checkpoint),
            "--data", str(local_run["val"]), "--output", str(eval_output), "--no-generate"]
    main(argv)
    summary = json.loads((eval_output / "summary.json").read_text())
    assert summary["checkpoint_step"] == 1 and summary["questions"] == 1
    assert summary["generation_count"] == 0 and summary["split"] == "val"
    assert summary["test_executed"] is False and math.isfinite(summary["memory_nll"])
    predictions = [json.loads(line) for line in (eval_output / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 1 and predictions[0]["generation"] is None
    before = (eval_output / "summary.json").read_bytes()
    with pytest.raises(FileExistsError, match="new output"):
        main(argv)
    assert (eval_output / "summary.json").read_bytes() == before

    # Exercise actual checkpoint/model reload through the natural-VAL CLI,
    # including its default 128-token segment protocol and artifact paths.
    drift_data = local_run["root"] / "drift.jsonl"
    dump(drift_data, {"id": "drift-a", "kind": "drift", "split": "val",
        "family": "tiny_fixture", "source_blocks": ["a b a"],
        "segments": [{"segment_index": 5, "token_ids": [3, 4, 3, 16] * 32}]})
    drift_output = local_run["root"] / "drift-evaluation"
    drift_argv = ["evaluate-drift", "--prepared", str(local_run["prepared"]),
        "--checkpoint", str(checkpoint), "--data", str(drift_data), "--output", str(drift_output)]
    main(drift_argv)
    drift_summary = json.loads((drift_output / "summary.json").read_text())
    assert drift_summary["checkpoint_step"] == 1 and drift_summary["split"] == "val"
    assert drift_summary["test_executed"] is False
    measured = drift_summary["global_token_weighted"]
    assert measured["segments"] == 1 and measured["tokens"] == 128
    assert measured["empty_hidden_exact"] and math.isfinite(measured["mean_kl_nats_per_token"])
    assert 0 <= measured["top1_flip_rate"] <= 1
    assert drift_summary["memory_readonly"] and drift_summary["natural_text_written"] is False
    assert drift_summary["write"]["write_events_measured"] > 0
    drift_rows = [json.loads(line) for line in (drift_output / "predictions.jsonl").read_text().splitlines()]
    assert len(drift_rows) == 1 and drift_rows[0]["segment_index"] == 5
    with pytest.raises(FileExistsError, match="new output"):
        main(drift_argv)


def test_prepared_train_rejects_modified_schedule_before_model_load(local_run, monkeypatch):
    from bucket_delta.backbone import FrozenQwen
    prepare(local_run)
    original = local_run["train"].read_text()
    local_run["train"].write_text(original.replace("train-a", "train-b"), encoding="utf-8")
    monkeypatch.setattr(FrozenQwen, "from_pretrained", lambda *a, **k: pytest.fail("loaded changed preparation"))
    output = local_run["root"] / "must-not-train"
    with pytest.raises(ValueError, match="changed"):
        main(["train", "--prepared", str(local_run["prepared"]), "--output", str(output)])
    assert not output.exists()


def test_schedule_line_hash_rejects_same_size_content_with_restored_mtime(local_run):
    path = local_run["train"]
    schedule = JsonlSchedule(path)
    old_stat = path.stat()
    original = path.read_bytes()
    changed = original.replace(b"train-a", b"train-b")
    assert len(changed) == len(original) and changed != original
    path.write_bytes(changed)
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    with pytest.raises(ValueError, match="changed"):
        schedule[0]


def test_prepared_train_binds_actual_weight_shard_bytes(local_run, monkeypatch):
    from bucket_delta.backbone import FrozenQwen
    prepared = prepare(local_run)
    original_identity = prepared["contract"]["model_weights"]
    shard = local_run["model"] / next(iter(original_identity))
    content = bytearray(shard.read_bytes())
    content[-1] ^= 1
    shard.write_bytes(content)
    current_identity = model_weight_identity(local_run["model"])
    assert current_identity[shard.name]["bytes"] == original_identity[shard.name]["bytes"]
    assert current_identity[shard.name]["sha256"] != original_identity[shard.name]["sha256"]
    monkeypatch.setattr(FrozenQwen, "from_pretrained", lambda *a, **k: pytest.fail("loaded changed weights"))
    output = local_run["root"] / "must-not-load"
    with pytest.raises(ValueError, match="changed"):
        main(["train", "--prepared", str(local_run["prepared"]), "--output", str(output)])
    assert not output.exists()


def test_prepare_rejects_ambiguous_index_and_single_weights(local_run):
    shards = model_weight_identity(local_run["model"])
    first = local_run["model"] / next(iter(shards))
    (local_run["model"] / "model.safetensors").write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="ambiguous"):
        prepare(local_run)
    assert not local_run["prepared"].exists()

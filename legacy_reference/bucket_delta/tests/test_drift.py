import copy
import json
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from bucket_delta.drift import (distribution_metrics, evaluate_drift_records,
    load_frozen_drift_records, validate_pool, _canonical)


def test_distribution_matches_frozen_precision_direction_and_argmax():
    off = torch.tensor([[4., 1., -2.], [0., 1., 3.]], dtype=torch.bfloat16)
    on = torch.tensor([[1., 4., -2.], [0., 1., 3.]], dtype=torch.bfloat16)
    measured = distribution_metrics(off, on)
    logp, logq = F.log_softmax(off.float(), -1), F.log_softmax(on.float(), -1)
    expected = (logp.exp() * (logp - logq)).sum(-1, dtype=torch.float64)
    assert measured["kl_sum"] == float(expected.sum())
    assert measured["top1_flips"] == 1 and measured["tokens"] == 2
    assert distribution_metrics(off, off)["kl_sum"] == 0


def _record():
    return {"id": "ada", "world_id": "ada", "kind": "drift", "split": "val",
        "family": "test_fixture", "source_blocks": ["Ada lives in Rome."],
        "segments": [{"segment_index": 7, "token_ids": list(map(ord, "Ada lives in Rome."))}]}


def test_real_tiny_qwen_drift_empty_parity_then_nonzero_and_readonly(monkeypatch):
    from bucket_delta.audit import tiny_runner
    runner = tiny_runner()
    with torch.no_grad():
        runner.memory.reader.up.weight.zero_()
        runner.memory.reader.up.bias.zero_()
    sample = _record()
    count = len(sample["segments"][0]["token_ids"])
    rows, summary = evaluate_drift_records(runner, [sample], expected_segment_tokens=count)
    assert rows[0]["empty_hidden_exact"]
    assert summary["global_token_weighted"]["kl_sum"] == 0
    assert summary["global_token_weighted"]["tokens"] == count  # Includes final input position.
    with torch.no_grad():
        runner.memory.reader.up.weight.normal_(std=.5)
    source_calls = []
    original = runner.write_sources
    def write(blocks):
        source_calls.append(blocks)
        return original(blocks)
    monkeypatch.setattr(runner, "write_sources", write)
    parameters = {name: p.clone() for name, p in runner.memory.named_parameters()}
    rows, summary = evaluate_drift_records(runner, [sample], expected_segment_tokens=count)
    assert summary["global_token_weighted"]["kl_sum"] > 0
    assert source_calls == [sample["source_blocks"]]
    assert summary["memory_readonly"] and not summary["natural_text_written"]
    assert summary["global_token_weighted"]["any_hit_rate"] > 0
    assert all(torch.equal(p, parameters[name]) for name, p in runner.memory.named_parameters())
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(split="test"),
    lambda r: r["segments"].append(r["segments"][0]),
    lambda r: r["segments"][0].update(token_ids=[-1]),
])
def test_bad_drift_rejected_before_model_or_source_access(mutation):
    sample = _record()
    mutation(sample)
    with pytest.raises(ValueError):
        evaluate_drift_records(None, [sample], expected_segment_tokens=18)


def test_frozen_pool_plan_identity_no_resampling_and_val_boundary(tmp_path):
    pool = np.arange(384, dtype=np.int32).reshape(3, 128)
    path = tmp_path / "validation.npy"
    np.save(path, pool)
    manifest = {"outputs": {"validation.npy": {"bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}},
        "validation": {"segments": 3, "tokens": 384}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, receipt = validate_pool(path, manifest_path)
    world = {"id": "world", "group_id": "group", "family": "babi_qa1", "split": "val", "blocks": ["source"]}
    plan = {"schema": "v5_natural_drift_plan_v1", "dataset_sha256": "dataset", "pool_sha256": receipt["sha256"],
        "pool_manifest_sha256": receipt["manifest_sha256"], "pool_segments": 3, "segment_tokens": 128,
        "total_segments": 2, "total_tokens": 256,
        "worlds": [{"world_id": "world", "group_id": "group", "family": "babi_qa1",
                    "world_sha256": _canonical(world), "segment_indices": [2, 0]}]}
    plan["plan_sha256"] = _canonical(plan)
    records = load_frozen_drift_records(plan, [world], loaded, receipt, dataset_sha256="dataset")
    assert [s["segment_index"] for s in records[0]["segments"]] == [2, 0]
    assert records[0]["segments"][0]["token_ids"] == pool[2].tolist()
    changed = {**world, "split": "test"}
    with pytest.raises(ValueError, match="identity|isolation"):
        load_frozen_drift_records(plan, [changed], loaded, receipt, dataset_sha256="dataset")
    with path.open("ab") as handle:
        handle.write(b"extra")
    with pytest.raises(ValueError, match="SHA"):
        validate_pool(path, manifest_path)

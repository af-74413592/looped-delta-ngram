"""Frozen natural-VAL probes: KL(base || memory), never writing probe text.

The numerical protocol matches eval_v4/v5_natural_drift: FP32 log-softmax and
products, FP64 reduction, all observed-token next-token distributions (including
the final position), token-weighted aggregates and exact empty/base parity.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .evaluation import _range_diagnostics, aggregate_write_metrics

THRESHOLDS = {"mean_kl_nats_per_token": .01, "top1_flip_rate": .05}


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pool(path, manifest_path):
    """Bind the held-out validation.npy bytes and shape to its frozen manifest."""
    path, manifest_path = Path(path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("outputs", {}).get("validation.npy")
    digest = _file_hash(path)
    if not expected or path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
        raise ValueError("validation pool bytes/SHA differ from its manifest")
    pool = np.load(path, mmap_mode="r", allow_pickle=False)
    if (pool.ndim != 2 or pool.shape[1] != 128 or pool.dtype != np.int32
            or len(pool) != manifest["validation"]["segments"]
            or pool.size != manifest["validation"]["tokens"] or np.any(pool < 0)):
        raise ValueError("validation pool must have the manifest's int32 [segments,128] shape")
    return pool, {"sha256": digest, "manifest_sha256": _file_hash(manifest_path),
                  "segments": len(pool), "tokens": int(pool.size), "segment_tokens": 128}


def load_frozen_drift_records(plan, worlds, pool, pool_receipt, *, dataset_sha256):
    """Consume already chosen VAL worlds/segments, without reselection.

    The caller reads original worlds without rewriting their dictionaries and
    supplies the hash of that original JSONL. Test-only supplemental plans are
    rejected. Paired variants may intentionally reuse a segment across worlds.
    """
    if plan.get("schema") not in ("v5_natural_drift_plan_v1", "v6_natural_drift_plan_v2",
                                   "bucket_delta_natural_drift_plan_v1"):
        raise ValueError("unsupported validation drift plan")
    if plan.get("plan_sha256") != _canonical({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("drift plan digest differs")
    if (plan.get("dataset_sha256") != dataset_sha256
            or plan.get("pool_sha256") != pool_receipt["sha256"]
            or plan.get("pool_manifest_sha256") != pool_receipt["manifest_sha256"]
            or plan.get("pool_segments") != len(pool) or plan.get("segment_tokens") != 128):
        raise ValueError("drift plan data/pool identity differs")
    indexed = {world["id"]: world for world in worlds}
    if len(indexed) != len(worlds):
        raise ValueError("duplicate world id")
    train_groups = {world.get("group_id") for world in worlds if world.get("split") == "train"}
    records, seen = [], set()
    for item in plan["worlds"]:
        world = indexed[item["world_id"]]
        if (world.get("split") != "val" or world.get("group_id") in train_groups
                or world["id"] in seen or _canonical(world) != item.get("world_sha256")
                or any(world.get(key) != item.get(key) for key in ("group_id", "family"))):
            raise ValueError("drift world identity or train/VAL isolation differs")
        seen.add(world["id"])
        indices = item["segment_indices"]
        if (not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < len(pool) for i in indices)):
            raise ValueError("invalid or duplicate natural segment index")
        records.append({"id": world["id"], "world_id": world["id"], "split": "val", "kind": "drift",
            "source_blocks": world["blocks"], "group_id": world["group_id"], "family": world["family"],
            "plan_sha256": plan["plan_sha256"],
            "segments": [{"segment_index": i, "token_ids": [int(t) for t in pool[i]]} for i in indices]})
    if (sum(len(record["segments"]) for record in records) != plan["total_segments"]
            or plan["total_segments"] * 128 != plan["total_tokens"]):
        raise ValueError("drift plan omitted its frozen token budget")
    return records


def distribution_metrics(reference_logits, candidate_logits):
    """Exact numerical counterpart of the frozen distribution_metrics."""
    if reference_logits.ndim != 2 or reference_logits.shape != candidate_logits.shape or not len(reference_logits):
        raise ValueError("distribution logits require the same nonempty [positions,vocabulary] shape")
    reference_log = F.log_softmax(reference_logits.float(), dim=-1)
    candidate_log = F.log_softmax(candidate_logits.float(), dim=-1)
    per_token = (reference_log.exp() * (reference_log - candidate_log)).sum(-1, dtype=torch.float64)
    if not bool(torch.isfinite(per_token).all()):
        raise FloatingPointError("nonfinite natural-text drift")
    return {"tokens": len(per_token), "kl_sum": float(per_token.sum()), "kl_max": float(per_token.max()),
            "top1_flips": int((reference_logits.argmax(-1) != candidate_logits.argmax(-1)).sum())}


def _state_digest(state):
    digest = hashlib.sha256()
    digest.update(repr({key: value for key, value in vars(state).items() if key != "rows"}).encode())
    for row_id, row in sorted(state.rows.items()):
        digest.update(repr((row_id, row.key, row.blocks, row.cap, row.frequency)).encode())
        for value in (row.matrix, row.occupancy, row.score, row.mask):
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def aggregate(rows):
    tokens = sum(row["tokens"] for row in rows)
    if not tokens:
        raise ValueError("empty drift result")
    kl = sum(row["base_to_memory"]["kl_sum"] for row in rows)
    flips = sum(row["base_to_memory"]["top1_flips"] for row in rows)
    return {"segments": len(rows), "tokens": tokens, "kl_sum": kl,
        "mean_kl_nats_per_token": kl / tokens, "max_token_kl": max(row["base_to_memory"]["kl_max"] for row in rows),
        "top1_flips": flips, "top1_flip_rate": flips / tokens,
        "empty_hidden_exact": all(row["empty_hidden_exact"] for row in rows),
        "any_hit_rate": sum(row["read"]["hit_positions"] for row in rows) / tokens}


def _prepare(records, expected_segment_tokens):
    prepared, ids = [], set()
    for record in records:
        if record.get("kind") != "drift" or record.get("split") != "val":
            raise ValueError("natural drift accepts kind='drift', split='val' only")
        identifier, blocks, segments = record.get("id"), record.get("source_blocks"), record.get("segments")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("drift worlds require unique nonempty occurrence ids")
        if not isinstance(blocks, list) or any(not isinstance(block, str) for block in blocks):
            raise ValueError("drift source_blocks must be strings")
        if not isinstance(segments, list) or not segments:
            raise ValueError("drift requires fixed natural segments")
        indices = set()
        for segment in segments:
            index, tokens = segment.get("segment_index"), segment.get("token_ids")
            if type(index) is not int or index < 0 or index in indices:
                raise ValueError("duplicate or invalid segment index within world")
            if (not isinstance(tokens, list) or not tokens
                    or any(type(t) is not int or not 0 <= t < 2**31 for t in tokens)
                    or len(tokens) != expected_segment_tokens):
                raise ValueError("natural segment tokens differ from the declared length")
            indices.add(index)
        ids.add(identifier)
        prepared.append(record)
    if not prepared:
        raise ValueError("natural drift input is empty")
    return prepared


@torch.no_grad()
def evaluate_drift_records(runner, records, *, expected_segment_tokens=128, thresholds=None):
    """Return segment rows and summary; natural tokens are read-only probes."""
    if type(expected_segment_tokens) is not int or expected_segment_tokens < 1:
        raise ValueError("expected segment length must be positive")
    records = _prepare(records, expected_segment_tokens)
    thresholds = dict(THRESHOLDS if thresholds is None else thresholds)
    if set(thresholds) != set(THRESHOLDS) or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in thresholds.values()):
        raise ValueError("invalid drift review thresholds")
    parameters = list(runner.backbone.base.parameters()) + list(runner.memory.parameters())
    versions = [parameter._version for parameter in parameters]
    rows, by_family, write_records = [], defaultdict(list), []
    for record in records:
        if hasattr(runner, "reset_write_metrics"):
            runner.reset_write_metrics()
        state = runner.write_sources(record["source_blocks"])
        before = _state_digest(state)
        writes = runner.write_metrics() if hasattr(runner, "write_metrics") else {}
        write_records.append(writes)
        for segment in record["segments"]:
            ids = segment["token_ids"]
            base = runner.backbone.forward(ids).hidden
            empty, _ = runner._forward(runner.memory.empty(), ids)
            if not torch.equal(base, empty.hidden):
                raise RuntimeError("empty memory changed hidden states on a natural segment")
            populated, read = runner._forward(state, ids)
            total = {"kl_sum": 0., "kl_max": float("-inf"), "top1_flips": 0}
            # The historical protocol projects at most 32 token positions at a time.
            for start in range(0, len(ids), 32):
                part = distribution_metrics(runner.backbone.logits(base[start:start + 32]),
                    runner.backbone.logits(populated.hidden[start:start + 32]))
                total["kl_sum"] += part["kl_sum"]
                total["kl_max"] = max(total["kl_max"], part["kl_max"])
                total["top1_flips"] += part["top1_flips"]
            if before != _state_digest(state):
                raise RuntimeError("natural evaluation changed stored memory")
            row = {"world_id": record.get("world_id", record["id"]), "id": record["id"],
                "group_id": record.get("group_id"), "family": record.get("family", "unspecified"),
                "segment_index": segment["segment_index"], "tokens": len(ids),
                "segment_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
                "empty_hidden_exact": True, "base_to_memory": total,
                "read": _range_diagnostics(read, 0, len(ids)), "write": writes}
            rows.append(row)
            by_family[row["family"]].append(row)
    if versions != [parameter._version for parameter in parameters]:
        raise RuntimeError("read-only drift evaluation changed model parameters")
    metrics = aggregate(rows)
    return rows, {"schema": "bucket_delta_natural_drift_v1", "split": "val",
        "global_token_weighted": metrics, "by_family": {k: aggregate(v) for k, v in sorted(by_family.items())},
        "parameters_unchanged": True, "memory_readonly": True, "natural_text_written": False,
        "write": aggregate_write_metrics(write_records),
        "review_thresholds": thresholds,
        "within_sample_review_thresholds": all(metrics[key] <= value for key, value in thresholds.items()),
        "threshold_interpretation": "finite-sample engineering review flags, not a global guarantee or checkpoint selector",
        "metric_contract": "KL(base || memory); FP32 log-softmax/products, FP64 reduction; next-token distribution after every observed token",
        "plan_sha256": sorted({record["plan_sha256"] for record in records if record.get("plan_sha256")}),
        "optimizer_steps": 0, "test_executed": False}

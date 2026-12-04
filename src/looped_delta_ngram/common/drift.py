"""Frozen natural-VAL probes: KL(base || memory), never writing probe text.

The numerical protocol uses FP32 log-softmax and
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

from ..compat.artifacts import is_natural_drift_plan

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
    if not is_natural_drift_plan(plan):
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

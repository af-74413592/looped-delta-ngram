"""Freeze a small, grouped V6-family diagnostic sample without opening TEST.

Only the separately hashed TRAIN and VAL projections are read. The source
records, their IDs, question labels and blocks remain byte-for-byte intact.
This does not create a formal V7 training manifest, schedule or mixture quota.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v75_simple_diagnostic_sample_v1"
WORLD_SCHEMA = "v5_curriculum_world_v1"
FAMILIES = ("simple_color", "broad_color", "multi_attribute", "many_fact", "latest_value")
VARIANTS = ("base", "counterfactual", "absent")
DEFAULT_GROUPS = {"train": 20, "val": 5}


def selection_hash(seed, split, family, group_id):
    payload = json.dumps([seed, split, family, group_id], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _select_projection(path, expected, *, split, groups_per_family, seed):
    """Hash all bytes, but retain payloads only for the lowest-ranked groups."""
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"source {split} projection size differs from manifest")
    selected = {family: {} for family in FAMILIES}
    seen_groups, seen_ids = {}, set()
    counts, sha, byte_count = Counter(), hashlib.sha256(), 0
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            sha.update(raw)
            byte_count += len(raw)
            if not raw.strip():
                raise ValueError(f"blank source row at {split}:{line_number}")
            world = json.loads(raw)
            if world.get("split") != split:
                raise ValueError(f"source projection contains a non-{split} world")
            family = world.get("family")
            if family not in FAMILIES:
                continue
            if world.get("schema") != WORLD_SCHEMA:
                raise ValueError("simple family source schema differs")
            group, identifier, variant = world["group_id"], world["id"], world["variant"]
            if not isinstance(group, str) or not group or not isinstance(identifier, str) or not identifier:
                raise ValueError("simple family requires stable group and world IDs")
            if variant not in VARIANTS or identifier in seen_ids:
                raise ValueError("unknown variant or duplicate source world ID")
            seen_ids.add(identifier)
            if group not in seen_groups:
                seen_groups[group] = {"family": family, "variants": set()}
                rank = (selection_hash(seed, split, family, group), group)
                pool = selected[family]
                if len(pool) < groups_per_family:
                    pool[group] = {"rank": rank, "rows": {}}
                else:
                    worst = max(pool, key=lambda item: pool[item]["rank"])
                    if rank < pool[worst]["rank"]:
                        del pool[worst]
                        pool[group] = {"rank": rank, "rows": {}}
            info = seen_groups[group]
            if info["family"] != family or variant in info["variants"]:
                raise ValueError("source group spans families or repeats a variant")
            info["variants"].add(variant)
            counts[family] += 1
            if group in selected[family]:
                selected[family][group]["rows"][variant] = (raw, world, line_number)
    actual_sha = sha.hexdigest()
    if byte_count != expected["bytes"] or actual_sha != expected["sha256"]:
        raise ValueError(f"source {split} projection hash differs from manifest")
    if any(info["variants"] != set(VARIANTS) for info in seen_groups.values()):
        raise ValueError("source simple group is missing a required variant")
    rows, group_records = [], []
    for family in FAMILIES:
        pool = selected[family]
        if len(pool) != groups_per_family:
            raise ValueError(f"insufficient {split} groups for {family}")
        for group, item in sorted(pool.items(), key=lambda pair: pair[1]["rank"]):
            records = [item["rows"][variant] for variant in VARIANTS]
            rows.extend(records)
            group_records.append({"family": family, "group_id": group,
                "selection_sha256": item["rank"][0],
                "world_ids": [world["id"] for _, world, _ in records],
                "variants": list(VARIANTS),
                "source_lines": [line for _, _, line in records],
                "questions": sum(len(world["questions"]) for _, world, _ in records)})
    return rows, group_records, seen_groups, {"path": str(path.resolve()),
        "bytes": byte_count, "sha256": actual_sha, "verified": True,
        "eligible_worlds_by_family": dict(counts),
        "eligible_groups_by_family": dict(Counter(info["family"] for info in seen_groups.values()))}


def prepare(source_dir, out, *, seed=17, train_groups=20, val_groups=5):
    source_dir, out = Path(source_dir), Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace diagnostic sample: " + str(out))
    if type(seed) is not int or any(type(n) is not int or n <= 0 for n in (train_groups, val_groups)):
        raise ValueError("seed must be an integer and group counts must be positive integers")
    manifest_path = source_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    parent = json.loads(manifest_bytes)
    if parent.get("status") != "complete":
        raise ValueError("source manifest must be complete")
    files = parent.get("files", {})
    splits, groups, sources, all_groups = {}, {}, {}, {}
    requested = {"train": train_groups, "val": val_groups}
    for split, amount in requested.items():
        filename = split + ".jsonl"
        if filename not in files:
            raise ValueError("source manifest lacks separate TRAIN/VAL projections")
        splits[split], groups[split], all_groups[split], sources[split] = _select_projection(
            source_dir / filename, files[filename], split=split, groups_per_family=amount, seed=seed)
    if set(all_groups["train"]) & set(all_groups["val"]):
        raise ValueError("source simple mother group crosses TRAIN and VAL")
    # Validate the complete input before creating any output artifact.
    out.mkdir(parents=True)
    outputs, counts = {}, {}
    for split, records in splits.items():
        target = out / (split + ".jsonl")
        payload = b"".join(raw if raw.endswith(b"\n") else raw + b"\n" for raw, _, _ in records)
        target.write_bytes(payload)
        worlds = [world for _, world, _ in records]
        questions = [question for world in worlds for question in world["questions"]]
        counts[split] = {"mother_groups": len(groups[split]), "worlds": len(worlds),
            "questions": len(questions),
            "worlds_by_family": dict(Counter(world["family"] for world in worlds)),
            "questions_by_family": dict(Counter(world["family"] for world in worlds for _ in world["questions"])),
            "questions_by_kind": dict(Counter(question["kind"] for question in questions)),
            "worlds_by_variant": dict(Counter(world["variant"] for world in worlds))}
        outputs[target.name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    manifest = {"schema": SCHEMA, "status": "complete", "seed": seed,
        "data_role": "independent_diagnostic_sample", "formal_training": False,
        "world_schema_preserved": WORLD_SCHEMA, "families": list(FAMILIES),
        "groups_per_family": requested, "selected_groups": groups,
        "selection": "ascending SHA256 of compact UTF-8 JSON [seed, split, family, group_id], tie-break group_id; retain every base/counterfactual/absent variant",
        "source_manifest": {"path": str(manifest_path.resolve()),
            "sha256": hashlib.sha256(manifest_bytes).hexdigest()},
        "source_worlds_sha256_declared": files.get("worlds.jsonl", {}).get("sha256"),
        "source_worlds_opened": False, "test_opened": False,
        "verified_source_projections": sources, "counts": counts, "files": outputs,
        "record_changes": "none; selected source JSONL records copied verbatim",
        "training_schedule_created": False, "formal_mixture_changed": False,
        "limitations": ["Small grouped TRAIN/VAL sample, not a held-out TEST evaluation.",
            "No model filtering, tokenizer, GPU, optimizer update or checkpoint was used.",
            "No formal training allocation or runtime frequency-pressure claims are implied."]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/v5_rerun_20261102")
    parser.add_argument("--out", type=Path, default=ROOT / "data/v75_simple_20261112")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-groups", type=int, default=DEFAULT_GROUPS["train"])
    parser.add_argument("--val-groups", type=int, default=DEFAULT_GROUPS["val"])
    args = parser.parse_args(argv)
    result = prepare(args.source_dir, args.out, seed=args.seed,
                     train_groups=args.train_groups, val_groups=args.val_groups)
    print(json.dumps({"status": result["status"], "out": str(args.out.resolve()),
                      "counts": result["counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

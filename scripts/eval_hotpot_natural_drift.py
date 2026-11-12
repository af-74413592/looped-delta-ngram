"""Read-only HotpotQA drift additions; the frozen V5 protocol stays untouched.

V5 is an explicitly post-hoc supplement drawn from the frozen HotpotQA TEST
occurrences. V6 adds HotpotQA VAL worlds to the seven original memory families.
Both use the original natural-validation distribution metric implementation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch

import eval_v5_natural_drift as original
from eval_v5_curriculum import verify_plan as verify_generation_plan
from train_v4_e01 import tensor_hash, dump
from train_v5_curriculum import load_worlds, state_fingerprint


V5_PROFILE = "v5_supplemental_hotpot_test"
V6_PROFILE = "v6_preregistered_with_hotpot_val"
PLAN_SCHEMAS = {V5_PROFILE: "v5_hotpot_test_supplement_plan_v1",
                V6_PROFILE: "v6_natural_drift_plan_v2"}
EVAL_SCHEMAS = {V5_PROFILE: "v5_hotpot_test_supplement_evaluation_v1",
                V6_PROFILE: "v6_natural_drift_evaluation_v2"}
HOTPOT_FAMILY = "hotpotqa"
FROZEN_TEST_FILE_SHA256 = "3dac448f3dd7f7cab60cd50606ce29c8abf231fede153125d06c93dac9d0e82d"
THRESHOLDS = original.THRESHOLDS
canonical = original.canonical
file_sha = original.file_sha
validate_pool = original.validate_pool
evaluate_segment = original.evaluate_segment
aggregate = original.aggregate


def load_frozen_test_plan(path):
    """Production V5 runs accept the exact original 6,024-occurrence test plan."""
    if file_sha(path) != FROZEN_TEST_FILE_SHA256:
        raise ValueError("V5 supplement requires the original frozen test plan bytes")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_plan(worlds, dataset_sha256, pool_receipt, *, profile=V6_PROFILE,
              seed=17, test_plan=None):
    if profile not in PLAN_SCHEMAS:
        raise ValueError("unknown drift profile")
    if seed != 17 or type(seed) is not int:
        raise ValueError("drift addition retains the fixed seed 17")
    indexed = {world["id"]: world for world in worlds}
    if len(indexed) != len(worlds):
        raise ValueError("duplicate source world ID")
    prior = original.make_plan(worlds, dataset_sha256, pool_receipt, seed=seed)
    source_test = None
    eligible = None
    if profile == V5_PROFILE:
        if test_plan is None:
            raise ValueError("V5 supplement requires the frozen test plan")
        verify_generation_plan(test_plan, worlds, dataset_sha256=dataset_sha256, split="test")
        hotpot_items = [item for item in test_plan["items"]
                       if indexed[item["world_id"]]["family"] == HOTPOT_FAMILY]
        eligible = {item["world_id"] for item in hotpot_items}
        if (len(eligible) != len(hotpot_items)
                or len(eligible) != test_plan["counts"]["hotpot_questions"]):
            raise ValueError("frozen test HotpotQA occurrence/world count differs")
        source_test = {"plan_sha256": test_plan["plan_sha256"],
                       "content_sha256": canonical(test_plan),
                       "eligible_hotpot_worlds": len(eligible)}
    elif test_plan is not None:
        raise ValueError("V6 validation drift does not use the test plan")

    split = "test" if profile == V5_PROFILE else "val"
    families = (HOTPOT_FAMILY,) if profile == V5_PROFILE else (*original.FAMILIES, HOTPOT_FAMILY)
    selected = []
    for family in families:
        groups = defaultdict(list)
        for world in worlds:
            if (world["split"] == split and world["variant"] == "base"
                    and world["family"] == family
                    and (eligible is None or world["id"] in eligible)):
                groups[world["group_id"]].append(world)
        if len(groups) < original.WORLD_COUNT_PER_FAMILY:
            raise ValueError("not enough held-out groups for " + family)
        chosen = sorted(groups, key=lambda group: canonical([seed, "drift/group", family, group]))[:2]
        for group in chosen:
            world = min(groups[group], key=lambda item: canonical([seed, "drift/world", item["id"]]))
            selected.append({"world_id": world["id"], "group_id": group, "family": family,
                             "world_sha256": canonical(world)})
    indices = original.segment_indices(pool_receipt["segments"], len(selected), original.SEGMENTS_PER_WORLD)
    for item, assigned in zip(selected, indices):
        item["segment_indices"] = assigned
    if profile == V6_PROFILE:
        old_ids = [item["world_id"] for item in prior["worlds"]]
        if [item["world_id"] for item in selected[:-2]] != old_ids:
            raise RuntimeError("the seven original family/world selections changed")

    value = {"schema": PLAN_SCHEMAS[profile], "profile": profile, "seed": seed,
        "registration": "posthoc_supplement" if profile == V5_PROFILE else "before_v6_training",
        "dataset_sha256": dataset_sha256, "source_world_split": split,
        "families": list(families), "worlds_per_family": 2,
        "segments_per_world": original.SEGMENTS_PER_WORLD, "worlds": selected,
        "pool_sha256": pool_receipt["sha256"], "pool_manifest_sha256": pool_receipt["manifest_sha256"],
        "pool_segments": pool_receipt["segments"], "segment_tokens": 128,
        "total_segments": len(selected) * original.SEGMENTS_PER_WORLD,
        "total_tokens": len(selected) * original.SEGMENTS_PER_WORLD * 128,
        "selection": "hash-ranked held-out base source groups, one hash-ranked world per group; globally evenly spaced unique natural-validation segments interleaved by world",
        "source_test_plan": source_test, "original_v5_plan_sha256": prior["plan_sha256"],
        "replaces_frozen_v5_result": False, "selection_uses_results": False,
        "checkpoint": "best.pt", "thresholds": dict(THRESHOLDS),
        "threshold_role": "engineering review flags on this finite sample; not a global guarantee, training stop, or checkpoint selector",
        "metrics": prior["metrics"],
        "natural_segment_assignment": "same integer-spacing rule; recomputed for the new total world count, not paired to the original V5 segment assignment",
        "limits": ["natural validation segments only; no natural text is written into memory",
                   "two source groups per included family are a finite diagnostic, not a bound for all memories or the largest HotpotQA world",
                   "V5 supplement is post-hoc, uses test worlds, and is reported separately from the frozen V5 protocol" if profile == V5_PROFILE else
                   "V6 retains the original seven family/world selections, adds two HotpotQA validation worlds, and changes natural-segment assignment"],
        "sources": {name: file_sha(Path(__file__).with_name(name)) for name in
                    ("eval_hotpot_natural_drift.py", "eval_v5_natural_drift.py", "eval_v4_natural_drift.py", "eval_v5_curriculum.py")}}
    return {**value, "plan_sha256": canonical(value)}


def verify_plan(plan, worlds, dataset_sha256, pool_receipt, *, test_plan=None):
    profile = plan.get("profile")
    if (profile not in PLAN_SCHEMAS or plan.get("schema") != PLAN_SCHEMAS[profile]
            or plan.get("plan_sha256") != canonical({k: v for k, v in plan.items() if k != "plan_sha256"})):
        raise ValueError("HotpotQA drift plan schema or hash differs")
    expected = make_plan(worlds, dataset_sha256, pool_receipt, profile=profile,
                         seed=plan["seed"], test_plan=test_plan)
    if expected != plan:
        raise ValueError("HotpotQA drift plan differs from fixed data, source, pool or selection")
    indexed = {world["id"]: world for world in worlds}
    train_groups = {world["group_id"] for world in worlds if world["split"] == "train"}
    groups, indices = set(), set()
    for item in plan["worlds"]:
        world = indexed[item["world_id"]]
        if (world["split"] != plan["source_world_split"] or world["variant"] != "base"
                or world["group_id"] in train_groups or world["group_id"] in groups
                or canonical(world) != item["world_sha256"]):
            raise ValueError("drift source world identity or train isolation differs")
        groups.add(world["group_id"])
        for index in item["segment_indices"]:
            if type(index) is not int or not 0 <= index < pool_receipt["segments"] or index in indices:
                raise ValueError("natural segment repeated or out of range")
            indices.add(index)
    return indexed


@torch.no_grad()
def evaluate(runner, worlds, runtime, plan, pool, pool_receipt, out, *, test_plan=None):
    indexed = verify_plan(plan, worlds, runtime["dataset_sha256"], pool_receipt, test_plan=test_plan)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    start = time.monotonic()
    writer_before = tensor_hash(runner.writer.state_dict().items())
    versions = {name: value._version for name, value in runner.pilot.base.named_parameters()}
    writer_ids = {id(value) for value in runner.writer.parameters()}
    addons = [(name, value) for name, value in runner.pilot.named_parameters()
              if not name.startswith("base.") and id(value) not in writer_ids]
    addons_before = tensor_hash(addons)
    manifest = {"schema": EVAL_SCHEMAS[plan["profile"]], "status": "running", "runtime": runtime,
        "plan_sha256": plan["plan_sha256"], "plan": plan, "pool": pool_receipt,
        "writer_sha256": writer_before, "optimizer_steps": 0, "selection_uses_results": False,
        "replaces_frozen_v5_result": False}
    dump(out / "manifest.json", manifest)
    rows, by_family, by_world = [], defaultdict(list), defaultdict(list)
    with (out / "segments.jsonl").open("x", encoding="utf-8") as handle:
        for item in plan["worlds"]:
            state = runner.write_world(indexed[item["world_id"]]).detach()
            before = state_fingerprint(state)
            for index in item["segment_indices"]:
                row = evaluate_segment(runner, state, pool[index], index)
                row.update(world_id=item["world_id"], group_id=item["group_id"], family=item["family"])
                if state_fingerprint(state) != before:
                    raise RuntimeError("natural evaluation modified stored memory")
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
                by_family[item["family"]].append(row)
                by_world[item["world_id"]].append(row)
            print(json.dumps({"event": "drift_world_complete", "world_id": item["world_id"],
                              "segments": len(rows), "seconds": time.monotonic() - start}), flush=True)
    if (versions != {name: value._version for name, value in runner.pilot.base.named_parameters()}
            or writer_before != tensor_hash(runner.writer.state_dict().items())
            or addons_before != tensor_hash(addons)):
        raise RuntimeError("read-only natural evaluation modified parameters")
    if len(rows) != plan["total_segments"] or sum(row["tokens"] for row in rows) != plan["total_tokens"]:
        raise RuntimeError("natural evaluation did not finish its frozen budget")
    metrics = aggregate(rows)
    summary = {**manifest, "status": "complete", "parameters_unchanged": True,
        "memory_readonly": True, "global_token_weighted": metrics,
        "by_family": {name: aggregate(values) for name, values in sorted(by_family.items())},
        "by_world": {name: {**aggregate(values), "family": indexed[name]["family"],
            "source_blocks": len(indexed[name]["blocks"]),
            "hotpot_type": indexed[name].get("metadata", {}).get("type")}
            for name, values in sorted(by_world.items())},
        "review_thresholds": plan["thresholds"],
        "within_sample_review_thresholds": metrics["empty_hidden_exact"] and all(
            metrics[name] <= ceiling for name, ceiling in plan["thresholds"].items()),
        "threshold_interpretation": plan["threshold_role"],
        "raw_sha256": file_sha(out / "segments.jsonl"), "seconds": time.monotonic() - start}
    dump(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PLAN_SCHEMAS), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--test-plan", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.profile == V5_PROFILE and args.test_plan is None:
        parser.error("V5 supplement requires --test-plan for the original frozen test worlds")
    if args.profile == V6_PROFILE and not args.prepare_only:
        parser.error("V6 evaluation uses eval_v6_campaign.py after selected-checkpoint verification")
    pool, pool_receipt = validate_pool(args.pool, args.pool_manifest)
    test_plan = load_frozen_test_plan(args.test_plan) if args.test_plan else None
    if args.prepare_only:
        worlds, manifest = load_worlds(args.dataset)
        plan = make_plan(worlds, manifest["dataset_sha256"], pool_receipt, profile=args.profile, test_plan=test_plan)
        verify_plan(plan, worlds, manifest["dataset_sha256"], pool_receipt, test_plan=test_plan)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        with args.plan.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2)
            handle.write("\n")
        print(json.dumps({"status": "plan_frozen", "plan_sha256": plan["plan_sha256"],
                          "worlds": len(plan["worlds"]), "tokens": plan["total_tokens"]}), flush=True)
        return
    if not all((args.run, args.data_manifest, args.out)):
        parser.error("V5 evaluation requires --run, --data-manifest and --out")
    from eval_v5_curriculum import reconstruct_selected
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("profile") != args.profile:
        raise ValueError("drift profile differs from frozen plan")
    runner, worlds, runtime = reconstruct_selected(args.run, args.dataset, args.data_manifest, device=args.device)
    try:
        result = evaluate(runner, worlds, runtime, plan, pool, pool_receipt, args.out, test_plan=test_plan)
        print(json.dumps({"status": result["status"], "global": result["global_token_weighted"],
                          "within_sample_review_thresholds": result["within_sample_review_thresholds"]}), flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()

"""Compile one complete pass of the frozen V6 simple TRAIN sample for V7.5.

Every source question is used exactly once. Batches contain either four memory
questions or three memory questions plus one absent question, from four distinct
mother groups of one family. No label, source record, or validation file is edited.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

from prepare_v75_simple_sample import ROOT, FAMILIES, VARIANTS, SCHEMA as SAMPLE_SCHEMA, WORLD_SCHEMA
from v7_text_contract import target_text


SCHEMA = "v75_extra_train_component_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _rank(seed, namespace, *parts):
    return digest([seed, namespace, *parts])


def _verified_worlds(sample_dir):
    manifest_path = sample_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema") != SAMPLE_SCHEMA or manifest.get("status") != "complete"
            or manifest.get("data_role") != "independent_diagnostic_sample"
            or manifest.get("formal_training") is not False or manifest.get("test_opened") is not False):
        raise ValueError("expected the frozen independent V6 simple diagnostic sample")
    train_path = sample_dir / "train.jsonl"
    train_bytes = train_path.read_bytes()
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    declared = manifest.get("files", {}).get("train.jsonl", {})
    if declared != {"bytes": len(train_bytes), "sha256": train_sha}:
        raise ValueError("simple TRAIN bytes differ from source manifest")
    worlds = [json.loads(line) for line in train_bytes.splitlines()]
    expected_groups = {item["group_id"] for item in manifest["selected_groups"]["train"]}
    heldout_groups = {item["group_id"] for item in manifest["selected_groups"]["val"]}
    expected_worlds = {identifier for item in manifest["selected_groups"]["train"] for identifier in item["world_ids"]}
    if expected_groups & heldout_groups:
        raise ValueError("simple source mother group crosses TRAIN and VAL")
    seen_worlds, seen_refs, groups, variants = set(), set(), set(), defaultdict(set)
    for world in worlds:
        if (world.get("schema") != WORLD_SCHEMA or world.get("split") != "train"
                or world.get("family") not in FAMILIES or world.get("variant") not in VARIANTS
                or world.get("difficulty") != FAMILIES.index(world["family"])):
            raise ValueError("simple component requires original TRAIN family/schema/difficulty")
        identifier, group = world["id"], world["group_id"]
        if identifier in seen_worlds or group in heldout_groups:
            raise ValueError("duplicate world or held-out mother in TRAIN component")
        seen_worlds.add(identifier)
        groups.add(group)
        key = (world["family"], group)
        if world["variant"] in variants[key]:
            raise ValueError("simple mother group repeats a source variant")
        variants[key].add(world["variant"])
        if not isinstance(world.get("blocks"), list) or not world["blocks"] or any(
                not isinstance(block, str) or not block.strip() for block in world["blocks"]):
            raise ValueError("source blocks must remain nonempty public text")
        if not isinstance(world.get("questions"), list) or not world["questions"]:
            raise ValueError("source world requires questions")
        for question in world["questions"]:
            if any(not isinstance(question.get(field), str) or not question[field].strip()
                   for field in ("id", "question", "answer")):
                raise ValueError("source question requires ID, text and answer")
            pair = identifier, question["id"]
            if pair in seen_refs:
                raise ValueError("duplicate source world/question reference")
            seen_refs.add(pair)
            absent = world["variant"] == "absent"
            if (question.get("kind") != ("absent" if absent else "memory")
                    or question.get("needs_recall") is not (not absent)
                    or (absent and (question["answer"] != "unknown" or question.get("recall") != []))):
                raise ValueError("simple source labels disagree with the original variant")
            for arm in ("R", "X"):
                target_text(question, arm=arm)
    if seen_worlds != expected_worlds or groups != expected_groups or any(
            value != set(VARIANTS) for value in variants.values()):
        raise ValueError("simple source is not the complete frozen TRAIN mother-group selection")
    if len(worlds) != manifest["counts"]["train"]["worlds"] or len(seen_refs) != manifest["counts"]["train"]["questions"]:
        raise ValueError("simple TRAIN counts differ from the source manifest")
    return worlds, {"source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_manifest_bytes": len(manifest_bytes), "train_path": str(train_path.resolve()),
        "train_sha256": train_sha, "train_bytes": len(train_bytes),
        "source_sample_schema": SAMPLE_SCHEMA, "source_data_role": manifest["data_role"],
        "source_world_schema_preserved": WORLD_SCHEMA,
        "training_groups": len(groups), "validation_groups_excluded": len(heldout_groups),
        "validation_used_for_training": False, "test_opened": False}


def make_batches(worlds, *, seed=17):
    if seed != 17:
        raise ValueError("V7.5 simple batching requires seed 17")
    memory, absent = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for world in worlds:
        family, group = world["family"], world["group_id"]
        for question in world["questions"]:
            reference = {"world_id": world["id"], "question_id": question["id"]}
            if question["kind"] == "memory":
                memory[family][group].append(reference)
            elif question["kind"] == "absent":
                absent[family].append((group, reference))
            else:
                raise ValueError("the original simple sample has no common questions")
    batches = []
    for family in FAMILIES:
        queues = {group: deque(sorted(refs, key=lambda ref: (
            _rank(seed, "simple-memory-order", family, ref["world_id"], ref["question_id"]),
            ref["world_id"], ref["question_id"]))) for group, refs in memory[family].items()}
        negatives = sorted(absent[family], key=lambda pair: (
            _rank(seed, "simple-absent-order", family, pair[1]["world_id"], pair[1]["question_id"]),
            pair[1]["world_id"], pair[1]["question_id"]))
        memories = sum(map(len, queues.values()))
        if memories < 3 * len(negatives) or (memories - 3 * len(negatives)) % 4:
            raise ValueError("source counts cannot form exact 3M1A/4M batches without repeats or relabeling")
        family_batches = []

        def draw_memories(amount, excluded):
            selected, used = [], set(excluded)
            for _ in range(amount):
                candidates = [group for group, queue in queues.items() if queue and group not in used]
                if not candidates:
                    raise ValueError("insufficient distinct mother groups for a complete simple batch")
                group = min(candidates, key=lambda item: (-len(queues[item]),
                    _rank(seed, "simple-group-tie", family, item), item))
                selected.append(queues[group].popleft())
                used.add(group)
            return selected

        for group, reference in negatives:
            family_batches.append(draw_memories(3, {group}) + [reference])
        while any(queues.values()):
            family_batches.append(draw_memories(4, set()))
        for batch in family_batches:
            batch.sort(key=lambda ref: (_rank(seed, "simple-within-batch", family,
                ref["world_id"], ref["question_id"]), ref["world_id"], ref["question_id"]))
        family_batches.sort(key=lambda batch: (_rank(seed, "simple-family-batch", family, batch), digest(batch)))
        batches.extend(family_batches)
    return batches


def prepare(sample_dir, out, *, seed=17):
    sample_dir, out = Path(sample_dir), Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace V7.5 component: " + str(out))
    worlds, provenance = _verified_worlds(sample_dir)
    batches = make_batches(worlds, seed=seed)
    indexed = {(world["id"], question["id"]): (world, question)
               for world in worlds for question in world["questions"]}
    exposed, family_counts, shape_counts = Counter(), Counter(), Counter()
    for batch in batches:
        pairs = [(ref["world_id"], ref["question_id"]) for ref in batch]
        resolved = [indexed[pair] for pair in pairs]
        if (len(batch) != 4 or len({world["group_id"] for world, _ in resolved}) != 4
                or len({world["family"] for world, _ in resolved}) != 1
                or len({world["difficulty"] for world, _ in resolved}) != 1):
            raise AssertionError("simple update is not four distinct same-family mothers")
        exposed.update(pairs)
        family_counts[resolved[0][0]["family"]] += 1
        kinds = Counter(question["kind"] for _, question in resolved)
        shape_counts["3M1A" if kinds == {"memory": 3, "absent": 1} else "4M"] += 1
    if set(exposed) != set(indexed) or any(value != 1 for value in exposed.values()):
        raise AssertionError("simple component must expose every original TRAIN question exactly once")
    provenance.update(seed=seed, full_sample_once=True, labels_changed=False,
        raw_world_objects_changed=False, four_distinct_mother_groups_per_batch=True,
        sampling="within each family, form one 3M1A batch per absent question using three other mother groups; drain largest remaining memory groups with seed17 SHA ties; then form 4M batches; all questions used once",
        counts={"worlds": len(worlds), "questions": len(indexed), "updates": len(batches),
            "updates_by_family": dict(family_counts), "updates_by_shape": dict(shape_counts),
            "questions_by_kind": dict(Counter(q["kind"] for _, q in indexed.values()))})
    component = {"schema": SCHEMA, "name": "v6_simple", "kind": "simple", "worlds": worlds,
                 "batches": batches, "provenance": provenance}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(component, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    return component


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=ROOT / "data/v75_simple_20261112")
    parser.add_argument("--out", type=Path, default=ROOT / "data/v75_simple_20261112/component.json")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    component = prepare(args.sample_dir, args.out, seed=args.seed)
    print(json.dumps({"out": str(args.out.resolve()), "schema": component["schema"],
        "counts": component["provenance"]["counts"], "source_manifest_sha256": component["provenance"]["source_manifest_sha256"]}))


if __name__ == "__main__":
    main()

"""CPU contracts for the new V7 test and the separate paired drift report.

Plans consume already frozen source worlds and measured reference trajectories.
They neither synthesize filler nor choose checkpoints/soft-read thresholds.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path


TEST_SCHEMA = "v7_grouped_test_plan_v1"
DRIFT_SCHEMA = "v7_filled_small_world_drift_plan_v1"
DRIFT_FAMILIES = ("controlled_relation_time", "babi_qa1", "babi_qa2")
F_BANDS = ("F_le_5", "F_gt_5_le_10", "F_gt_10_le_20", "F_gt_20")
V6_SELECTED_STEPS = {"R": 51237, "X": 40326}
# Verified in results/v6_20261103/final_verified_20261104.json, not chosen
# using any new-input result. Relocated identical files remain valid.
V6_CHECKPOINT_SHA256 = {
    "R": "29b965467ee620f93fc2975807d2767304042b661b90e6c9bc370b4ec6f6fc7c",
    "X": "fc09b2baae775e305c1ad68991a85856fcfe978cadbfd8e61043c968cfa7e7b1",
}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _seal(value):
    return {**value, "plan_sha256": canonical(value)}


def verify_digest(plan):
    if plan.get("plan_sha256") != canonical({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("frozen evaluation plan digest differs")


def _index(worlds):
    indexed, split_by_group = {}, {}
    for world in worlds:
        if world["id"] in indexed:
            raise ValueError("duplicate source world ID")
        indexed[world["id"]] = world
        groups = [world["group_id"], *world.get("metadata", {}).get("dependency_group_ids", [])]
        for group in groups:
            if group in split_by_group and split_by_group[group] != world["split"]:
                raise ValueError("a source/dependency group crosses splits")
            split_by_group[group] = world["split"]
        if len({q["id"] for q in world["questions"]}) != len(world["questions"]):
            raise ValueError("duplicate question ID within source world")
    return indexed


def load_evaluation_worlds(path, *, require_train=False):
    """Read formal expanded V7 test worlds or the untouched historical V5 file."""
    path = Path(path)
    if require_train:
        raise ValueError("evaluation loading cannot require or select training worlds")
    with path.open(encoding="utf-8") as handle:
        first = next((json.loads(line) for line in handle if line.strip()), None)
    if first is not None and first.get("schema") == "v5_curriculum_world_v1":
        from train_v5_curriculum import load_worlds
        return load_worlds(path, require_train=False)
    with path.open(encoding="utf-8") as handle:
        worlds = [json.loads(line) for line in handle if line.strip()]
    return worlds, {**validate_final_worlds(worlds), "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def validate_final_worlds(worlds):
    """Validate materialized final-test worlds without requiring train/val rows."""
    from collections import Counter
    from v7_answer_contract import canonical_numeric_answer
    from v7_question_contract import validate_controlled_surface, render_babi_question
    from v7_text_contract import target_text
    if not worlds:
        raise ValueError("final evaluation dataset is empty")
    for world in worlds:
        metadata = world.get("metadata", {})
        if (world.get("schema") != "v7_curriculum_world_v1" or world.get("split") != "test"
                or metadata.get("data_role") != "formal_training" or metadata.get("generation_complete") is not True
                or metadata.get("evaluation_role") != "final_test"
                or any(key in metadata for key in ("sample_role", "designsample_role", "design_sample_role"))):
            raise ValueError("new evaluation requires completed formal V7 final-test worlds")
        for field in ("id", "group_id", "family", "variant"):
            if not isinstance(world.get(field), str) or not world[field].strip():
                raise ValueError("final-test world requires nonempty " + field)
        if (type(world.get("difficulty")) is not int or not 0 <= world["difficulty"] <= 7
                or not isinstance(world.get("blocks"), list) or any(not isinstance(block, str) for block in world["blocks"])
                or not isinstance(world.get("questions"), list) or not world["questions"]):
            raise ValueError("invalid final-test difficulty, public sources or questions")
        for question in world["questions"]:
            for field in ("id", "question", "answer", "original_gold", "semantic_group_id"):
                if not isinstance(question.get(field), str) or not question[field].strip():
                    raise ValueError("final-test question requires nonempty " + field)
            if (question.get("kind") not in ("memory", "common", "absent")
                    or type(question.get("needs_recall")) is not bool
                    or not isinstance(question.get("recall"), list)
                    or any(not isinstance(text, str) or not text.strip() for text in question["recall"])
                    or canonical_numeric_answer(question["original_gold"]) != canonical_numeric_answer(question["answer"])):
                raise ValueError("final-test question labels or independent gold differ")
            for arm in ("R", "X"):
                target_text(question, arm=arm)
            surface, kind = question.get("question_surface"), question.get("evaluation_slice")
            if kind == "baseline":
                if surface is not None or question["question"] != question.get("original_question", question["question"]):
                    raise ValueError("baseline evaluation must preserve its original question exactly")
            elif question["kind"] != "common" and world["family"] in DRIFT_FAMILIES:
                if not isinstance(surface, dict) or surface.get("split") != "test":
                    raise ValueError("expanded final-test question lacks its test-bound surface")
                if world["family"] == "controlled_relation_time":
                    validate_controlled_surface(question, split="test")
                else:
                    text, expected = render_babi_question(question["query"], task=world["family"], split="test",
                        template_id=surface["template_id"], scoped=surface["scoped"], synonym_index=surface["synonym_index"])
                    if question["question"] != text or surface != expected:
                        raise ValueError("bAbI final-test question differs from its structured query")
                if kind != surface["slice"]:
                    raise ValueError("final-test wording slice differs from its surface")
            else:
                raise ValueError("common and unexpanded natural questions must use the original baseline")
        reference_metadata(world)
    indexed = _index(worlds)
    return {"schema": "v7_final_evaluation_worlds_v1",
        "worlds": len(indexed), "groups": len({w["group_id"] for w in worlds}),
        "worlds_by_split": {"test": len(worlds)},
        "questions_by_kind": dict(Counter(q["kind"] for w in worlds for q in w["questions"])),
        "data_role": "final_evaluation", "generation_complete": True, "group_split_isolation": True,
        "original_question_baselines_preserved": True, "heldout_surface_isolation": True}


def reference_metadata(world):
    """Accept the source-only pressure tool's metadata, or an explicit audit."""
    pressure = world.get("metadata", {}).get("pressure_sources", {})
    evaluation = world.get("evaluation", {})
    reference = evaluation.get("reference", pressure.get("reference"))
    if not isinstance(reference, dict):
        raise ValueError("new evaluation needs a measured reference trajectory: " + world["id"])
    final, maximum = reference.get("F"), reference.get("max_F_over_source_blocks")
    if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (final, maximum))
            or maximum < final or reference.get("reference_history_frequency_complete") is not True):
        raise ValueError("reference F requires complete, finite per-block coverage")
    band = F_BANDS[0] if final <= 5 else F_BANDS[1] if final <= 10 else F_BANDS[2] if final <= 20 else F_BANDS[3]
    role = "nonbinding" if maximum <= 10 else "binding" if final > 10 else "transient_pressure"
    if evaluation.get("pressure_role", role) != role:
        raise ValueError("pressure role disagrees with the complete reference trajectory")
    return {"mother_world_id": evaluation.get("mother_world_id", pressure.get("base_world_id", world["id"])),
        "reference_F": final, "reference_max_F": maximum, "reference_F_band": band,
        "pressure_role": role, "reference_sha256": canonical(reference),
        "filler_source_sha256": evaluation.get("filler_source_sha256", canonical(pressure.get("added_sources", []))),
        "pressure_status": pressure.get("status", "selected")}


def original_source_blocks(world):
    """Reconstruct raw events after source-only interleaving, including packed blocks."""
    blocks = world["blocks"]
    pressure = world.get("metadata", {}).get("pressure_sources", {})
    if not pressure:
        return blocks
    count = pressure.get("base_source_blocks")
    if type(count) is not int or not 0 < count <= len(blocks):
        raise ValueError("filled source requires its original event-block count")
    mapping = pressure.get("base_source_block_index_map")
    if mapping is None:
        original = blocks[:count]  # Historical append-only pressure artifacts.
        if canonical(original) != pressure.get("base_source_sha256"):
            raise ValueError("filled source original event-block prefix changed")
        return original
    if (not isinstance(mapping, list) or len(mapping) != count
            or any(not isinstance(indices, list) or not indices for indices in mapping)):
        raise ValueError("filled source requires a complete original event-block index map")
    flattened = [index for indices in mapping for index in indices]
    inserted = pressure.get("inserted_source_block_indices")
    if (any(type(index) is not int or not 0 <= index < len(blocks) for index in flattened)
            or flattened != sorted(set(flattened)) or pressure.get("base_source_block_indices") != flattened
            or not isinstance(inserted, list) or any(type(index) is not int for index in inserted)
            or inserted != sorted(set(inserted)) or set(flattened).intersection(inserted)
            or sorted(flattened + inserted) != list(range(len(blocks)))):
        raise ValueError("filled source event/filler index maps overlap or omit source blocks")
    sources = pressure.get("added_sources", [])
    insertions = pressure.get("insertions", [])
    by_id = {row["id"]: row for row in sources}
    if (len(by_id) != len(sources) or len(insertions) != len(inserted) or len(sources) != len(inserted)
            or [row.get("output_block_index") for row in insertions] != inserted
            or {row.get("sentence_id") for row in insertions} != set(by_id)):
        raise ValueError("filled source filler provenance differs from the interleaving map")
    for insertion in insertions:
        if blocks[insertion["output_block_index"]] != by_id[insertion["sentence_id"]].get("text"):
            raise ValueError("filled source filler text changed")
    original = ["".join(blocks[index] for index in indices) for indices in mapping]
    if canonical(original) != pressure.get("base_source_sha256"):
        raise ValueError("filled source original event bytes changed")
    return original


def _test_semantic_questions(world):
    grouped = {}
    for question in world["questions"]:
        if "evaluation_slice" in question:
            raise ValueError("test surfaces are already expanded")
        semantic = question.get("semantic_group_id", question["id"])
        signature = {key: question.get(key) for key in ("query", "answer", "original_gold", "answer_aliases", "kind", "recall",
            "needs_recall", "source_group_id", "source_group_ids")}
        signature["original_question"] = question.get("original_question", question["question"])
        if semantic in grouped and grouped[semantic][0] != signature:
            raise ValueError("one test semantic group has conflicting query, independent gold, Recall or original question")
        grouped.setdefault(semantic, (signature, []))[1].append(question)
    result = []
    for semantic, (_, questions) in grouped.items():
        representative = copy.deepcopy(min(questions, key=lambda question: question["id"]))
        representative["semantic_group_id"] = semantic
        result.append(representative)
    return result


def expand_test_worlds(worlds):
    """Deduplicate semantic views, then materialize each test paraphrase once."""
    from v7_question_contract import evaluation_variants
    result = copy.deepcopy(worlds)
    _index(result)
    for world in result:
        if world["split"] != "test":
            continue
        questions = []
        for question in _test_semantic_questions(world):
            if question["kind"] == "common" or world["family"] not in DRIFT_FAMILIES:
                question.setdefault("semantic_group_id", question["id"])
                question["evaluation_slice"] = "baseline"
                question["question"] = question.get("original_question", question["question"])
                question.pop("question_surface", None)
                questions.append(question)
            else:
                source_blocks = world["blocks"]
                if world["family"].startswith("babi_"):
                    source_blocks = original_source_blocks(world)
                questions.extend(evaluation_variants(question, family=world["family"],
                    query=question.get("query"), source_blocks=source_blocks))
        world["questions"] = questions
    return result


def make_test_plan(worlds, dataset_sha256, *, seed=17):
    from v7_official_babi_test import official_unfilled_key
    indexed = _index(worlds)
    items = []
    for world in sorted(indexed.values(), key=lambda w: (canonical([seed, "test/world", w["id"]]), w["id"])):
        if world["split"] != "test":
            continue
        metadata = reference_metadata(world)
        for question in sorted(world["questions"], key=lambda q: q["id"]):
            surface = question.get("question_surface", {})
            scope = surface.get("scoped")
            if scope is not None and type(scope) is not bool:
                raise ValueError("scope metadata must be boolean or unavailable")
            items.append({"id": world["id"] + "::" + question["id"],
                "world_id": world["id"], "question_id": question["id"], "group_id": world["group_id"],
                "family": world["family"], "difficulty": world["difficulty"], "variant": world["variant"],
                "stratum": world["family"] + "/" + question["kind"], "role": "single",
                "pair_id": None, "pair_kind": None, "kind": question["kind"],
                "world_sha256": canonical(world), "question_sha256": canonical(question),
                "semantic_group_id": question.get("semantic_group_id", question["id"]),
                "wording_group": question.get("evaluation_slice", "baseline"),
                "template_id": surface.get("template_id", "original"),
                "relation_synonym_group": surface.get("lexicon", "original"),
                "scope": "scoped" if scope is True else "unscoped" if scope is False else "unavailable",
                "time_kind": surface.get("time_kind", "unavailable"),
                "overwrite_group": question.get("overwrite_audit", {}).get("group", "unavailable"),
                "official_babi_unfilled": official_unfilled_key(world, question) is not None,
                **metadata})
    if not items:
        raise ValueError("new test plan has no held-out questions")
    return _seal({"schema": TEST_SCHEMA, "split": "test", "seed": seed,
        "dataset_sha256": dataset_sha256, "items": items,
        "official_babi_unfilled_counts": dict(sorted(Counter(i["family"] for i in items
            if i["official_babi_unfilled"]).items())),
        "strata": sorted({i["stratum"] for i in items}),
        "counts": {"occurrences": len(items), "worlds": len({i["world_id"] for i in items}),
                   "source_groups": len({i["group_id"] for i in items})},
        "generation": {"greedy": True, "max_new_tokens": 256, "supplied_action_prefix": "", "vocabulary_mask": False},
        "selection_uses_model_outputs": False, "selection_uses_results": False,
        "aggregation_unit": "semantic means within source world, then equal source-world means; variants are paired observations",
        "overwrite_scope": "actual token/key/write-trace labels only; missing evidence stays unavailable",
        "conditions": ["v6_normal", "v7_normal", "v7_force_mixed", "v7_normal_softread"],
        "soft_read_requires_separate_frozen_validation_threshold": True,
        "historical_results_are_separate": True})


def verify_test_plan(plan, worlds, *, dataset_sha256, split="test"):
    verify_digest(plan)
    if split != "test" or plan.get("schema") != TEST_SCHEMA:
        raise ValueError("new grouped plan is final-test only")
    if plan != make_test_plan(worlds, dataset_sha256, seed=plan["seed"]):
        raise ValueError("new test plan differs from its frozen worlds/questions/reference audit")
    return _index(worlds)


def _semantic_questions(world):
    return [{k: q.get(k) for k in ("id", "question", "query", "answer", "kind", "recall", "needs_recall")}
            for q in sorted(world["questions"], key=lambda q: q["id"])]


def _ordered_subsequence(smaller, larger):
    remaining = iter(larger)
    return all(any(candidate == block for candidate in remaining) for block in smaller)


def _paired_sources(low, high):
    low_pressure = low.get("metadata", {}).get("pressure_sources", {})
    high_pressure = high.get("metadata", {}).get("pressure_sources", {})
    if "base_source_block_index_map" in low_pressure or "base_source_block_index_map" in high_pressure:
        if not all("base_source_block_index_map" in pressure for pressure in (low_pressure, high_pressure)):
            return False
        if original_source_blocks(low) != original_source_blocks(high):
            return False
        low_added, high_added = low_pressure.get("added_sources", []), high_pressure.get("added_sources", [])
        high_insertions = {item["sentence_id"]: item for item in high_pressure["insertions"]}
        shared_placement = all(item["sentence_id"] in high_insertions and
            item.get("gap_after_event_count") == high_insertions[item["sentence_id"]].get("gap_after_event_count")
            for item in low_pressure["insertions"])
        # Increasing a fixed candidate prefix can split an original packed
        # block further, so literal output-block subsequences are too strict.
        return (len(low_added) < len(high_added) and high_added[:len(low_added)] == low_added and shared_placement
                and low_pressure.get("seed") == high_pressure.get("seed")
                and _ordered_subsequence([low["blocks"][i] for i in low_pressure["inserted_source_block_indices"]],
                                         [high["blocks"][i] for i in high_pressure["inserted_source_block_indices"]]))
    return _ordered_subsequence(low["blocks"], high["blocks"])


def make_filled_drift_plan(worlds, dataset_sha256, pool_receipt, historical_plan, *, seed=17, split="test"):
    """Freeze six mothers, each with paired nonbinding/binding source variants."""
    indexed = _index(worlds)
    verify_digest(historical_plan)
    if (historical_plan.get("schema") != "v6_natural_drift_plan_v2"
            or len(historical_plan.get("worlds", [])) != 16
            or historical_plan.get("total_segments") != 256 or historical_plan.get("total_tokens") != 32768):
        raise ValueError("historical drift must retain its 16-world/32768-token contract")
    if split not in ("test", "val"):
        raise ValueError("drift mothers must be held out")
    if (historical_plan.get("pool_sha256") != pool_receipt["sha256"]
            or historical_plan.get("pool_manifest_sha256") != pool_receipt["manifest_sha256"]
            or historical_plan.get("pool_segments") != pool_receipt["segments"]
            or historical_plan.get("segment_tokens") != 128):
        raise ValueError("old/new drift must bind the same independent natural validation pool")
    old_indices = [i for w in historical_plan["worlds"] for i in w["segment_indices"]]
    if len(old_indices) != 256 or len(set(old_indices)) != 256:
        raise ValueError("historical drift indices are incomplete or repeated")
    if any(type(i) is not int or not 0 <= i < pool_receipt["segments"] for i in old_indices):
        raise ValueError("historical drift index is outside the natural validation pool")
    selected, used_groups = [], set()
    for family in DRIFT_FAMILIES:
        mothers = defaultdict(lambda: defaultdict(list))
        for world in indexed.values():
            if world["split"] != split or world["family"] != family:
                continue
            metadata = reference_metadata(world)
            if metadata["pressure_status"] == "unreached":
                continue
            mothers[metadata["mother_world_id"]][metadata["pressure_role"]].append((world, metadata))
        eligible = [mother for mother, roles in mothers.items() if all(role in roles for role in ("nonbinding", "binding"))]
        if len(eligible) < 2:
            raise ValueError("drift requires two complete nonbinding/binding mothers for " + family)
        # An official story now contributes several question-prefix mothers.
        # Keep the predeclared prefix hash order, but select distinct complete
        # story groups rather than assuming the first two prefixes are distinct.
        family_groups = 0
        for mother in sorted(eligible, key=lambda m: (canonical([seed, "drift/mother", family, m]), m)):
            pair = []
            for role in ("nonbinding", "binding"):
                world, metadata = min(mothers[mother][role], key=lambda entry: (canonical([seed, "drift/variant", entry[0]["id"]]), entry[0]["id"]))
                pair.append((world, metadata))
            low, high = pair[0][0], pair[1][0]
            if low["group_id"] != high["group_id"]:
                raise ValueError("drift pair must preserve one independent mother and identical semantic questions")
            if low["group_id"] in used_groups:
                continue
            if (low["blocks"] == high["blocks"] or not _paired_sources(low, high)
                    or _semantic_questions(low) != _semantic_questions(high)):
                raise ValueError("drift pair must preserve one independent mother and identical semantic questions")
            used_groups.add(low["group_id"])
            family_groups += 1
            selected.extend({"world_id": w["id"], "world_sha256": canonical(w), "group_id": w["group_id"],
                "family": family, **metadata} for w, metadata in pair)
            if family_groups == 2:
                break
        if family_groups != 2:
            raise ValueError("drift requires two distinct source-story groups with complete nonbinding/binding pairs for " + family)
    if len(used_groups) != len(selected) // 2:
        raise ValueError("drift pairs cannot reuse an independent source-story group")
    available = [i for i in range(pool_receipt["segments"]) if i not in set(old_indices)]
    if len(available) < 96:
        raise ValueError("independent natural validation pool has fewer than 96 unused segments")
    assigned = sorted(available, key=lambda i: (canonical([seed, "filled-drift/segment", i]), i))[:96]
    for pair_index in range(6):
        indices = assigned[pair_index * 16:(pair_index + 1) * 16]
        for item in selected[pair_index * 2:(pair_index + 1) * 2]:
            item["segment_indices"] = indices[:]
    return _seal({"schema": DRIFT_SCHEMA, "profile": "v7_filled_small_worlds", "seed": seed,
        "dataset_sha256": dataset_sha256, "source_world_split": split, "worlds": selected,
        "families": list(DRIFT_FAMILIES), "mothers_per_family": 2, "versions_per_mother": 2,
        "segments_per_world": 16, "segment_tokens": 128, "total_segments": 192, "total_tokens": 24576,
        "unique_segments": 96, "unique_tokens": 12288,
        "pool_sha256": pool_receipt["sha256"], "pool_manifest_sha256": pool_receipt["manifest_sha256"],
        "pool_segments": pool_receipt["segments"], "historical_plan_sha256": historical_plan["plan_sha256"],
        "historical_plan_content_sha256": canonical(historical_plan),
        "selection_uses_results": False, "threshold_calibration_uses_this_plan": False,
        "registration": "freeze worlds, filler, reference trajectories and segment indices before inspecting drift",
        "segment_assignment": "16 shared segments per source pair; 96 unique across six mothers; no historical indices",
        "report_separately_from_historical": True, "thresholds": copy.deepcopy(historical_plan["thresholds"]),
        "threshold_role": historical_plan["threshold_role"]})


def verify_filled_drift_plan(plan, worlds, dataset_sha256, pool_receipt, historical_plan):
    verify_digest(plan)
    if plan.get("schema") != DRIFT_SCHEMA or plan != make_filled_drift_plan(
            worlds, dataset_sha256, pool_receipt, historical_plan, seed=plan["seed"], split=plan["source_world_split"]):
        raise ValueError("paired drift plan differs from frozen source, reference, pool or pairing")
    return _index(worlds)


def actual_binding(row):
    diagnostics = row.get("v7_diagnostics", row.get("generation", {}).get("v7_diagnostics", {}))
    write = diagnostics.get("write", {})
    blocks = write.get("budget_blocks")
    if blocks is None:
        return "unavailable", None, None
    if any(type(b.get("bound")) is not bool for b in blocks):
        raise ValueError("actual budget binding requires boolean per-block evidence")
    bound = sum(b["bound"] for b in blocks)
    if write.get("budget_bound_any_block") != bool(bound):
        raise ValueError("actual binding summary differs from its block trajectory")
    return ("binding" if bound else "nonbinding"), bound, len(blocks)


def _checked_test_rows(rows, plan):
    verify_digest(plan)
    if plan.get("schema") != TEST_SCHEMA:
        raise ValueError("new test summary requires a new grouped plan")
    planned = {i["id"]: i for i in plan["items"]}
    if len(rows) != len(planned) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("test summary must contain each frozen occurrence exactly once")
    arms = {r["readout_arm"] for r in rows}
    if len(arms) != 1 or not arms <= {"R", "X"}:
        raise ValueError("test summary cannot mix readout arms")
    for row in rows:
        item = planned.get(row["id"])
        if item is None or any(row.get(k) != v for k, v in item.items()):
            raise ValueError("scored occurrence differs from its frozen test item")
    return rows


def _accuracy(rows):
    result = {"occurrences": len(rows), "worlds": len({r["world_id"] for r in rows}),
        "mother_worlds": len({(r["family"], r["mother_world_id"]) for r in rows}),
        "semantic_groups": len({(r["world_id"], r["semantic_group_id"]) for r in rows})}
    for metric in ("strict_answer_correct", "field_answer_correct"):
        groups = defaultdict(list)
        for row in rows:
            value = row["score"][metric]
            if type(value) is not bool:
                raise ValueError("answer accuracy requires boolean per-question scores")
            groups[(row["world_id"], row["semantic_group_id"])].append(int(value))
        worlds = defaultdict(list)
        for (world, _), values in groups.items():
            worlds[world].append(sum(values) / len(values))
        result[metric] = {"correct": sum(r["score"][metric] for r in rows), "total": len(rows),
            "occurrence_rate": sum(r["score"][metric] for r in rows) / len(rows) if rows else None,
            "world_macro_rate": sum(sum(v) / len(v) for v in worlds.values()) / len(worlds) if worlds else None}
    unique_writes = {}
    for row in rows:
        value = actual_binding(row)
        if row["world_id"] in unique_writes and unique_writes[row["world_id"]] != value:
            raise ValueError("repeated source world has inconsistent actual binding")
        unique_writes[row["world_id"]] = value
    measured = [v for v in unique_writes.values() if v[1] is not None]
    blocks, bound = sum(v[2] for v in measured), sum(v[1] for v in measured)
    result["actual_binding"] = {"measured_worlds": len(measured), "blocks": blocks, "bound_blocks": bound,
                                "block_rate": bound / blocks if blocks else None}
    return result


def _group(rows, fields, aggregate):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[f] for f in fields)].append(row)
    return [{"stratum": dict(zip(fields, key)), "metrics": aggregate(values)}
            for key, values in sorted(grouped.items())]


def summarize_test_results(rows, plan):
    rows = [{**r, "actual_binding_group": actual_binding(r)[0]} for r in _checked_test_rows(rows, plan)]
    result = {"schema": "v7_world_weighted_test_summary_v1", "readout_arm": rows[0]["readout_arm"],
        "plan_sha256": plan["plan_sha256"], "overall": _accuracy(rows),
        "by_family_F": _group(rows, ("family", "reference_F_band"), _accuracy),
        "by_family_F_actual_binding": _group(rows, ("family", "reference_F_band", "actual_binding_group"), _accuracy),
        "scope_kind_template_synonym": _group(rows, ("scope", "kind", "template_id", "relation_synonym_group"), _accuracy),
        "by_world": _group(rows, ("world_id",), _accuracy),
        "empty_F_cells": [{"family": f, "reference_F_band": b} for f in sorted({r["family"] for r in rows})
                          for b in F_BANDS if not any(r["family"] == f and r["reference_F_band"] == b for r in rows)],
        "selection_uses_results": False}
    official = [row for row in rows if row.get("official_babi_unfilled") is True]
    result["official_babi_unfilled"] = {"selection": "all official TEST base prefixes, original wording, no filler",
        "by_family": _group(official, ("family",), _accuracy),
        "occurrences": len(official)}
    for field in ("kind", "scope", "wording_group", "relation_synonym_group", "overwrite_group", "time_kind"):
        result["by_" + field] = _group(rows, (field,), _accuracy)
    semantic = defaultdict(list)
    for row in rows:
        semantic[(row["world_id"], row["semantic_group_id"])].append(row)
    comparisons = []
    for (world, semantic_id), values in sorted(semantic.items()):
        baseline = [v for v in values if v["wording_group"] == "baseline"]
        if len(baseline) > 1:
            raise ValueError("a semantic group has multiple original-wording baselines")
        if not baseline:
            continue
        for value in values:
            if value is baseline[0]:
                continue
            comparisons.append({"world_id": world, "semantic_group_id": semantic_id,
                "baseline_id": baseline[0]["id"], "variant_id": value["id"], "wording_group": value["wording_group"],
                "strict_delta": int(value["score"]["strict_answer_correct"]) - int(baseline[0]["score"]["strict_answer_correct"])})
    result["paired_wordings"] = comparisons
    return result


def paired_condition_comparison(reference_rows, candidate_rows, plan):
    reference_rows, candidate_rows = _checked_test_rows(reference_rows, plan), _checked_test_rows(candidate_rows, plan)
    if reference_rows[0]["readout_arm"] != candidate_rows[0]["readout_arm"]:
        raise ValueError("V6/V7 comparison is within the same R/X arm")
    reference = {r["id"]: r for r in reference_rows}
    for row in candidate_rows:
        if row.get("question") != reference[row["id"]].get("question") or row.get("reference") != reference[row["id"]].get("reference"):
            raise ValueError("paired conditions changed public question or independent gold")
    left, right = _accuracy(reference_rows), _accuracy(candidate_rows)
    return {"readout_arm": reference_rows[0]["readout_arm"], "paired_occurrences": len(reference_rows),
        "worlds": left["worlds"], "plan_sha256": plan["plan_sha256"],
        "world_macro_deltas": {m: right[m]["world_macro_rate"] - left[m]["world_macro_rate"]
                              for m in ("strict_answer_correct", "field_answer_correct")},
        "per_occurrence": [{"id": r["id"], "strict_delta": int(r["score"]["strict_answer_correct"]) -
                            int(reference[r["id"]]["score"]["strict_answer_correct"])} for r in candidate_rows]}


def v6_baseline_contract(runtime, plan, *, frequency_coverage_sha256):
    """Identity gate only: this does not implement or claim a V6 runtime rerun."""
    verify_digest(plan)
    arm = runtime.get("readout_arm")
    digest = runtime.get("checkpoint_sha256", "")
    if (plan.get("schema") != TEST_SCHEMA or runtime.get("schema") != "v6_readonly_campaign_evaluation_v1"
            or arm not in V6_SELECTED_STEPS or runtime.get("checkpoint_step") != V6_SELECTED_STEPS[arm]
            or runtime.get("checkpoint") != "best.pt" or not runtime.get("run")
            or digest != V6_CHECKPOINT_SHA256.get(arm)
            or runtime.get("condition", "normal") != "normal"
            or len(frequency_coverage_sha256) != 64 or any(c not in "0123456789abcdef" for c in frequency_coverage_sha256)):
        raise ValueError("V6 baseline must bind the already-selected R51237/X40326 checkpoint and shared coverage")
    return {"schema": "v7_same_input_v6_baseline_contract_v1", "readout_arm": arm,
        "checkpoint_path": runtime["run"].rstrip("/\\") + "/best.pt", "checkpoint_sha256": digest,
        "original_checkpoint_path": "/data/codex-v6-20261103/runs/" + arm + "_seed17/best.pt",
        "checkpoint_step": runtime["checkpoint_step"], "test_plan_sha256": plan["plan_sha256"],
        "frequency_coverage_sha256": frequency_coverage_sha256, "condition": "normal",
        "mechanisms": "unchanged V6 parameters, writer, reader and state updates; no V7 write gate or slots",
        "input_and_scoring": "new frozen source/question/gold; one-space boundary normalization; actual-token 128-token blocks; V7 answer/Recall scoring",
        "greedy": True, "max_new_tokens": 256, "reselect_or_finetune": False,
        "execution_status": "contract_only_not_an_execution_receipt"}


def summarize_filled_drift_results(rows, plan, aggregate):
    """Keep token-weighted drift and source-world diagnostics in separate units."""
    verify_digest(plan)
    if plan.get("schema") != DRIFT_SCHEMA:
        raise ValueError("filled drift summary requires the separate paired plan")
    expected = {(w["world_id"], i): w for w in plan["worlds"] for i in w["segment_indices"]}
    if len(rows) != 192 or len({(r["world_id"], r["segment_index"]) for r in rows}) != len(rows):
        raise ValueError("filled drift omitted or repeated a planned segment occurrence")
    annotated, content = [], {}
    for row in rows:
        item = expected.get((row["world_id"], row["segment_index"]))
        if item is None or row["tokens"] != 128 or row["family"] != item["family"] or row["group_id"] != item["group_id"]:
            raise ValueError("filled drift occurrence differs from the frozen source/segment")
        digest = row.get("segment_ids_sha256")
        if not digest:
            raise ValueError("paired drift requires actual natural token hashes")
        if row["segment_index"] in content and content[row["segment_index"]] != digest:
            raise ValueError("paired source variants evaluated different natural tokens")
        content[row["segment_index"]] = digest
        annotated.append({**row, **{k: v for k, v in item.items() if k != "segment_indices"},
                          "actual_binding_group": actual_binding(row)[0]})
    if len(content) != 96 or sum(r["tokens"] for r in rows) != 24576:
        raise ValueError("filled drift token/unique-segment budget differs")

    def metrics(values):
        writes = {}
        for row in values:
            write = row.get("v7_diagnostics", {}).get("write")
            if write is None:
                continue
            if row["world_id"] in writes and writes[row["world_id"]] != write:
                raise ValueError("paired drift source-world write diagnostics changed")
            writes[row["world_id"]] = write
        blocks = [b for w in writes.values() for b in w["budget_blocks"]]
        masks = [w["m"] for w in writes.values() if w.get("m", {}).get("count", 0)]
        count = sum(m["count"] for m in masks)
        return {**aggregate(values), "worlds": len({r["world_id"] for r in values}),
            "write": {"measured_worlds": len(writes), "budget_blocks": len(blocks),
                "bound_blocks": sum(b["bound"] for b in blocks),
                "actual_binding_rate": sum(b["bound"] for b in blocks) / len(blocks) if blocks else None,
                "mean_surviving_rows": sum(w["surviving_rows"] for w in writes.values()) / len(writes) if writes else None,
                "mask_rows": count, "mean_m": sum(m["count"] * m["mean"] for m in masks) / count if count else None}}

    mothers = defaultdict(lambda: defaultdict(list))
    for row in annotated:
        mothers[(row["family"], row["mother_world_id"])][row["pressure_role"]].append(row)
    paired = []
    for (family, mother), roles in sorted(mothers.items()):
        low, high = metrics(roles["nonbinding"]), metrics(roles["binding"])
        paired.append({"family": family, "mother_world_id": mother, "nonbinding": low, "binding": high,
            "binding_minus_nonbinding": {m: high[m] - low[m] for m in
                ("mean_kl_nats_per_token", "top1_flip_rate", "any_hit_rate")}})
    return {"schema": "v7_filled_drift_stratified_summary_v1", "plan_sha256": plan["plan_sha256"],
        "total_token_evaluations": 24576, "unique_segments": len(content), "unique_token_positions": len(content) * 128,
        "unique_segment_contents": len(set(content.values())),
        "report_separately_from_historical": True, "overall": metrics(annotated),
        "by_family_F": _group(annotated, ("family", "reference_F_band"), metrics),
        "by_family_F_actual_binding": _group(annotated, ("family", "reference_F_band", "actual_binding_group"), metrics),
        "paired_mothers": paired}

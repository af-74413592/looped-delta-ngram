"""Complete the source-bound, original-wording bAbI TEST slice without filler.

Existing expanded worlds and questions are immutable. Only official TEST
prefixes missing an original unfilled memory occurrence are appended. Source,
answer and Recall come from the frozen V5 dataset; reference F uses only the
original source, the frozen tokenizer and the full frequency table.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from v7_babi_facts import official_babi_fact


SCHEMA = "v7_complete_official_babi_unfilled_test_v1"
FAMILIES = ("babi_qa1", "babi_qa2")
NAMESPACE = "v7:official-unfilled-test-v1:"


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _unfilled(world):
    pressure = world.get("metadata", {}).get("pressure_sources", {})
    if not isinstance(pressure, dict):
        return False
    if not pressure:
        return True
    return (pressure.get("added_sources") == []
        and pressure.get("added_sentence_ids", []) == []
        and pressure.get("inserted_source_block_indices", []) == []
        and pressure.get("insertions", []) == [])


def _candidate_key(world, question):
    metadata = world.get("metadata", {})
    source = metadata.get("source_memory_id")
    if (world.get("family") not in FAMILIES or world.get("split") != "test"
            or metadata.get("original_official_question") is not True
            or question.get("kind") != "memory" or question.get("evaluation_slice") != "baseline"
            or not _unfilled(world)):
        return None
    if not isinstance(source, str) or not source.endswith(":base"):
        raise ValueError("original unfilled bAbI occurrence requires its raw base source ID")
    return world["family"], source


def official_unfilled_key(world, question):
    """Return ``(family, raw_source_id)`` only for an original unfilled TEST M.

    The completion function separately binds this occurrence to the frozen
    raw source bytes and supervision. Filled, rewritten, common, absent and
    counterfactual occurrences never enter this slice.
    """
    try:
        key = _candidate_key(world, question)
    except ValueError:
        return None
    if key is None:
        return None
    metadata = world.get("metadata", {})
    qid = metadata.get("source_question_id")
    text = question.get("question")
    proof = question.get("babi_fact_proof", {})
    pattern = r"Where is (\w+)\?" if key[0] == "babi_qa1" else r"Where is the (\w+)\?"
    if (metadata.get("official_question_prefix_preserved") is not True
            or metadata.get("official_split") != "test"
            or not isinstance(qid, str) or key[1] != qid + ":base"
            or not isinstance(text, str) or re.fullmatch(pattern, text.strip()) is None
            or text != question.get("original_question")
            or question.get("question_surface") is not None
            or question.get("original_gold") != question.get("answer")
            or question.get("needs_recall") is not True
            or proof.get("original_official_question_id") != qid
            or proof.get("official_gold_and_recall_preserved") is not True):
        return None
    return key


def _supervision(raw):
    question = raw["questions"][0]
    return {"question": question["question"], "answer": question["answer"],
        "recall": question["recall"], "support_source_ids": raw["metadata"]["support_source_ids"]}


def _read_official(path, expected):
    rows, question_ids, counts = {}, set(), Counter()
    digest, size = hashlib.sha256(), 0
    with Path(path).open("rb") as handle:
        for line in handle:
            digest.update(line)
            size += len(line)
            if not line.strip():
                continue
            raw = json.loads(line)
            if (raw.get("family") not in FAMILIES or raw.get("split") != "test"
                    or raw.get("variant") != "base"):
                continue
            metadata = raw.get("metadata", {})
            qid = metadata.get("source_question_id")
            key = raw["family"], raw["id"]
            if (raw.get("schema") != "v5_curriculum_world_v1"
                    or metadata.get("source") != "official_babi_v1.2_en10k"
                    or metadata.get("official_split") != "test"
                    or metadata.get("original_official_question") is not True
                    or not isinstance(qid, str) or raw["id"] != qid + ":base"):
                raise ValueError("official TEST prefix lost its original source provenance")
            if key in rows or (raw["family"], qid) in question_ids:
                raise ValueError("duplicate official TEST source/question ID")
            # This validates the stored answer and exact official support. It
            # never replaces either with a label derived from public events.
            question = official_babi_fact(raw, seed=17)
            rows[key] = (raw, question)
            question_ids.add((raw["family"], qid))
            counts[raw["family"]] += 1
    if dict(counts) != {family: expected for family in FAMILIES}:
        raise ValueError("official TEST requires exactly " + str(expected) + " original questions per bAbI family")
    return rows, {"path": str(Path(path).resolve()), "sha256": digest.hexdigest(), "bytes": size}


def _verify_occurrence(world, question, raw, official):
    if official_unfilled_key(world, question) != (raw["family"], raw["id"]):
        raise ValueError("existing official unfilled baseline has changed provenance, wording or gold")
    metadata = world["metadata"]
    if (world["blocks"] != raw["blocks"] or world["group_id"] != raw["group_id"]
            or metadata.get("data_role") != "formal_training"
            or metadata.get("generation_complete") is not True
            or metadata.get("evaluation_role") != "final_test"
            or question["question"] != raw["questions"][0]["question"]
            or question["answer"] != raw["questions"][0]["answer"]
            or question["recall"] != raw["questions"][0]["recall"]
            or question.get("support_source_ids") != official["support_source_ids"]
            or question.get("fact_identity") != official["fact_identity"]):
        raise ValueError("official unfilled occurrence differs from raw source/gold/support")


def _reference(raw, tokenizer, normalizer, frequency, builder):
    if builder is None:
        from prepare_v7_pressure_sources import plan_pressure_sources
        builder = plan_pressure_sources
    before = _canonical(raw)
    report = builder(raw, [], tokenizer, normalizer, frequency, seed=17, max_added=0)
    if _canonical(raw) != before:
        raise ValueError("source-only reference measurement changed an official source")
    reference = report.get("baseline", {})
    final, maximum = reference.get("F"), reference.get("max_F_over_source_blocks")
    if (report.get("status") != "complete" or report.get("missing_frequency_keys") != []
            or report.get("question_gold_or_support_used_for_selection") is not False
            or report.get("added_sentence_order") != []
            or reference.get("reference_history_frequency_complete") is not True
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in (final, maximum)) or maximum < final):
        raise ValueError("official unfilled TEST requires complete finite source-only reference F")
    return copy.deepcopy(reference)


def complete_official_unfilled_slice(expanded_test_worlds, historical_dataset_path,
        tokenizer, normalizer, frequency, expected_per_family=1000, *, reference_builder=None):
    """Reuse old occurrences and append only missing original official TEST M.

    ``reference_builder`` is solely a CPU test injection point with the same
    call signature as ``plan_pressure_sources``. Production omits it. This
    function writes no artifacts, loads no model and reads no model results.
    """
    if type(expected_per_family) is not int or expected_per_family < 1:
        raise ValueError("expected official TEST count must be a positive integer")
    existing = list(expanded_test_worlds)
    before = [_canonical(world) for world in existing]
    known_world_ids, candidates = set(), {}
    for world in existing:
        if world["id"] in known_world_ids:
            raise ValueError("duplicate existing evaluation world ID")
        known_world_ids.add(world["id"])
        for question in world["questions"]:
            key = _candidate_key(world, question)
            if key is None:
                continue
            if key in candidates:
                raise ValueError("duplicate existing original unfilled bAbI occurrence")
            candidates[key] = world, question
    official, historical = _read_official(historical_dataset_path, expected_per_family)
    if not set(candidates) <= set(official):
        raise ValueError("existing official unfilled occurrence is absent from frozen TEST sources")
    for key, (world, question) in candidates.items():
        _verify_occurrence(world, question, *official[key])
    added, records, reused_counts, added_counts = [], [], Counter(), Counter()
    for key, (raw, official_question) in sorted(official.items()):
        if key in candidates:
            world, question = candidates[key]
            reused_counts[key[0]] += 1
            origin = "reused"
        else:
            identifier = NAMESPACE + raw["id"]
            if identifier in known_world_ids:
                raise ValueError("official unfilled completion world ID collides with an existing world")
            reference = _reference(raw, tokenizer, normalizer, frequency, reference_builder)
            question = copy.deepcopy(official_question)
            question.update(id=identifier + ":memory:baseline", evaluation_slice="baseline",
                question=raw["questions"][0]["question"], original_question=raw["questions"][0]["question"])
            question.pop("question_surface", None)
            world = {"schema": "v7_curriculum_world_v1", "id": identifier,
                "group_id": raw["group_id"], "split": "test", "family": raw["family"],
                "difficulty": raw["difficulty"], "variant": "official_unfilled",
                "blocks": copy.deepcopy(raw["blocks"]), "questions": [question],
                "metadata": {**copy.deepcopy(raw["metadata"]), "data_role": "formal_training",
                    "generation_complete": True, "evaluation_role": "final_test",
                    "data_revision": "v7_independent_facts_v2", "source_memory_id": raw["id"],
                    "dependency_group_ids": [], "official_question_prefix_preserved": True,
                    "original_official_question": True, "source_changed": False,
                    "raw_source_world_sha256": _canonical(raw), "official_unfilled_completion": SCHEMA},
                "evaluation": {"reference": reference, "mother_world_id": raw["id"],
                    "filler_source_sha256": _canonical([])}}
            _verify_occurrence(world, question, raw, official_question)
            added.append(world)
            known_world_ids.add(identifier)
            added_counts[key[0]] += 1
            origin = "added"
        records.append({"family": key[0], "raw_source_id": key[1],
            "official_question_id": raw["metadata"]["source_question_id"], "origin": origin,
            "world_id": world["id"], "question_id": question["id"],
            "raw_world_sha256": _canonical(raw), "raw_source_blocks_sha256": _canonical(raw["blocks"]),
            "raw_supervision_sha256": _canonical(_supervision(raw)),
            "source_and_gold_verified": True})
    result = existing + added
    after = [_canonical(world) for world in result[:len(existing)]]
    if before != after:
        raise ValueError("official TEST completion changed an existing evaluation world/question")
    keys = [key for world in result for question in world["questions"]
        if (key := official_unfilled_key(world, question)) is not None]
    if len(keys) != len(set(keys)) or set(keys) != set(official):
        raise ValueError("completed official TEST slice has missing or duplicate occurrences")
    receipt = {"schema": SCHEMA, "historical_dataset": historical,
        "expected_per_family": expected_per_family,
        "families": {family: {"official_questions": expected_per_family,
            "reused_occurrences": reused_counts[family], "added_occurrences": added_counts[family],
            "final_occurrences": reused_counts[family] + added_counts[family],
            "unique_source_question_ids": len({row["official_question_id"] for row in records if row["family"] == family}),
            "raw_sources_and_supervision_sha256": _canonical([row for row in records if row["family"] == family])}
            for family in FAMILIES},
        "existing_worlds": len(existing), "added_worlds": len(added),
        "existing_worlds_unchanged": True, "existing_canonical_list_sha256": _canonical(before),
        "existing_canonical_list_after_sha256": _canonical(after),
        "official_occurrences_sha256": _canonical(records), "official_occurrences": records,
        "selection_uses_results": False, "selection_uses_model_outputs": False, "model_calls": 0,
        "reference_rule": "plan_pressure_sources(raw, [], frozen tokenizer/normalizer/full frequency, seed=17, max_added=0).baseline",
        "only_missing_official_unfilled_memory_added": True}
    return result, receipt

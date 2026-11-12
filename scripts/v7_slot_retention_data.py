"""Opt-in controlled question pools for recent slots and complementary retention.

Role labels describe intended tasks. Only the actual runtime trace can certify
slot membership or eviction; this module deliberately does not fabricate a
``writes_after_eviction`` measurement from sentence counts.
"""
from __future__ import annotations

from collections import Counter
import copy
import random
import re

from train_v5_curriculum import canonical
from prepare_v7_sample import common_question, resolve_query
from v7_place_names import sample_place
from v7_question_contract import (SLOT_RETENTION_RELATIONS as RELATIONS,
    rewrite_controlled_question, validate_controlled_surface)
from v7_text_contract import tokenize_source_blocks

REVISION = "v7_slot_retention_controlled_v1"
ROLE_WEIGHTS = {"latest": .55, "slot": .20, "retain": .25}


def is_slot_retention(world):
    return world.get("metadata", {}).get("controlled_task_revision") == REVISION


def render_event(event):
    relation = event["relation"]
    if event.get("calendar_date"):
        return f"{event['entity']} had {RELATIONS[relation]} {event[relation]} on {event['calendar_date']}."
    return f"{event['entity']} had {RELATIONS[relation]} {event[relation]} in {event['year']}."


def build_world(original, donor, *, ordinal=0, seed=17, long_form=False,
                natural_rows=None, tokenizer=None):
    """Generate a new source identity, retaining only names, split and donor.

    The early workplace has no later update. At least three home updates
    follow it, with the final two supporting historical and current questions.
    Decoy facts provide distinct latest questions for the 55/20/25 sampler.
    """
    if original["family"] != "controlled_relation_time":
        raise ValueError("only controlled worlds can use the slot-retention revision")
    old = original["metadata"]
    if old.get("pressure_sources") is not None:
        raise ValueError("revise base worlds before recomputing pressure; old pressure receipts cannot be reused")
    focal = old["focal_entity"]
    decoys = [name for name in old["names"] if name != focal]
    if not decoys:
        raise ValueError("slot-retention worlds require a distinct decoy person")
    decoy = sorted(decoys)[0]
    group = "v7:slot-retention:" + canonical([seed, original["group_id"], long_form])[:24]
    identifier = group + ":base"
    rng = random.Random(int(canonical([REVISION, seed, group])[:16], 16))
    used, blocks, events = set(), [], []

    def add(entity, relation, year, calendar_date=None):
        event = {"entity": entity, "relation": relation, "year": year,
                 relation: sample_place(rng, used), "event_id": f"event:{len(events):03d}",
                 "source_block_index": len(blocks)}
        if calendar_date is not None:
            event["calendar_date"] = calendar_date
        blocks.append(render_event(event))
        events.append(event)
        return event

    # Deliberately vary elapsed actual focal writes, not only filler distance.
    stable_relations = [relation for relation in RELATIONS if relation not in ("home", "workplace")]
    missing = (stable_relations[ordinal % len(stable_relations)] if long_form
               else tuple(RELATIONS)[ordinal % len(RELATIONS)])
    dynamic = "workplace" if missing == "home" else "home"
    complementary = [relation for relation in RELATIONS if relation not in (dynamic, missing)]
    rng.shuffle(complementary)
    complementary = ([relation for relation in stable_relations if relation != missing]
                     if long_form else complementary[:2])
    early = [add(focal, relation, 2007 + index) for index, relation in enumerate(complementary)]
    if long_form:
        for index, relation in enumerate(complementary):
            add(decoy, relation, 2007 + index)
    homes = []
    dynamic_updates = (8, 12, 20, 32, 50)[ordinal % 5] if long_form else 3 + ordinal % 5
    peer_rounds = (2, 3, 4, 5, 6)[ordinal % 5]
    peer_indices = {index * (dynamic_updates - 2) // peer_rounds for index in range(peer_rounds)}
    within_year = Counter()
    for index in range(dynamic_updates):
        date = None
        if long_form and index < dynamic_updates - 2:
            year = 2010 + (13 * index) // (dynamic_updates - 2)
            day = 2 * within_year[year] + 1
            within_year[year] += 1
            add(focal, "workplace", year, f"{year}-01-{day:02d}")
            date = f"{year}-01-{day + 1:02d}"
        elif long_form:
            year = 2023 + index - (dynamic_updates - 2)
        else:
            year = 2020 + index
        homes.append(add(focal, dynamic, year, date))
        if long_form and index in peer_indices:
            decoy_work = add(decoy, "workplace", year, f"{year}-02-{day:02d}")
            decoy_home = add(decoy, "home", year, f"{year}-02-{day + 1:02d}")
        elif not long_form and index == 0:
            decoy_home = add(decoy, dynamic, 2020)
        if not long_form:
            blocks.append("The record clerk checked a separate register that afternoon.")
    if not long_form:
        decoy_work = add(decoy, complementary[0], 2021)
    natural_receipt = None
    if long_form:
        if natural_rows is None or tokenizer is None:
            raise ValueError("long sources require the frozen natural pool and actual tokenizer")
        blocks, natural_receipt = _interleave_long_natural(blocks, events, natural_rows,
            tokenizer, split=original["split"], names=[focal, decoy], group=group,
            target_chunks=(60, 80, 100, 120, 150)[ordinal % 5], seed=seed)
    result = {"schema": original["schema"], "id": identifier, "group_id": group,
        "split": original["split"], "family": original["family"],
        "difficulty": original["difficulty"], "variant": "base", "blocks": blocks,
        "questions": [], "metadata": {
            "data_role": "formal_training", "generation_complete": True,
            "data_revision": old["data_revision"], "controlled_task_revision": REVISION,
            "evaluation_role": old["evaluation_role"], "source_memory_id": group,
            "source_namespace": REVISION, "parent_source_group_id": original["group_id"],
            "seed": seed, "names": [focal, decoy], "name_pool": original["split"],
            "focal_entity": focal, "source_events": events,
            "present_relations": (["home", "workplace", *complementary] if long_form else [dynamic, *complementary]),
            "missing_relation": missing,
            "focal_appearances": sum(event["entity"] == focal for event in events),
            "dependency_group_ids": [donor["source_group_id"]],
            "batch_type": "slot_retention_pool", "memory_role_target_fractions": ROLE_WEIGHTS,
            "formal_write_unit": "one relation sentence per raw source block; actual tokenizer chunks require trace audit",
            "slot_retention_trace_status": "pending_actual_runtime",
            "planned_dynamic_updates": len(homes), "memory_length_class": "long" if long_form else "short",
            "length_form": "long" if long_form else "short"}}
    if long_form:
        result["metadata"].update(natural_source_receipt=natural_receipt,
            tokenized_source_chunks=natural_receipt["actual_tokenized_chunks"],
            timeline_years=[min(event["year"] for event in events), max(event["year"] for event in events)],
            person_relation_counts={entity: len({event["relation"] for event in events if event["entity"] == entity})
                for entity in (focal, decoy)},
            person_write_counts={entity: sum(event["entity"] == entity for event in events) for entity in (focal, decoy)},
            long_training_eligible_from_stage=5, long_training_target_fraction=.08,
            forgetting_curve_design="observational write-distance bins; not matched causal interventions")
        result["metadata"]["dependency_group_ids"] += natural_receipt["source_group_ids"]
    specifications = [(homes[-1], "latest", "latest"), (homes[-2], "slot", homes[-2]["year"]),
        *[(event, "retain", "latest") for event in early], (decoy_home, "latest", "latest"),
        (decoy_work, "latest", "latest")]
    for index, (event, role, when) in enumerate(specifications):
        query = {"entity": event["entity"], "relation": event["relation"], "time": when,
                 "controlled_task_revision": REVISION}
        fact = "v7:fact:" + canonical([group, event["entity"], event["relation"], event[event["relation"]]])
        question = {"id": identifier + f":q{index}", "kind": "memory", "memory_role": role,
            "focal_entity": event["entity"], "question": "pending rendering", "query": query,
            "answer": event[event["relation"]], "original_gold": event[event["relation"]],
            "recall": [render_event(event)], "needs_recall": True,
            "support_event_ids": [event["event_id"]], "support_block_indices": [event["source_block_index"]],
            "fact_identity": fact, "semantic_group_id": fact,
            "gold_provenance": "independent relation event graph; runtime eviction not inferred from sentence count"}
        result["questions"].append(rewrite_controlled_question(question, split=result["split"],
            template_id=f"T{1 + (ordinal + index) % 4}", scoped=bool((ordinal + index) % 2),
            synonym_index=(ordinal // 2 + index) % 2))
    question = common_question(identifier + f":q{len(specifications)}", donor)
    question.update(fact_identity="v7:common:" + donor["source_id"],
                    semantic_group_id="v7:common:" + donor["source_id"])
    result["questions"].append(question)
    query = {"entity": focal, "relation": missing,
             "time": "latest" if (ordinal // len(RELATIONS)) % 2 == 0 else homes[-2]["year"],
             "controlled_task_revision": REVISION}
    fact = "v7:absence:" + canonical([group, query])
    question = {"id": identifier + f":q{len(specifications) + 1}", "kind": "absent", "question": "pending rendering",
        "query": query, "focal_entity": focal, "answer": "unknown", "original_gold": "unknown",
        "recall": [], "needs_recall": False, "support_event_ids": [], "support_block_indices": [],
        "fact_identity": fact, "semantic_group_id": fact,
        "absence_reason": "same_entity_missing_relation",
        "absence_scope": "only the provided stored private records; no open-world assertion"}
    result["questions"].append(rewrite_controlled_question(question, split=result["split"],
        template_id=f"T{1 + (ordinal + 2) % 4}", scoped=bool(ordinal % 2), synonym_index=ordinal % 2))
    for question in result["questions"]:
        if question.get("original_question") == "pending rendering":
            question["original_question"] = question["question"]
    validate_world(result)
    return result


def _interleave_long_natural(blocks, events, natural_rows, tokenizer, *, split, names, group,
                             target_chunks, seed):
    """Select source-only natural records and measure exact rendered chunks."""
    protected = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in names) + r")(?!\w)", re.I)
    candidates = []
    for row in natural_rows:
        if row.get("split") != split or protected.search(row.get("text", "")):
            continue
        if row.get("schema") != "v7_natural_40m_sentence_v1" or row.get("text_sha256") != canonical(row.get("text")):
            raise ValueError("long natural source text differs from its frozen identity")
        if not row.get("origins") or not row.get("source_group_ids") or not row.get("id"):
            raise ValueError("long filler requires the frozen natural-pool provenance")
        if any(origin.get("filler_split") != split for origin in row["origins"]):
            raise ValueError("long natural source crosses dataset splits")
        candidates.append(row)
    candidates.sort(key=lambda row: canonical([seed, group, row["id"]]))
    original = list(blocks)
    chosen, count = [], len(tokenize_source_blocks(tokenizer, original))
    for row in candidates:
        if count >= target_chunks:
            break
        chunks = len(tokenize_source_blocks(tokenizer, [row["text"]]))
        if chunks < 1 or count + chunks > 150:
            continue
        chosen.append(row)
        count += chunks
    if not 60 <= count <= 150 or count < target_chunks:
        raise ValueError("frozen natural source pool cannot realize the 60..150 chunk long-world contract")
    inserted = {}
    for index, row in enumerate(chosen):
        # Spread source-only filler across the timeline; never truncate facts.
        position = int(canonical([seed, group, "insertion", index])[:16], 16) % (len(original) + 1)
        inserted.setdefault(position, []).append(row["text"])
    final, mapping = [], {}
    for index in range(len(original) + 1):
        final.extend(inserted.get(index, []))
        if index < len(original):
            mapping[index] = len(final)
            final.append(original[index])
    for event in events:
        event["source_block_index"] = mapping[event["source_block_index"]]
    actual = len(tokenize_source_blocks(tokenizer, final))
    if actual != count or not 60 <= actual <= 150:
        raise AssertionError("actual rendered long chunks differ after natural interleaving")
    return final, {"schema": "v7_long_natural_source_v1", "split": split,
        "actual_tokenized_chunks": actual, "target_chunks": target_chunks,
        "source_tokens_sha256": canonical(tokenize_source_blocks(tokenizer, final)),
        "source_sentence_ids": [row["id"] for row in chosen],
        "source_group_ids": sorted({value for row in chosen for value in row["source_group_ids"]}),
        "natural_rows_sha256": canonical(chosen), "source_only_selection": True,
        "natural_tokenized_chunks": sum(len(tokenize_source_blocks(tokenizer, [row["text"]])) for row in chosen),
        "natural_chunk_fraction": sum(len(tokenize_source_blocks(tokenizer, [row["text"]])) for row in chosen) / actual,
        "generated_filler_sentences": 0}


def validate_world(world):
    if not is_slot_retention(world):
        raise ValueError("slot-retention task revision required")
    if world["family"] != "controlled_relation_time" or not 0 <= world["difficulty"] <= 4:
        raise ValueError("slot-retention pool belongs to controlled curriculum difficulties 0..4")
    questions, events = world["questions"], world["metadata"]["source_events"]
    long_form = world["metadata"].get("memory_length_class") == "long"
    retains = 3 if long_form else 2
    if Counter(q["kind"] for q in questions) != {"memory": 4 + retains, "common": 1, "absent": 1}:
        raise ValueError("slot-retention pool requires distinct memory facts plus common and absent")
    if Counter(q.get("memory_role") for q in questions if q["kind"] == "memory") != {"latest": 3, "slot": 1, "retain": retains}:
        raise ValueError("each source world must contain latest, slot and retain questions")
    if len({q["fact_identity"] for q in questions}) != len(questions):
        raise ValueError("question pool repeats independent facts")
    for event in events:
        if world["blocks"][event["source_block_index"]] != render_event(event):
            raise ValueError("event support differs from public source block")
    for q in questions:
        if q["kind"] == "common":
            donor = q["retention"]
            if any(q[key] != donor[key] for key in ("question", "answer", "original_gold", "source_id", "source_group_id", "origin_titles")):
                raise ValueError("screened common question changed")
            continue
        answer, support = resolve_query(events, q["query"])
        if answer != q["answer"] or q["original_gold"] != answer or support != q["support_event_ids"]:
            raise ValueError("slot-retention gold differs from independent events")
        selected = [event for event in events if event["event_id"] in support]
        if [event["source_block_index"] for event in selected] != q["support_block_indices"] or [render_event(event) for event in selected] != q["recall"]:
            raise ValueError("slot-retention supports do not match the public source")
        validate_controlled_surface(q, split=world["split"])
    if long_form:
        chunks = world["metadata"].get("tokenized_source_chunks")
        receipt = world["metadata"].get("natural_source_receipt", {})
        if type(chunks) is not int or not 60 <= chunks <= 150 or receipt.get("actual_tokenized_chunks") != chunks:
            raise ValueError("long source lacks actual tokenizer chunk-count evidence")
    return True


def choose_questions(world, batch, counts, *, seed, step):
    """Deficit-balanced role exposure without repeats within one update."""
    memories = [q for q in world["questions"] if q["kind"] == "memory"]
    selected = []
    for _ in range(2 if batch == "mixed" else 4):
        available = [q for q in memories if q not in selected]
        total = sum(counts.values()) + 1
        question = min(available, key=lambda q: (
            -(total * ROLE_WEIGHTS[q["memory_role"]] - counts[q["memory_role"]]),
            canonical([seed, step, q["id"]])))
        selected.append(question)
        counts[question["memory_role"]] += 1
    if batch == "mixed":
        selected += [next(q for q in world["questions"] if q["kind"] == kind) for kind in ("common", "absent")]
    return selected


def role_exposure_audit(worlds, stream):
    lookup = {(w["id"], q["id"]): q for w in worlds if is_slot_retention(w) for q in w["questions"]}
    stages = {}
    for entry in stream["entries"]:
        for reference in entry["questions"]:
            q = lookup.get((reference["world_id"], reference["question_id"]))
            if q and q["kind"] == "memory":
                counts = stages.setdefault(entry["stage_index"], Counter())
                counts[q["memory_role"]] += 1
    return {"schema": REVISION, "target_fractions": ROLE_WEIGHTS,
        "from_first_stage": bool(stages.get(0)) and set(stages[0]) == set(ROLE_WEIGHTS),
        "by_stage": [{"stage_index": index, "memory_questions": sum(counts.values()),
            "counts": dict(counts), "fractions": {role: counts[role] / sum(counts.values()) for role in ROLE_WEIGHTS}}
            for index, counts in sorted(stages.items()) if counts],
        "eviction_verified": False, "eviction_policy": "actual runtime trace required separately"}

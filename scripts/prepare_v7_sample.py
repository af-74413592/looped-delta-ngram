"""Build the CPU-only V7 train-design sample from verified local inputs.

The default sample has 400 complete source worlds and four questions per world:
320 worlds have two memory questions, one retained common question and one
absent question; 80 worlds have four memory questions. This is not a frozen
training schedule. Frequency-band assignments are requests for the separate
source-only capacity audit, not claims about measured F or actual row survival.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import copy
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare_v7_retention import (ARMS, CANDIDATE_SCHEMA, canonical, dump,
    file_sha, gold_fields, hotpot_normalize, read_jsonl, write_rows)
from v6_readout_contract import encode_target, question_prompt
from v7_text_contract import canonical_source_text, target_text, text_contract
from v7_question_contract import (RELATIONS, assign_controlled_surfaces,
    assert_source_lexicon_is_canonical, causal_token_audit, distribution_audit,
    validate_controlled_surface)
from v7_place_names import sample_place

SCHEMA = "v7_controlled_train_design_world_v1"
BANDS = ("F_le_5", "F_gt_5_le_10", "F_gt_10_le_20", "F_gt_20")
SOURCE_TEMPLATES = (
    "{name}'s private record for {year} gives the {relation_a} as {value_a} and the {relation_b} as {value_b}.",
    "{name}'s stored private entry for {year} lists the {relation_a} as {value_a} and the {relation_b} as {value_b}.",
    "{name}'s private file, dated {year}, records a {relation_a} of {value_a} and a {relation_b} of {value_b}.",
    "{name}'s stored private details for {year}: {relation_a} {value_a}; {relation_b} {value_b}.",
)


def verified_file(path, declared):
    path = Path(path)
    if (not path.is_file() or path.stat().st_size != declared["bytes"]
            or file_sha(path) != declared["sha256"]):
        raise ValueError("input bytes differ from the declared manifest: " + str(path))
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": declared["sha256"]}


def load_names(name_pool, source_manifest, *, split="train"):
    """Verify the retained split-specific name inventory without reading worlds."""
    if split not in ("train", "val", "test"):
        raise ValueError("unknown name split")
    manifest = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
    identity = verified_file(name_pool, manifest["sources"]["retained_name_pools"])
    pools = json.loads(Path(name_pool).read_text(encoding="utf-8"))["pools"]
    by_split = {}
    for pool_split in ("train", "val", "test"):
        entries = pools[pool_split]
        names = [entry["name"] if isinstance(entry, dict) else entry for entry in entries]
        if any(not isinstance(name, str) or not name.strip() or name != name.strip()
               or any(char in name for char in "\n\r\t") for name in names):
            raise ValueError("invalid retained name pool")
        by_split[pool_split] = set(names)
    if any(by_split[left] & by_split[right] for left, right in
           (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("retained name pools cross split boundaries")
    if len(by_split[split]) < 3:
        raise ValueError("at least three names are required in the requested split")
    return sorted(by_split[split]), {**identity, "pool": split,
        "train_names": len(by_split["train"]), "selected_names": len(by_split[split]),
        "source_manifest_sha256": file_sha(source_manifest)}


def load_retention(path, *, r_receipt=None, x_receipt=None):
    """Check complete R/X 8B provenance and keep candidate question/gold exact."""
    path = Path(path)
    path = path / "retained.jsonl" if path.is_dir() else path
    directory = path.parent
    summary_path = directory / "receipt.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (path.name != "retained.jsonl" or summary.get("schema") != "v7_retention_intersection_receipt_v1"
            or summary.get("status") != "complete" or summary.get("ready_for_paired_training") is not True
            or summary.get("counts", {}).get("processed") != summary.get("candidates")
            or summary.get("files", {}).get(path.name) != file_sha(path)):
        raise ValueError("retention requires a complete, byte-verified paired intersection")
    provenance, receipt_identities = {}, {}
    overrides = {"R": r_receipt, "X": x_receipt}
    for arm in ARMS:
        receipt_path = Path(overrides[arm]) if overrides[arm] else directory.parent / arm / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (file_sha(receipt_path) != summary["filter_receipts"][arm]["sha256"]
                or receipt.get("schema") != "v7_retention_filter_receipt_v1"
                or receipt.get("status") != "complete" or receipt.get("required_arms") != [arm]
                or receipt.get("counts", {}).get("processed") != summary["candidates"]
                or receipt.get("candidates") != summary["candidates"]
                or receipt.get("memory_used") is not False):
            raise ValueError("retention filter receipt is incomplete or differs: " + arm)
        p = receipt.get("provenance", {})
        if (p.get("model_repo") != "Qwen/Qwen3-8B" or p.get("base_parameters_frozen") is not True
                or p.get("candidates_sha256") != summary["candidates_sha256"]
                or p.get("greedy") is not True or not p.get("model_manifest_sha256")):
            raise ValueError("retention was not verified with the frozen question-only Qwen3-8B")
        provenance[arm] = p
        receipt_identities[arm] = {"path": str(receipt_path.resolve()), "sha256": file_sha(receipt_path)}
    for field in ("model_manifest_sha256", "model_repo", "model_revision", "dtype", "attention", "greedy",
                  "max_new_tokens", "code_sha256", "prompt_contract_sha256", "answer_contract_sha256"):
        if provenance["R"].get(field) is None or provenance["R"].get(field) != provenance["X"].get(field):
            raise ValueError("retention R/X provenance differs: " + field)
    rows, seen = list(read_jsonl(path)), set()
    if len(rows) != summary["counts"].get("retained_both"):
        raise ValueError("retained row count differs from the completed intersection")
    for row in rows:
        if (row.get("schema") != CANDIDATE_SCHEMA or row.get("split") != "train"
                or row.get("official_split") != "train" or row.get("kind") != "common"
                or row.get("source_group_id") != "hotpot:" + row["source_id"]
                or row.get("baseline_correct_by_arm") != {"R": True, "X": True}
                or row.get("ready_for_paired_training") is not True
                or row.get("conditional_retention_set") is not True
                or row["source_id"] in seen or not isinstance(row.get("origin_titles"), list)
                or not isinstance(row.get("question"), str) or not row["question"].strip()
                or hotpot_normalize(row["original_gold"]) in ("yes", "no", "noanswer")
                or any(row.get(key) != value for key, value in gold_fields(row["original_gold"]).items())):
            raise ValueError("invalid, duplicate or mixed-split paired retention row")
        seen.add(row["source_id"])
    return rows, {"path": str(path.resolve()), "sha256": file_sha(path),
        "intersection_receipt_sha256": file_sha(summary_path), "filter_receipts": receipt_identities,
        "model_repo": provenance["R"]["model_repo"], "model_revision": provenance["R"]["model_revision"],
        "model_manifest_sha256": provenance["R"]["model_manifest_sha256"],
        "retained_pool_size": len(rows), "conditional_retention_set": True}


def sample_names(names, rng):
    candidates, chosen = list(names), []
    rng.shuffle(candidates)
    for name in candidates:
        if any(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", other)
               or re.search(r"(?<!\w)" + re.escape(other) + r"(?!\w)", name) for other in chosen):
            continue
        chosen.append(name)
        if len(chosen) == 3:
            return chosen
    raise ValueError("need three non-containing TRAIN names for an unambiguous absent entity")


def source_graph(names, *, seed, index):
    """Construct all records before any question or retention row is inspected."""
    rng = random.Random(int(canonical(["v7_sample_source", seed, index])[:16], 16))
    focal, decoy, absent = sample_names(names, rng)
    appearances = 1 + (index // 4) % 5
    years = list(range(2020, 2020 + appearances))
    # Source-side counterbalancing is fixed before any question is constructed.
    # Each relation is present in some worlds and missing in others; the public
    # relation word alone therefore cannot determine an unknown label.
    missing_relation = tuple(RELATIONS)[(index + seed) % len(RELATIONS)]
    present_relations = [relation for relation in RELATIONS if relation != missing_relation]
    rng.shuffle(present_relations)
    used_values = set()
    birthplaces = {}

    def value():
        return sample_place(rng, used_values)

    def event(name, year, template):
        record = {"entity": name, "year": year, "template": template,
                  "relation_order": list(present_relations)}
        for relation in present_relations:
            if relation == "birthplace":
                # Historical records may change addresses/jobs; a person's
                # birthplace is not fabricated as a different place each year.
                if name not in birthplaces:
                    birthplaces[name] = value()
                record[relation] = birthplaces[name]
            else:
                record[relation] = value()
        return record

    # The two relations share one appearance. Separate relation blocks would
    # consume extra name slots and silently invalidate the K=2 history control.
    events = [event(focal, year, index % len(SOURCE_TEMPLATES)) for year in years]
    events.insert(rng.randrange(len(events) + 1), event(decoy, years[-1], (index + 1) % len(SOURCE_TEMPLATES)))
    for position, record in enumerate(events):
        record.update(event_id=f"event:{position:02d}", source_block_index=position)
    return {"focal_entity": focal, "decoy_entity": decoy, "absent_entity": absent,
        "focal_appearances": appearances, "present_relations": present_relations,
        "missing_relation": missing_relation, "events": events}


def render_event(record):
    relation_a, relation_b = record["relation_order"]
    return SOURCE_TEMPLATES[record["template"]].format(name=record["entity"], year=record["year"],
        relation_a=RELATIONS[relation_a], relation_b=RELATIONS[relation_b],
        value_a=record[relation_a], value_b=record[relation_b])


def memory_question(identifier, event, relation, *, latest, style):
    field = RELATIONS[relation]
    description = "latest " + field if latest else field + " in " + str(event["year"])
    if style % 2:
        wording = f"In the stored private records, what is the {description} for {event['entity']}?"
    else:
        wording = f"According to the stored private records, what is the {description} for {event['entity']}?"
    return {"id": identifier, "kind": "memory", "question": wording, "answer": event[relation],
        "original_gold": event[relation], "recall": [render_event(event)], "needs_recall": True,
        "support_event_ids": [event["event_id"]], "support_block_indices": [event["source_block_index"]],
        "query": {"entity": event["entity"], "relation": relation,
                  "time": "latest" if latest else event["year"]},
        "gold_provenance": "independent synthetic event graph; never a model completion"}


def common_question(identifier, candidate):
    # Keep the exact question used during 8B filtering, including whitespace.
    # Adding an otherwise helpful scope prefix would change the filtered prompt.
    return {"id": identifier, "kind": "common", "question": candidate["question"],
        "answer": candidate["answer"], "original_gold": candidate["original_gold"],
        "recall": [], "needs_recall": False, "support_event_ids": [], "support_block_indices": [],
        "source_id": candidate["source_id"], "source_group_id": candidate["source_group_id"],
        "origin_titles": list(candidate["origin_titles"]), "retention": copy.deepcopy(candidate)}


def absent_question(identifier, graph, *, same_entity, when="latest"):
    name = graph["focal_entity"] if same_entity else graph["absent_entity"]
    relation = graph["missing_relation"]
    field = RELATIONS[relation]
    description = "latest " + field if when == "latest" else field + " in " + str(when)
    wording = f"In the stored private records, what is the {description} for {name}?"
    return {"id": identifier, "kind": "absent", "question": wording, "answer": "unknown",
        "original_gold": "unknown", "recall": [], "needs_recall": False,
        "support_event_ids": [], "support_block_indices": [],
        "query": {"entity": name, "relation": relation, "time": when},
        "absence_reason": "same_entity_missing_relation" if same_entity else "entity_not_in_source",
        "absence_scope": "only the provided stored private records; no open-world assertion"}


def resolve_query(events, query):
    """Independent event-graph answer lookup, used to audit all synthetic gold."""
    candidates = [event for event in events if event["entity"] == query["entity"]
                  and query["relation"] in event
                  and (query["time"] == "latest" or event["year"] == query["time"])]
    if not candidates:
        return "unknown", []
    event = max(candidates, key=lambda item: item["year"])
    return event[query["relation"]], [event["event_id"]]


def validate_world(world):
    events = world["metadata"]["source_events"]
    present = world["metadata"]["present_relations"]
    missing = world["metadata"]["missing_relation"]
    if (len(present) != 2 or len(set(present)) != 2 or missing not in RELATIONS
            or set(present) != set(RELATIONS) - {missing}):
        raise ValueError("source must independently specify two present relations and one missing relation")
    for event in events:
        if (event["relation_order"] != present or set(event) & set(RELATIONS) != set(present)
                or any(not isinstance(event[relation], str) or not event[relation] for relation in present)):
            raise ValueError("source event relations differ from the source-only relation allocation")
    for entity in {event["entity"] for event in events}:
        births = {event["birthplace"] for event in events if event["entity"] == entity and "birthplace" in event}
        if len(births) > 1:
            raise ValueError("a person's birthplace cannot change across this sample's historical records")
    if world["blocks"] != [render_event(event) for event in events]:
        raise ValueError("raw source differs from the complete independent event graph")
    assert_source_lexicon_is_canonical(world["blocks"])
    if len(world["questions"]) != 4 or any(block.startswith(" ") for block in world["blocks"]):
        raise ValueError("four grouped questions and unmodified raw source are required")
    for question in world["questions"]:
        if question["kind"] == "common":
            candidate = question["retention"]
            if any(question[key] != candidate[key] for key in
                   ("question", "answer", "original_gold", "source_id", "source_group_id", "origin_titles")):
                raise ValueError("common question or independent gold changed after filtering")
            continue
        answer, support = resolve_query(events, question["query"])
        if answer != question["answer"] or support != question["support_event_ids"]:
            raise ValueError("synthetic gold/support differs from independent event lookup")
        matching = [event for event in events if event["event_id"] in support]
        if ([event["source_block_index"] for event in matching] != question["support_block_indices"]
                or [render_event(event) for event in matching] != question["recall"]):
            raise ValueError("Recall is not the exact supporting source block")
        query = question["query"]
        validate_controlled_surface(question, split=world["split"])
        if matching:
            entity_events = sorted((event for event in events if event["entity"] == query["entity"]),
                                   key=lambda event: event["year"])
            if matching[0] not in entity_events[-2:]:
                raise ValueError("sample history questions may only address the last two appearances")


def _balanced_memory_specs(graphs, absent_by_world, *, seed):
    """Choose source-supported semantic queries with exact 3:1 label balance.

    The source graphs already exist. This integral flow chooses among their
    public entity/relation/year queries; it never reads answers or changes a
    source. Each selected semantic query occurs once within a world.
    """
    quotas = Counter((q["query"]["relation"], str(q["query"]["time"])) for q in absent_by_world.values())
    quotas = {key: count * 3 for key, count in quotas.items()}
    candidates = []
    for index, graph in enumerate(graphs):
        focal = sorted((e for e in graph["events"] if e["entity"] == graph["focal_entity"]), key=lambda e: e["year"])
        decoy = next(e for e in graph["events"] if e["entity"] == graph["decoy_entity"])
        choices = [(event, relation, latest) for relation in graph["present_relations"]
                   for event, latest in ((focal[-1], True), (focal[-2] if len(focal) > 1 else focal[-1], False),
                                         (decoy, True), (decoy, False))]
        random.Random(int(canonical(["v7_query_candidates", seed, index])[:16], 16)).shuffle(choices)
        candidates.extend((index, spec, (spec[1], "latest" if spec[2] else str(spec[0]["year"])))
                          for spec in choices if (spec[1], "latest" if spec[2] else str(spec[0]["year"])) in quotas)
    world_nodes = list(range(1, len(graphs) + 1))
    first_candidate = len(world_nodes) + 1
    first_category = first_candidate + len(candidates)
    categories = {key: first_category + i for i, key in enumerate(sorted(quotas))}
    sink = first_category + len(categories)
    adjacency = [[] for _ in range(sink + 1)]

    def edge(left, right, capacity):
        forward = [right, capacity, len(adjacency[right])]
        adjacency[left].append(forward)
        adjacency[right].append([left, 0, len(adjacency[left]) - 1])
        return forward

    for index, node in enumerate(world_nodes):
        edge(0, node, 2 if index in absent_by_world else 4)
    references = []
    for offset, (index, spec, category) in enumerate(candidates):
        node = first_candidate + offset
        references.append((index, spec, edge(world_nodes[index], node, 1)))
        edge(node, categories[category], 1)
    for category, node in categories.items():
        edge(node, sink, quotas[category])

    total = 0
    while True:
        levels, queue = [-1] * len(adjacency), deque([0])
        levels[0] = 0
        while queue:
            node = queue.popleft()
            for target, capacity, _ in adjacency[node]:
                if capacity and levels[target] < 0:
                    levels[target] = levels[node] + 1
                    queue.append(target)
        if levels[sink] < 0:
            break
        cursors = [0] * len(adjacency)

        def push(node, available):
            if node == sink:
                return available
            while cursors[node] < len(adjacency[node]):
                item = adjacency[node][cursors[node]]
                target, capacity, reverse = item
                if capacity and levels[target] == levels[node] + 1:
                    sent = push(target, min(available, capacity))
                    if sent:
                        item[1] -= sent
                        adjacency[target][reverse][1] += sent
                        return sent
                cursors[node] += 1
            return 0

        while sent := push(0, sum(quotas.values())):
            total += sent
    if total != sum(quotas.values()):
        raise ValueError("source query diversity cannot satisfy matched memory/absent relation-year counts")
    chosen = [[] for _ in graphs]
    for index, spec, item in references:
        if item[1] == 0:
            chosen[index].append(spec)
    return chosen


def build_worlds(names, retained, *, seed=17, world_count=400, split="train"):
    if type(seed) is not int or type(world_count) is not int or world_count < 5 or world_count % 5:
        raise ValueError("world count must be a positive multiple of five; seed must be an integer")
    if split not in ("train", "val", "test"):
        raise ValueError("unknown sample split")
    common_count = world_count * 4 // 5
    if len(retained) < common_count:
        raise ValueError(f"need {common_count} distinct paired retained questions, got {len(retained)}")
    selected = sorted(retained, key=lambda row: (canonical(["v7_sample_common", seed, row["source_id"]]), row["source_id"]))[:common_count]
    if len({row["source_id"] for row in selected}) != common_count:
        raise ValueError("sample common sources must be distinct")
    if any(row["split"] != split for row in selected):
        raise ValueError("common retention rows must belong to the requested world split")
    planned_bands = [BANDS[index % len(BANDS)] for index in range(world_count)]
    random.Random(int(canonical(["v7_sample_bands", seed])[:16], 16)).shuffle(planned_bands)
    graphs = [source_graph(names, seed=seed, index=index) for index in range(world_count)]
    absent_by_world, absence_index = {}, 0
    for index, graph in enumerate(graphs):
        if index % 5 == 4:
            continue
        focal = sorted((e for e in graph["events"] if e["entity"] == graph["focal_entity"]), key=lambda e: e["year"])
        when = "latest" if absence_index % 2 == 0 else (focal[-2] if len(focal) > 1 else focal[-1])["year"]
        absent_by_world[index] = absent_question(f"v7:sample:{split}:{index:04d}:q3", graph,
            same_entity=absence_index // 2 % 2 == 0, when=when)
        absence_index += 1
    balanced_specs = _balanced_memory_specs(graphs, absent_by_world, seed=seed)
    worlds, cursor = [], 0
    for index in range(world_count):
        graph = graphs[index]
        blocks = [render_event(event) for event in graph["events"]]
        identifier = f"v7:sample:{split}:{index:04d}"
        focal = sorted((event for event in graph["events"] if event["entity"] == graph["focal_entity"]), key=lambda event: event["year"])
        mixed = index % 5 != 4
        questions = [memory_question(f"{identifier}:q{j}", event, relation, latest=latest, style=index)
                     for j, (event, relation, latest) in enumerate(balanced_specs[index])]
        common = None
        if mixed:
            common = selected[cursor]
            cursor += 1
            questions.extend([common_question(f"{identifier}:q2", common),
                              absent_by_world[index]])
        world = {"schema": SCHEMA, "id": identifier,
            "group_id": "v7:design:" + canonical([seed, graph["events"]]),
            "split": split, "family": "controlled_relation_time", "difficulty": min(len(focal) - 1, 2),
            "variant": "mixed" if mixed else "all_memory", "blocks": blocks, "questions": questions,
            "metadata": {"source": "controlled_private_event_graph", "sample_role": split + "_design_only",
                "names": [graph["focal_entity"], graph["decoy_entity"]], "name_pool": split,
                "focal_entity": graph["focal_entity"], "absent_entity": graph["absent_entity"],
                "source_events": graph["events"],
                "present_relations": list(graph["present_relations"]), "missing_relation": graph["missing_relation"],
                "focal_appearances": len(focal), "semantic_update_count": len(focal) - 1,
                "appearance_stratum": "zero_overwrite" if len(focal) == 1 else "two_appearances" if len(focal) == 2 else "three_to_five_appearances",
                "actual_key_overwrite_count": None, "actual_key_overwrite_audit": "pending tokenizer/collision replay",
                "planned_frequency_band": planned_bands[index], "measured_frequency_band": None,
                "frequency_band_is_measured": False, "natural_source_mixing": "pending separate source-only capacity pass",
                "formal_write_unit": "one complete public event per source block; both relations share that appearance",
                "source_conditioning": "seed, source index, split-specific name pool only; no question/gold/support selection",
                "dependency_group_ids": ["hotpot:" + common["source_id"]] if common else [],
                "common_retention": None if common is None else {key: copy.deepcopy(common[key]) for key in
                    ("id", "source_id", "source_group_id", "origin_titles", "source_record_sha256")}}}
        worlds.append(world)
    worlds = assign_controlled_surfaces(worlds, split=split, seed=seed)
    for world in worlds:
        validate_world(world)
    return worlds


def rendering_audit(world, tokenizer):
    sources = []
    for index, block in enumerate(world["blocks"]):
        rendered = canonical_source_text(block)
        ids = list(tokenizer.encode(rendered, add_special_tokens=False))
        if not ids or len(ids) > 128:
            raise ValueError("one controlled event must fit a single normalized 128-token source block")
        sources.append({"block_index": index, "raw_sha256": canonical(block), "rendered_text": rendered, "token_ids": ids})
    targets = []
    for question in world["questions"]:
        causal = None if question["kind"] == "common" else causal_token_audit(question, tokenizer)
        for arm in ARMS:
            prompt = question_prompt(tokenizer, question["question"], arm=arm)
            target = target_text(question, arm=arm)
            encoded = encode_target(tokenizer, prompt, target, arm=arm)
            if len(encoded["target_ids"]) > 256:
                raise ValueError("sample target exceeds the unchanged 256-token decoding budget")
            targets.append({"question_id": question["id"], "kind": question["kind"], "arm": arm,
                "causal_query_audit": causal,
                "target_text": target, "target_token_ids": encoded["target_ids"],
                "target_tokens_including_eos": len(encoded["target_ids"])})
    return {"world_id": world["id"], "sources": sources, "targets": targets}


def prepare_sample(retention_path, name_pool, source_manifest, tokenizer, out, *, seed=17,
                   r_receipt=None, x_receipt=None, tokenizer_identity=None, natural_pool=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if natural_pool is not None:
        raise ValueError("sample construction no longer accepts a natural pool; append formal 40M filler in the separate capacity pass")
    retained, retention_identity = load_retention(retention_path, r_receipt=r_receipt, x_receipt=x_receipt)
    names, name_identity = load_names(name_pool, source_manifest)
    worlds = build_worlds(names, retained, seed=seed)
    rendered = [rendering_audit(world, tokenizer) for world in worlds]
    counts = Counter(question["kind"] for world in worlds for question in world["questions"])
    target_counts = Counter()
    for row in rendered:
        for target in row["targets"]:
            target_counts[target["arm"] + "/" + target["kind"]] += target["target_tokens_including_eos"]
    out.mkdir(parents=True)
    write_rows(out / "worlds.jsonl", worlds)
    write_rows(out / "rendering.jsonl", rendered)
    manifest = {"schema": "v7_controlled_train_design_sample_v1", "status": "complete", "seed": seed,
        "world_count": len(worlds), "question_count": sum(counts.values()), "questions_by_kind": dict(counts),
        "worlds_by_variant": dict(Counter(world["variant"] for world in worlds)),
        "worlds_by_appearance_stratum": dict(Counter(world["metadata"]["appearance_stratum"] for world in worlds)),
        "worlds_by_planned_frequency_band": dict(Counter(world["metadata"]["planned_frequency_band"] for world in worlds)),
        "absent_by_reason": dict(Counter(question["absence_reason"] for world in worlds for question in world["questions"] if question["kind"] == "absent")),
        "target_tokens_including_eos_by_arm_and_kind": dict(target_counts),
        "retention": retention_identity, "name_pool": name_identity, "tokenizer": tokenizer_identity,
        "natural_pool": None, "common_source_exclusion": {"status": "not_applicable",
            "reason": "formal filler uses the original 40M natural pool; no Hotpot source/title exclusion",
            "input_retained_both": len(retained), "excluded_union": 0},
        "question_distribution": distribution_audit(worlds),
        "natural_mixing_requires_bound_pool": True,
        "text_contract": text_contract(), "split_policy": "TRAIN/design only; source and common dependency groups retained; no evaluation split created",
        "input_allowlist": ["blocks", "questions[].question"], "metadata_is_offline_only": True,
        "source_policy": "complete source graph rendered before questions; no query/gold-specific trimming, reordering or source markers",
        "history_policy": "only last two semantic appearances queried; actual key survival and overwrite counts require separate replay",
        "capacity_status": "planned bands only; natural-source mixing, exact F and actual hits are separate pending audits",
        "ready_for_training": False, "gpu_used": False, "model_calls": 0, "training_started": False,
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": file_sha(out / name)} for name in ("worlds.jsonl", "rendering.jsonl")},
        "source_code_sha256": {name: file_sha(ROOT / "scripts" / name) for name in
            ("prepare_v7_sample.py", "v7_question_contract.py", "v7_text_contract.py", "v7_answer_contract.py", "v6_readout_contract.py")}}
    dump(out / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retention", type=Path, required=True, help="complete R/X intersection directory or retained.jsonl")
    parser.add_argument("--r-receipt", type=Path, help="default: intersection parent/R/receipt.json")
    parser.add_argument("--x-receipt", type=Path, help="default: intersection parent/X/receipt.json")
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "data/v5_rerun_20261102/manifest.json")
    parser.add_argument("--name-pool", type=Path, default=ROOT / "results/backattn_zero_check_20261029/dataset.json")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "models/Qwen3-0.6B")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    tokenizer_identity = {name: verified_file(args.tokenizer / name, declared)
                          for name, declared in source_manifest["tokenizer_files"].items()}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    receipt = prepare_sample(args.retention, args.name_pool, args.source_manifest, tokenizer, args.out,
        seed=args.seed, r_receipt=args.r_receipt, x_receipt=args.x_receipt,
        tokenizer_identity=tokenizer_identity)
    print(json.dumps({"status": receipt["status"], "worlds": receipt["world_count"],
                      "questions_by_kind": receipt["questions_by_kind"], "out": str(args.out.resolve())}))


if __name__ == "__main__":
    main()

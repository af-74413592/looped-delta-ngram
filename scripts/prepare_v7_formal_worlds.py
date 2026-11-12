"""Generate fresh formal V7 source worlds, then measure interleaved pressure.

The 400-world diagnostic dataset is never read. Sources are generated in a
separate namespace before question assignment. All official inputs keep their
original split; common labels come only from the completed frozen 8B filters.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import copy
from functools import lru_cache
import hashlib
import heapq
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare_v7_sample import (load_names, load_retention, sample_names, render_event,
    memory_question, common_question, absent_question, resolve_query, validate_world,
    )
from prepare_v7_retention import canonical, file_sha, read_jsonl, dump
from v7_place_names import sample_place, contract as place_contract
from v7_question_contract import (RELATIONS, TRAIN_TEMPLATES, assign_controlled_surfaces,
    rewrite_babi_question, causal_token_audit, distribution_audit)
from v7_curriculum_inputs import WORLD_SCHEMA, load_worlds

BASE_SCHEMA = "v7_formal_source_generation_v2"
FINAL_SCHEMA = "v7_formal_interleaved_worlds_v2"
DATA_REVISION = "v7_independent_facts_v2"
SOURCE_NAMESPACE = "v7/independent-facts-v2"
SEED = 17
SPLITS = ("train", "val", "test")
BATCH_TYPES = {"mixed": {"memory": 2, "common": 1, "absent": 1}, "memory4": {"memory": 4}}
HISTORICAL_DRIFT_SHA256 = "68dd6b04cdd8fdca8677442c9d1a858387c058ae2fb98aaeb3bf665d8fe1c3b2"


@lru_cache(maxsize=8192)
def _name_pattern(name, flags=0):
    """Cache only deterministic regex compilation; matching rules are unchanged."""
    return re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", flags)


def historical_drift_exclusions(path):
    if file_sha(path) != HISTORICAL_DRIFT_SHA256:
        raise ValueError("historical drift must be the original frozen V6 16-world plan")
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = {row["group_id"] for row in plan["worlds"]}
    if len(plan["worlds"]) != 16 or len(groups) != 16 or plan["total_tokens"] != 32768:
        raise ValueError("historical drift world or token count changed")
    return groups, {"path": str(Path(path).resolve()), "sha256": file_sha(path),
        "group_ids": sorted(groups), "worlds": 16, "tokens": 32768,
        "policy": "exclude historical drift mothers from all new official worlds and common donors"}


def role_for_group(split, group):
    if split != "val":
        return "training" if split == "train" else "final_test"
    return ("soft_read_calibration" if int(canonical(["v7/val-role", SEED, group])[:16], 16) % 5 == 0
            else "checkpoint_selection")


def _write_rows(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def _semantic_common(identifier, candidate):
    question = common_question(identifier, candidate)
    question["semantic_group_id"] = "v7:common:" + candidate["source_id"]
    question["fact_identity"] = question["semantic_group_id"]
    question["original_question"] = candidate["question"]
    return question


class Donors:
    def __init__(self, by_split):
        self.rows = defaultdict(list)
        for split, rows in by_split.items():
            for row in rows:
                if row["split"] != split:
                    raise ValueError("common donor split cannot be reassigned")
                self.rows[(split, role_for_group(split, row["source_group_id"]))].append(row)
        for key, rows in self.rows.items():
            rows.sort(key=lambda row: canonical(["v7/formal-common-order", SEED, row["source_id"]]))

    def choose(self, world, index):
        rows = self.rows[(world["split"], world["metadata"]["evaluation_role"])]
        if not rows:
            raise ValueError("no independently screened common donors for " + str((world["split"], world["metadata"]["evaluation_role"])))
        protected = world["metadata"].get("names", [])
        for offset in range(len(rows)):
            candidate = rows[(index + offset) % len(rows)]
            public = candidate["question"] + " " + candidate["answer"]
            if (candidate["source_group_id"] != world["group_id"] and not any(
                    _name_pattern(name, re.I).search(public) for name in protected)):
                return candidate
        raise ValueError("all fixed common donors mention a protected source entity")


def controlled_graph(names, *, split, difficulty, index):
    """Fresh public graph. The name/value/ordering RNG never sees questions."""
    rng = random.Random(int(canonical([SOURCE_NAMESPACE, SEED, split, difficulty, index])[:16], 16))
    focal, decoy, absent = sample_names(names, rng)
    appearances = 1 if difficulty < 2 else 2 if difficulty == 2 else (1 if difficulty == 3 else 2 + index % 4)
    missing = tuple(RELATIONS)[(index + difficulty) % 3]
    present = [relation for relation in RELATIONS if relation != missing]
    rng.shuffle(present)
    used, births = set(), {}

    def event(entity, year, template):
        row = {"entity": entity, "year": year, "template": template, "relation_order": list(present)}
        for relation in present:
            if relation == "birthplace":
                if entity not in births:
                    births[entity] = sample_place(rng, used)
                row[relation] = births[entity]
            else:
                row[relation] = sample_place(rng, used)
        return row

    years = list(range(2020, 2020 + appearances))
    events = [event(focal, year, index % 4) for year in years]
    events.insert(rng.randrange(len(events) + 1), event(decoy, years[-1], (index + 1) % 4))
    extra_count = 6 if difficulty == 1 else 18 if difficulty == 3 else 0
    # k=0 consumes no RNG, so skip the unused candidate scan in d0/d2/d4.
    extras = ([name for name in names if name not in (focal, decoy, absent)
              and not any(_name_pattern(name).search(other) or _name_pattern(other).search(name)
                          for other in (focal, decoy, absent))] if extra_count else [])
    for extra in rng.sample(extras, extra_count):
        events.insert(rng.randrange(len(events) + 1), event(extra, years[-1], rng.randrange(4)))
    for position, row in enumerate(events):
        row.update(event_id=f"event:{position:03d}", source_block_index=position)
    return {"focal_entity": focal, "decoy_entity": decoy, "absent_entity": absent,
            "focal_appearances": appearances, "present_relations": present,
            "missing_relation": missing, "events": events}


def controlled_fact_key(event, relation):
    """One source fact, regardless of latest/year wording or static repeats.

    Values are independently sampled without replacement except birthplace,
    which is immutable. Collapsing repeated values is conservative: observing
    the same entity/relation/value at another year never manufactures a fact.
    """
    return event["entity"], relation, event[relation]


def distinct_balanced_memory_specs(graphs, absent_by_world, *, seed):
    """Integral flow with a capacity-one node for every independent fact.

    Relation/year counts retain the exact 3:1 memory/absent distribution, but
    a latest query and a dated query cannot consume the same fact twice.
    Source generation has already completed and is never changed by the flow.
    """
    quotas = Counter((q["query"]["relation"], str(q["query"]["time"]))
                     for q in absent_by_world.values())
    quotas = {key: count * 3 for key, count in quotas.items()}
    candidates, facts = [], {}
    for index, graph in enumerate(graphs):
        focal = sorted((e for e in graph["events"] if e["entity"] == graph["focal_entity"]),
                       key=lambda e: e["year"])
        decoy = next(e for e in graph["events"] if e["entity"] == graph["decoy_entity"])
        choices = [(event, relation, latest) for relation in graph["present_relations"]
                   for event, latest in ((focal[-1], True),
                       (focal[-2] if len(focal) > 1 else focal[-1], False),
                       (decoy, True), (decoy, False))]
        random.Random(int(canonical([SOURCE_NAMESPACE, "queries", seed, index])[:16], 16)).shuffle(choices)
        for spec in choices:
            category = spec[1], "latest" if spec[2] else str(spec[0]["year"])
            if category in quotas:
                fact = index, controlled_fact_key(spec[0], spec[1])
                facts.setdefault(fact, len(facts))
                candidates.append((index, spec, fact, category))
    first_fact = len(graphs) + 1
    first_candidate = first_fact + len(facts)
    first_category = first_candidate + len(candidates)
    categories = {key: first_category + i for i, key in enumerate(sorted(quotas))}
    sink = first_category + len(categories)
    adjacency = [[] for _ in range(sink + 1)]

    def edge(left, right, capacity):
        forward = [right, capacity, len(adjacency[right])]
        adjacency[left].append(forward)
        adjacency[right].append([left, 0, len(adjacency[left]) - 1])
        return forward

    for index in range(len(graphs)):
        edge(0, index + 1, 2 if index in absent_by_world else 4)
    for (index, fact), offset in facts.items():
        edge(index + 1, first_fact + offset, 1)
    references = []
    for offset, (index, spec, fact, category) in enumerate(candidates):
        node = first_candidate + offset
        references.append((index, spec, edge(first_fact + facts[fact], node, 1)))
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
        raise ValueError("independent source facts cannot satisfy matched memory/absent relation-year counts")
    chosen = [[] for _ in graphs]
    for index, spec, item in references:
        if item[1] == 0:
            chosen[index].append(spec)
    for index, specs in enumerate(chosen):
        expected = 2 if index in absent_by_world else 4
        if len(specs) != expected or len({controlled_fact_key(e, r) for e, r, _ in specs}) != expected:
            raise AssertionError("controlled memory questions repeat a source fact")
    return chosen


def controlled_worlds(names, donors, *, split, difficulty, count):
    if count < 20 or count % 5:
        raise ValueError("formal controlled mother count must be a multiple of five >=20")
    graphs = [controlled_graph(names, split=split, difficulty=difficulty, index=i) for i in range(count)]
    absent, ordinal = {}, 0
    for i, graph in enumerate(graphs):
        if i % 5 == 4:
            continue
        focal = sorted((e for e in graph["events"] if e["entity"] == graph["focal_entity"]), key=lambda e: e["year"])
        when = "latest" if ordinal % 2 == 0 else focal[-2 if len(focal) > 1 else -1]["year"]
        absent[i] = absent_question(f"formal:{split}:d{difficulty}:g{i:05d}:q3", graph,
                                   same_entity=ordinal // 2 % 2 == 0, when=when)
        ordinal += 1
    specs = distinct_balanced_memory_specs(graphs, absent, seed=SEED)
    rows = []
    for i, graph in enumerate(graphs):
        identifier = f"v7:independent-facts-v2:{split}:d{difficulty}:g{i:05d}:base"
        group = f"v7:independent-facts-v2:source:{split}:d{difficulty}:g{i:05d}"
        mixed = i in absent
        role = role_for_group(split, group)
        world = {"schema": WORLD_SCHEMA, "id": identifier, "group_id": group, "split": split,
            "family": "controlled_relation_time", "difficulty": difficulty, "variant": "base",
            "blocks": [render_event(event) for event in graph["events"]], "questions": [],
            "metadata": {"data_role": "formal_training", "generation_complete": False,
                "evaluation_role": role, "batch_type": "mixed" if mixed else "memory4",
                "source": "independent_formal_private_event_graph", "source_namespace": SOURCE_NAMESPACE,
                "data_revision": DATA_REVISION,
                "source_memory_id": group,
                "seed": SEED, "names": sorted({e["entity"] for e in graph["events"]}),
                "name_pool": split, "focal_entity": graph["focal_entity"], "absent_entity": graph["absent_entity"],
                "source_events": graph["events"], "present_relations": graph["present_relations"],
                "missing_relation": graph["missing_relation"], "focal_appearances": graph["focal_appearances"],
                "semantic_update_count": graph["focal_appearances"] - 1,
                "appearance_stratum": ("zero_overwrite" if graph["focal_appearances"] == 1 else
                    "two_appearances" if graph["focal_appearances"] == 2 else "three_to_five_appearances"),
                "dependency_group_ids": [], "place_inventory": place_contract(),
                "formal_write_unit": "one complete public event per source block",
                "source_conditioning": "fixed seed, split-specific name pool, source difficulty and source index only"}}
        world["questions"] = [memory_question(f"{identifier}:q{j}", event, relation, latest=latest, style=i)
            for j, (event, relation, latest) in enumerate(specs[i])]
        for question, (event, relation, _) in zip(world["questions"], specs[i]):
            fact = "v7:fact:" + canonical([group, *controlled_fact_key(event, relation)])
            question.update(fact_identity=fact, semantic_group_id=fact)
        if mixed:
            donor = donors.choose(world, i + difficulty * count)
            absent[i]["id"] = f"{identifier}:q3"
            absent[i]["semantic_group_id"] = "v7:absence:" + canonical([group, absent[i]["query"]])
            absent[i]["fact_identity"] = absent[i]["semantic_group_id"]
            world["questions"] += [_semantic_common(f"{identifier}:q2", donor), absent[i]]
            world["metadata"]["dependency_group_ids"].append(donor["source_group_id"])
        rows.append(world)
    rows = assign_controlled_surfaces(rows, split=split, seed=SEED)
    for world in rows:
        validate_world(world)
    if not distribution_audit(rows)["exact_joint_distribution_match"]:
        raise ValueError("formal controlled memory/absent surfaces do not match")
    return rows


def _official_support_indices(world, question):
    numbers = world["metadata"].get("source_line_numbers", [])
    sources = world["metadata"].get("support_source_ids", [])
    if numbers and sources and len(numbers) == len(world["blocks"]):
        indices = [numbers.index(int(source.rsplit(":s", 1)[1])) for source in sources]
        if [world["blocks"][index] for index in indices] == question["recall"]:
            return indices
    indices = []
    for support in question["recall"]:
        matches = [index for index, block in enumerate(world["blocks"]) if support == block]
        if len(matches) != 1:
            raise ValueError("official support must have an unambiguous source-line identity")
        indices.append(matches[0])
    return indices


def babi_worlds(original, names, donors, ordinal):
    """One official question-prefix source, never a story-final rewrite."""
    from prepare_v7_pressure_sources import adapt_original_babi_world
    from v7_babi_facts import official_babi_fact
    raw_source_sha256 = canonical(original)
    adapted_source_sha256 = canonical(adapt_original_babi_world(original))
    q = official_babi_fact(original, seed=SEED)
    family, split = original["family"], original["split"]
    sources = original["blocks"]
    base = {**copy.deepcopy(original), "schema": WORLD_SCHEMA,
        "id": "v7:independent-facts-v2:" + original["id"],
        "metadata": {**copy.deepcopy(original["metadata"]), "data_role": "formal_training",
            "generation_complete": False, "evaluation_role": role_for_group(split, original["group_id"]),
            "data_revision": DATA_REVISION, "source_namespace": SOURCE_NAMESPACE,
            "source_memory_id": original["id"], "batch_type": "babi_fact_pool",
            "dependency_group_ids": [], "source_world_sha256": raw_source_sha256,
            "raw_source_world_sha256": raw_source_sha256,
            "adapted_source_world_sha256": adapted_source_sha256,
            "source_changed": False, "semantic_views_are_distinct_facts": False,
            "official_question_prefix_preserved": True,
            "memory_fact_policy": "one original official question with its official gold and support",
            "names": sorted(set(re.findall(r"\b(Mary|John|Daniel|Sandra)\b", "\n".join(sources))))}}
    q["id"] = base["id"] + ":memory"
    donor = donors.choose(base, ordinal)
    base["metadata"]["dependency_group_ids"].append(donor["source_group_id"])
    base["questions"] = [q, _semantic_common(base["id"] + ":common", donor)]
    source_text = "\n".join(sources)
    if family == "babi_qa1":
        targets = [name for name in names if not _name_pattern(name).search(source_text)]
    else:
        targets = [obj for obj in ("apple", "football", "milk") if not re.search(r"\b" + obj + r"\b", source_text)]
    if not targets:
        return [base]
    target = targets[int(canonical([SEED, base["group_id"], "absent-target"])[:16], 16) % len(targets)]
    absent = {"id": base["id"] + ":absent", "semantic_group_id": base["id"] + ":absent:" + target,
        "kind": "absent", "question": "Where is " + ("the " if family == "babi_qa2" else "") + target + "?",
        "answer": "unknown", "original_gold": "unknown", "recall": [], "needs_recall": False,
        "support_block_indices": [], "query": {**q["query"], "entity": target},
        "absence_proof": {"rule": "target never appears in complete original symbolic event stream",
                          "source_sha256": canonical(sources), "entity": target}}
    absent["fact_identity"] = absent["semantic_group_id"]
    surface = q["question_surface"]
    base["questions"].append(rewrite_babi_question(absent, absent["query"], task=family, split=split,
        template_id=surface["template_id"], scoped=surface["scoped"], source_blocks=sources))
    return [base]


def hotpot_world(original):
    world = copy.deepcopy(original)
    world.update(schema=WORLD_SCHEMA, id="v7:independent-facts-v2:" + original["id"])
    world["metadata"].update(data_role="formal_training", generation_complete=False,
        evaluation_role=role_for_group(world["split"], world["group_id"]), batch_type="hotpot_single",
        data_revision=DATA_REVISION, source_namespace=SOURCE_NAMESPACE, source_memory_id=original["id"],
        dependency_group_ids=[], source_world_sha256=canonical(original),
        source_changed=False, semantic_views_are_distinct_facts=False)
    q = copy.deepcopy(original["questions"][0])
    q.setdefault("original_gold", q["answer"])
    q["semantic_group_id"] = "v7:official:" + q["id"]
    q["fact_identity"] = q["semantic_group_id"]
    q["original_question"] = q["question"]
    q.update(id=world["id"] + ":memory", question_view="official")
    world["questions"] = [q]
    return world


def _titles(world):
    meta = world["metadata"]
    for key in ("context_titles", "origin_titles", "titles"):
        if isinstance(meta.get(key), list):
            return set(meta[key])
    return {text.split(":", 1)[0] for text in world["blocks"]}


def choose_official(path, expected, *, split, babi_limit, hotpot_limit, excluded_titles,
                    excluded_groups=(), locked_hotpot_ids=None):
    if file_sha(path) != expected["sha256"] or Path(path).stat().st_size != expected["bytes"]:
        raise ValueError("official source projection changed: " + str(path))
    if locked_hotpot_ids is not None and len(locked_hotpot_ids) != hotpot_limit:
        raise ValueError("locked Hotpot identities differ from the requested heldout count")
    mothers, hotpot, counts = defaultdict(list), [], Counter()
    for world in read_jsonl(path):
        family = world["family"]
        if world["split"] != split:
            raise ValueError("split-specific input contains another split")
        if world["variant"] != "base" or family not in ("babi_qa1", "babi_qa2", "hotpotqa"):
            continue
        if world["group_id"] in excluded_groups:
            counts[family + "/excluded_historical_drift_worlds"] += 1
            continue
        rank = int(canonical(["v7/formal-official", SEED, world["id"]]), 16)
        if family.startswith("babi_"):
            key = (family, world["group_id"])
            mothers[key].append((rank, world))
        elif _titles(world) & excluded_titles:
            if locked_hotpot_ids is not None and world["id"] in locked_hotpot_ids:
                raise ValueError("locked heldout Hotpot source overlaps the expanded training documents")
            counts["hotpot_excluded_document_overlap"] += 1
        else:
            counts["hotpotqa/eligible_groups"] += 1
            if locked_hotpot_ids is not None:
                if world["id"] in locked_hotpot_ids:
                    heapq.heappush(hotpot, (-rank, world["id"], world))
            elif len(hotpot) < hotpot_limit:
                heapq.heappush(hotpot, (-rank, world["id"], world))
            elif rank < -hotpot[0][0]:
                heapq.heapreplace(hotpot, (-rank, world["id"], world))
    selected = []
    for family in ("babi_qa1", "babi_qa2"):
        values = sorted((value for (name, _), value in mothers.items() if name == family),
                        key=lambda items: min(rank for rank, _ in items))
        if babi_limit is not None and len(values) < babi_limit:
            raise ValueError("insufficient official bAbI mother groups: " + family + "/" + split)
        selected_groups = values if babi_limit is None else values[:babi_limit]
        selected += [world for group in selected_groups for _, world in sorted(group, key=lambda row: row[1]["id"])]
        counts[family + "/eligible_groups"] = len(values)
        counts[family + "/eligible_question_prefixes"] = sum(map(len, values))
        counts[family + "/selected_groups"] = len(selected_groups)
        counts[family + "/selected_question_prefixes"] = sum(map(len, selected_groups))
    if len(hotpot) < hotpot_limit:
        raise ValueError("insufficient document-isolated Hotpot groups: " + split)
    if locked_hotpot_ids is not None and {row[1] for row in hotpot} != set(locked_hotpot_ids):
        raise ValueError("locked heldout Hotpot source is missing from the original projection")
    selected += [row[2] for row in sorted(hotpot, key=lambda item: -item[0])]
    counts["hotpotqa/selected_groups"] = len(hotpot)
    return selected, dict(counts)


def _controlled_source_digest(world):
    return canonical({"blocks": world["blocks"], "source_events": world["metadata"]["source_events"]})


def load_locked_base(path):
    """Read a byte-bound parent without retaining its large source payloads."""
    path = Path(path)
    if path.is_dir():
        path = path / "base_worlds.jsonl"
    manifest_path = path.parent / "manifest.json"
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_sha = file_sha(path)
    if (receipt.get("schema") != BASE_SCHEMA or receipt.get("status") != "complete"
            or receipt.get("data_revision") != DATA_REVISION or receipt.get("seed") != SEED
            or receipt.get("source_namespace") != SOURCE_NAMESPACE
            or receipt.get("files", {}).get(path.name) != source_sha):
        raise ValueError("locked parent base identity differs")
    locked = {"receipt": receipt, "rows": {}, "controlled_sources": {}, "train_hotpot_rows": {},
        "train_hotpot_ids": set(), "heldout_hotpot_ids": {"val": set(), "test": set()},
        "heldout_hotpot_titles": set(), "world_count": 0}
    identifiers = set()
    for world in read_jsonl(path):
        if world["id"] in identifiers:
            raise ValueError("duplicate source world in locked parent")
        identifiers.add(world["id"])
        locked["world_count"] += 1
        if world["split"] != "train" or world["family"].startswith("babi_"):
            locked["rows"][world["id"]] = canonical(world)
        elif world["family"] == "controlled_relation_time":
            locked["controlled_sources"][world["id"]] = _controlled_source_digest(world)
        if world["family"] == "hotpotqa":
            source_id = world["metadata"]["source_memory_id"]
            if world["split"] == "train":
                locked["train_hotpot_ids"].add(source_id)
                locked["train_hotpot_rows"][world["id"]] = canonical(world)
            else:
                locked["heldout_hotpot_ids"][world["split"]].add(source_id)
                locked["heldout_hotpot_titles"].update(_titles(world))
    if locked["world_count"] != receipt["worlds"]:
        raise ValueError("locked parent base world count differs")
    locked["identity"] = {"path": str(path.resolve()), "sha256": source_sha,
        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": file_sha(manifest_path)}
    return locked


def verify_locked_expansion(worlds, locked):
    """Compare complete bAbI/heldout rows and old controlled public sources."""
    rows, sources, train_hotpot = {}, {}, set()
    for world in worlds:
        if world["split"] != "train" or world["family"].startswith("babi_"):
            rows[world["id"]] = canonical(world)
        elif world["family"] == "controlled_relation_time":
            sources[world["id"]] = _controlled_source_digest(world)
        if world["split"] == "train" and world["family"] == "hotpotqa":
            train_hotpot.add(world["metadata"]["source_memory_id"])
            if (world["id"] in locked["train_hotpot_rows"]
                    and canonical(world) != locked["train_hotpot_rows"][world["id"]]):
                raise ValueError("expanded Hotpot pool changed an original training source world")
            if _titles(world) & locked["heldout_hotpot_titles"]:
                raise ValueError("expanded training Hotpot overlaps locked heldout documents")
    if rows != locked["rows"]:
        raise ValueError("all original bAbI and heldout source worlds must remain byte-content equivalent")
    if any(sources.get(key) != digest for key, digest in locked["controlled_sources"].items()):
        raise ValueError("expanded controlled data changed or removed an existing public source")
    if not locked["train_hotpot_ids"] <= train_hotpot:
        raise ValueError("expanded Hotpot pool removed an original training source")
    return {"parent": locked["identity"],
        "policy": "rebuild controlled questions at the expanded global quotas; preserve original controlled public sources; reconstruct all bAbI and heldout rows identically; expand ranked train Hotpot while excluding every locked heldout title",
        "unchanged_babi_and_heldout_worlds": len(rows),
        "unchanged_controlled_public_sources": len(locked["controlled_sources"]),
        "preserved_train_hotpot_sources": len(locked["train_hotpot_ids"]),
        "new_train_hotpot_sources": len(train_hotpot - locked["train_hotpot_ids"]),
        "excluded_locked_heldout_hotpot_titles": len(locked["heldout_hotpot_titles"]),
        "all_comparisons_passed": True}


def prepare_bases(args):
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    source_manifest = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
    locked_path = getattr(args, "locked_base", None)
    locked = None if locked_path is None else load_locked_base(locked_path)
    excluded_groups, historical_receipt = historical_drift_exclusions(args.historical_drift_plan)
    train, train_receipt = load_retention(args.train_retention)
    from prepare_v7_heldout_retention import load_retention as load_heldout
    heldout, heldout_receipt = load_heldout(args.heldout_retention, args.heldout_candidates,
        r_dir=Path(args.heldout_retention).parent / "R", x_dir=Path(args.heldout_retention).parent / "X",
        expected_model_manifest_sha256=train_receipt["model_manifest_sha256"])
    if locked is not None:
        previous = locked["receipt"]
        if (previous["source_manifest_sha256"] != file_sha(args.source_manifest)
                or previous["train_retention"] != train_receipt
                or previous["heldout_retention_sha256"] != file_sha(Path(args.heldout_retention) / "receipt.json")
                or any(previous["requested_mother_counts"][family][split] != getattr(args, family + "_" + split)
                       for family in ("controlled", "babi", "hotpot") for split in ("val", "test"))):
            raise ValueError("locked expansion requires unchanged original inputs, donors and heldout counts")
    by_split = {"train": train, **{split: [row for row in heldout if row["split"] == split] for split in ("val", "test")}}
    historical_receipt["excluded_common_donors_by_split"] = {
        split: sum(row["source_group_id"] in excluded_groups for row in rows)
        for split, rows in by_split.items()}
    by_split = {split: [row for row in rows if row["source_group_id"] not in excluded_groups]
                for split, rows in by_split.items()}
    donors = Donors(by_split)
    all_worlds, reports, names_identity = [], {}, {}
    # A true document-isolated natural-memory slice: selected Hotpot contexts
    # cannot share article titles across training, validation and test.
    previous_titles = set()
    for split in SPLITS:
        names, names_identity[split] = load_names(args.name_pool, args.source_manifest, split=split)
        if locked is not None and names_identity[split] != locked["receipt"]["name_identities"][split]:
            raise ValueError("locked expansion name identities differ")
        count = getattr(args, "controlled_" + split)
        for difficulty in range(5):
            all_worlds += controlled_worlds(names, donors, split=split, difficulty=difficulty, count=count)
            print(json.dumps({"event": "controlled_bases", "split": split, "difficulty": difficulty,
                "sources": count, "total_worlds_so_far": len(all_worlds)}), flush=True)
        path = Path(args.source_manifest).parent / (split + ".jsonl")
        official, reports[split] = choose_official(path, source_manifest["files"][path.name], split=split,
            babi_limit=getattr(args, "babi_" + split), hotpot_limit=getattr(args, "hotpot_" + split),
            excluded_titles=previous_titles | (locked["heldout_hotpot_titles"] if locked is not None and split == "train" else set()),
            excluded_groups=excluded_groups,
            locked_hotpot_ids=None if locked is None or split == "train" else locked["heldout_hotpot_ids"][split])
        split_titles = set()
        for index, world in enumerate(official):
            if world["family"] == "hotpotqa":
                all_worlds.append(hotpot_world(world))
                split_titles.update(_titles(world))
            else:
                all_worlds += babi_worlds(world, names, donors, index)
        previous_titles.update(split_titles)
        reports[split]["selected_hotpot_unique_titles"] = len(split_titles)
        print(json.dumps({"event": "official_bases", "split": split,
            "selected": reports[split], "total_worlds_so_far": len(all_worlds)}), flush=True)
    used_groups = {group for world in all_worlds for group in
        (world["group_id"], *world["metadata"]["dependency_group_ids"])}
    if used_groups & excluded_groups:
        raise AssertionError("historical drift mother entered the new formal data")
    expansion = None if locked is None else verify_locked_expansion(all_worlds, locked)
    out.mkdir(parents=True)
    _write_rows(out / "base_worlds.jsonl", all_worlds)
    receipt = {"schema": BASE_SCHEMA, "status": "complete", "seed": SEED,
        "source_namespace": SOURCE_NAMESPACE, "data_revision": DATA_REVISION,
        "generator_source_sha256": file_sha(__file__),
        "locked_parent_expansion": expansion,
        "diagnostic_world_files_read": [],
        "worlds": len(all_worlds), "by_split_family": dict(Counter(w["split"] + "/" + w["family"] for w in all_worlds)),
        "by_batch": dict(Counter(w["split"] + "/" + w["metadata"]["batch_type"] for w in all_worlds)),
        "source_manifest_sha256": file_sha(args.source_manifest), "name_identities": names_identity,
        "train_retention": train_receipt, "heldout_retention_sha256": file_sha(Path(args.heldout_retention) / "receipt.json"),
        "heldout_retention_counts": heldout_receipt["counts_by_split"], "official_sources": reports,
        "historical_drift_exclusion": historical_receipt,
        "requested_mother_counts": {family: {split: getattr(args, family + "_" + split) for split in SPLITS}
            for family in ("controlled", "babi", "hotpot")},
        "place_inventory": place_contract(), "ready_for_training": False,
        "files": {"base_worlds.jsonl": file_sha(out / "base_worlds.jsonl")}}
    dump(out / "manifest.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "data/v5_rerun_20261102/manifest.json")
    parser.add_argument("--name-pool", type=Path, default=ROOT / "results/backattn_zero_check_20261029/dataset.json")
    parser.add_argument("--train-retention", type=Path, default=ROOT / "results/v7_retention_20261106/completed/intersection")
    parser.add_argument("--heldout-retention", type=Path, required=True)
    parser.add_argument("--heldout-candidates", type=Path, default=ROOT / "data/v7_retention_20261106/heldout_candidates_v1")
    parser.add_argument("--historical-drift-plan", type=Path,
        default=ROOT / "results/v6_20261103/preregistration_20261103/v6_natural_drift_plan.json")
    parser.add_argument("--locked-base", type=Path,
        help="Byte-frozen parent base directory/file whose bAbI and heldout worlds must remain identical")
    for family, defaults in (("controlled", (3000, 50, 25)), ("babi", (None, 80, 40)), ("hotpot", (8000, 100, 100))):
        for split, default in zip(SPLITS, defaults):
            parser.add_argument("--" + family + "-" + split, type=int, default=default)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = prepare_bases(args)
    print(json.dumps({key: result[key] for key in ("status", "worlds", "by_split_family", "by_batch")}))


if __name__ == "__main__":
    main()

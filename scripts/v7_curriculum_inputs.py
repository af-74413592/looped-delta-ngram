"""Verify the separately generated, byte-frozen formal V7 training inputs.

This module never generates worlds, samples questions or loads a model. The
manifest is supplied with an external SHA256; a design sample cannot satisfy
the formal world schema and role, even if repeated into a full-length schedule.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

from train_v5_curriculum import canonical, file_sha, read_jsonl, normalize_curriculum as normalize_v5
from v7_answer_contract import canonical_numeric_answer
from v7_question_contract import (TRAIN_TEMPLATES, TEST_TEMPLATES, validate_controlled_surface,
                                  render_babi_question)
from v7_text_contract import target_text

DATA_REVISION = "v7_independent_facts_v2"
MANIFEST_SCHEMA = "v7_frozen_curriculum_inputs_v2"
WORLD_SCHEMA = "v7_curriculum_world_v1"
CURRICULUM_SCHEMA = "v7_curriculum_schedule_v2"
VALIDATION_SCHEMA = "v7_fixed_validation_plan_v2"
# Historical baseline allocation; explicit memory additions may increase it.
STAGE_UPDATES = (769, 5022, 4028, 4051, 4201, 7650, 7533, 4000, 13983)
QUESTIONS_PER_UPDATE = 4
PROTOCOL_SEED = 17
INPUT_NAMES = ("dataset", "curriculum", "schedule", "validation_plan")
KIND_WEIGHTS = {"memory": .6, "common": .2, "absent": .2}
HOTPOT_STAGE = 7
HOTPOT_UPDATES = 3000
HOTPOT_KIND_WEIGHTS = {"memory": .9, "common": .05, "absent": .05}
CONTINUOUS_MODE = "continuous_mix"
CONTINUOUS_SCHEMA = "v7_continuous_mix_v1"
CONTINUOUS_STAGE = "continuous_full_difficulty"


def continuous_stratum(pairs):
    """The mix balances whole four-question updates, never source chronology."""
    families = {world["family"] for world, _ in pairs}
    levels = {world["difficulty"] for world, _ in pairs}
    lengths = {"long" if world.get("metadata", {}).get("memory_length_class") == "long" else "short"
               for world, _ in pairs}
    kinds = Counter(question["kind"] for _, question in pairs)
    if len(families) != 1 or len(levels) != 1 or len(lengths) != 1:
        raise ValueError("continuous mix requires one family/difficulty/length per complete update")
    batch = "memory4" if kinds == {"memory": 4} else "mixed" if kinds == {"memory": 2, "common": 1, "absent": 1} else None
    if batch is None:
        raise ValueError("continuous mix requires memory4 or 2M1C1A batches")
    return "/".join((next(iter(families)), str(next(iter(levels))), next(iter(lengths)), batch))


def continuous_entry_identity(entry):
    if "origin_step" in entry:
        return "origin:" + str(entry["origin_step"])
    if "long_addition_ordinal" in entry:
        return "long:" + str(entry["long_addition_ordinal"])
    raise ValueError("continuous entry requires its immutable origin identity")


def continuous_mix_order(entries, *, seed=PROTOCOL_SEED, window_updates=128):
    """Allocate cumulative stratum deficits, then shuffle within small windows."""
    if seed != PROTOCOL_SEED or type(window_updates) is not int or not 32 <= window_updates <= 512:
        raise ValueError("continuous mix requires seed17 and a window in 32..512")
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["mix_stratum"]].append(entry)
    counts = {key: len(values) for key, values in groups.items()}
    total, used = sum(counts.values()), Counter()
    ties = {key: canonical([seed, "continuous-stratum-tie", key]) for key in groups}
    pending = {key: deque(sorted(values, key=lambda entry: (
        canonical([seed, "continuous-stratum-source", key, continuous_entry_identity(entry)]),
        continuous_entry_identity(entry)))) for key, values in groups.items()}
    output = []
    for start in range(0, total, window_updates):
        window = []
        for position in range(start, min(start + window_updates, total)):
            key = min((key for key in pending if pending[key]), key=lambda key: (
                -((position + 1) * counts[key] - used[key] * total), ties[key], key))
            window.append(pending[key].popleft())
            used[key] += 1
        window.sort(key=lambda entry: (canonical([seed, "continuous-window-order",
            start // window_updates, continuous_entry_identity(entry)]), continuous_entry_identity(entry)))
        output.extend(window)
    return output


def stage_kind_counts(updates, *, stage_index=None):
    """Exact counts; stage7 adds 3000 Hotpot updates to 1000 mixed replay."""
    if stage_index == HOTPOT_STAGE or (stage_index is None and updates == STAGE_UPDATES[HOTPOT_STAGE]):
        replay = updates - HOTPOT_UPDATES
        other = (4 * replay + 2) // 5
        return {"memory": 4 * updates - 2 * other, "common": other, "absent": other}
    other = (4 * updates + 2) // 5
    return {"memory": 4 * updates - 2 * other, "common": other, "absent": other}


def fact_identity(question):
    identity = question.get("fact_identity")
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("every question requires a nonempty independent fact_identity")
    return identity


def source_memory_id(world):
    identity = world.get("metadata", {}).get("source_memory_id")
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("every world requires a nonempty source_memory_id")
    return identity


def babi_pair_metadata(world):
    """Validate local pair fields without requiring the partner component."""
    metadata = world.get("metadata", {})
    fields = ("babi_pair_id", "babi_pair_role", "paired_source_memory_id")
    if not any(field in metadata for field in fields):
        return None
    if (world.get("split") != "train" or world.get("family") not in ("babi_qa1", "babi_qa2")
            or any(not isinstance(metadata.get(field), str) or not metadata[field].strip() for field in fields)
            or metadata["babi_pair_role"] not in ("original", "counterfactual")
            or metadata["paired_source_memory_id"] == source_memory_id(world)):
        raise ValueError("bAbI pair metadata requires TRAIN original/counterfactual and a distinct partner source")
    return {field: metadata[field] for field in fields}


def babi_pair_registry(worlds):
    """Final gate: each paired TRAIN family has reciprocal independent facts."""
    registry, sources, facts, unpaired_families, paired_families = {}, {}, {}, set(), set()
    for world in worlds:
        pair = babi_pair_metadata(world)
        if pair is None:
            if world["split"] == "train" and world["family"] in ("babi_qa1", "babi_qa2"):
                unpaired_families.add(world["family"])
            continue
        paired_families.add(world["family"])
        identifier, role = pair["babi_pair_id"], pair["babi_pair_role"]
        memory = {fact_identity(q) for q in world["questions"] if q["kind"] == "memory"}
        if len(memory) != 1:
            raise ValueError("bAbI paired source requires one independent memory fact")
        fact, source = next(iter(memory)), source_memory_id(world)
        scope = {key: world[key] for key in ("family", "difficulty", "group_id", "split")}
        record = registry.setdefault(identifier, {**scope, "roles": {}})
        if any(record[key] != value for key, value in scope.items()):
            raise ValueError("bAbI pair crosses story, split, family or difficulty")
        value = {"source_memory_id": source, "paired_source_memory_id": pair["paired_source_memory_id"],
                 "fact_identity": fact}
        if role in record["roles"] and record["roles"][role] != value:
            raise ValueError("bAbI pair role has conflicting source or fact across F variants")
        record["roles"][role] = value
        for key, owners in ((source, sources), (fact, facts)):
            if key in owners and owners[key] != (identifier, role):
                raise ValueError("bAbI pair roles must have distinct source and independent fact identities")
            owners[key] = (identifier, role)
    if unpaired_families & paired_families:
        raise ValueError("paired TRAIN bAbI family contains unpaired source metadata")
    for record in registry.values():
        roles = record["roles"]
        if set(roles) != {"original", "counterfactual"}:
            raise ValueError("bAbI pair registry requires both original and counterfactual")
        original, counterfactual = roles["original"], roles["counterfactual"]
        if (original["paired_source_memory_id"] != counterfactual["source_memory_id"]
                or counterfactual["paired_source_memory_id"] != original["source_memory_id"]):
            raise ValueError("bAbI pair source references are not reciprocal")
    return registry


def batch_pairing_counts(pairs, registry, *, require_full=False):
    memories = [(w, q) for w, q in pairs if q["kind"] == "memory"]
    if not any(w["family"] in ("babi_qa1", "babi_qa2") for w, _ in memories):
        return Counter()
    selected, pairable = {}, True
    for world, question in memories:
        metadata = world.get("metadata", {})
        identifier, role = metadata.get("babi_pair_id"), metadata.get("babi_pair_role")
        record = registry.get(identifier, {}).get("roles", {}).get(role)
        if record is None or record["fact_identity"] != fact_identity(question):
            pairable = False
        else:
            selected.setdefault(identifier, set()).add(role)
    complete = sum(roles == {"original", "counterfactual"} for roles in selected.values())
    full = pairable and complete * 2 == len(memories)
    if require_full and any(w.get("metadata", {}).get("babi_pair_id") for w, _ in memories):
        if not full:
            raise ValueError("paired bAbI baseline must contain one complete pair in mixed or two in memory4")
        anchor_ids = {w["id"] for w, q in pairs if q["kind"] in ("common", "absent")}
        if len(anchor_ids) > 1:
            raise ValueError("paired bAbI baseline common and absent must use the same anchor world/F")
    return Counter(babi_batches=1, pairable_batches=int(pairable), fully_paired_batches=int(full),
                   complete_pairs=complete, memory_fact_exposures=len(memories), paired_fact_exposures=complete * 2)


def babi_pairing_receipt(registry, stage_counts):
    def summary(counts):
        names = ("babi_batches", "pairable_batches", "fully_paired_batches", "complete_pairs",
                 "memory_fact_exposures", "paired_fact_exposures")
        result = {key: counts.get(key, 0) for key in names}
        result["fully_paired_batch_fraction"] = (result["fully_paired_batches"] / result["pairable_batches"]
                                                   if result["pairable_batches"] else None)
        return result
    totals = {component: Counter() for component in ("baseline", "memory_additions")}
    stages = []
    for index, components in enumerate(stage_counts):
        stages.append({"stage_index": index, **{name: summary(components.get(name, {})) for name in totals}})
        for name in totals:
            totals[name].update(components.get(name, {}))
    return {"schema": "v7_babi_pair_sampling_v1", "pair_registry_sha256": canonical(registry),
        "pairs": len(registry), "pairs_by_family": dict(Counter(r["family"] for r in registry.values())),
        "baseline_rule": "cycle pair IDs uniformly; mixed uses one complete pair with C/A on one eligible anchor world/F; memory4 uses two distinct complete pairs; cycle F variants per source",
        "addition_rule": "retain exactly the four lowest exposure counts; prefer partners only among facts tied at the fourth-count boundary",
        "pairable_definition": "all selected bAbI memory facts have complete counterpart metadata in the eligible TRAIN pool; exposure priority can prevent an addition from being fully paired",
        "stages": stages, **{name: summary(counts) for name, counts in totals.items()}}


def baseline_entry_bytes(entry, baseline_step):
    """Canonical JSONL entry after removing addition-induced step offsets."""
    value = {**entry, "step": baseline_step}
    value.setdefault("budget_component", "baseline")
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def memory_addition_sampling_receipt(baseline_sha256, initial_counts, pair_registry=None):
    return {"schema": "v7_minimum_exposure_memory_additions_v1", "seed": PROTOCOL_SEED,
        "baseline_content_sha256": baseline_sha256,
        "baseline_content_hash_format": "SHA256 of canonical UTF-8 JSONL baseline entries in baseline order, with steps renumbered from 1; excludes additions",
        "baseline_updates": sum(STAGE_UPDATES),
        "initial_memory_fact_counts_sha256": canonical(dict(initial_counts)),
        "initial_memory_facts": len(initial_counts), "initial_memory_exposures": sum(initial_counts.values()),
        "counts_scope": "all TRAIN memory fact identities including zero counts; complete baseline plus all previously selected additions",
        "sampling_rule": "within the declared family/difficulty, retain the four lowest cumulative memory exposure counts; bAbI partner preference applies only within the boundary tie, otherwise fixed seed SHA256 tie; Hotpot also requires four distinct sources; update counts after all four selections",
        "tie_namespace": "addition-lowest-exposure-tie; seed, family, difficulty, fact_identity",
        "pair_tie_namespace": "addition-lowest-exposure-pair-tie; seed, family, difficulty, babi_pair_id",
        "pair_tie_rule": "select all facts below fourth-count cutoff; boundary mates of mandatory facts first, then complete boundary pairs, then fixed fact ties",
        "pair_registry_sha256": canonical(pair_registry or {}),
        "addition_selection_order": "ascending stage; configuration order within stage; selection_ordinal before deterministic interleaving",
        "variant_and_wording_rule": "cycle F variants by per-fact addition visit and wordings by per-fact/per-variant addition visit; counters shared across all additions",
        "baseline_counts_complete_before_any_addition": True,
        "reads_gold_targets_or_model_results": False}


def verify_batch(pairs):
    """Validate facts and exact memory-table pairing, independent of labels."""
    if len(pairs) != 4 or len({fact_identity(q) for _, q in pairs}) != 4:
        raise ValueError("V7 update requires four distinct independent facts")
    kinds = Counter(q["kind"] for _, q in pairs)
    if kinds == {"memory": 2, "common": 1, "absent": 1}:
        memories = {w["id"] for w, q in pairs if q["kind"] == "memory"}
        absent = next(w for w, q in pairs if q["kind"] == "absent")
        if absent["id"] not in memories:
            raise ValueError("absent must share the exact memory world and F variant with a memory question")
        batch = "mixed"
    elif kinds == {"memory": 4}:
        batch = "memory4"
    else:
        raise ValueError("V7 update must be mixed 2M1C1A or four memory facts")
    hotpot = [(w, q) for w, q in pairs if w["family"] == "hotpotqa"]
    if hotpot and (len(hotpot) != 4 or batch != "memory4"
                   or len({source_memory_id(w) for w, _ in hotpot}) != 4):
        raise ValueError("Hotpot update requires four distinct source worlds, one official fact each")
    return batch


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _formal(value, label):
    if (not isinstance(value, dict) or value.get("data_role") != "formal_training"
            or value.get("generation_complete") is not True):
        raise ValueError(label + " must declare formal_training and generation_complete")
    # Preserve evidence of a diagnostic origin; simply adding a formal flag is
    # not sufficient to promote the 400-world design set into training data.
    if any(key in value for key in ("sample_role", "designsample_role", "design_sample_role")):
        raise ValueError(label + " contains a design sample role")
    if value.get("data_revision") != DATA_REVISION:
        raise ValueError(label + " must declare the independent-facts data_revision")


def normalize_memory_additions(values=None):
    if values is None:
        values = []
    if not isinstance(values, list):
        raise ValueError("memory_only_additions must be an explicit list")
    result, seen = [], set()
    family_levels = {"controlled_relation_time": set(range(5)), "babi_qa1": {5},
                     "babi_qa2": {6}, "hotpotqa": {7}}
    for value in values:
        if not isinstance(value, dict) or set(value) != {"stage_index", "family", "difficulty", "updates"}:
            raise ValueError("memory addition requires exactly stage_index, family, difficulty and updates")
        stage, family, level, updates = (value[key] for key in ("stage_index", "family", "difficulty", "updates"))
        if (type(stage) is not int or not 0 <= stage < len(STAGE_UPDATES)
                or not isinstance(family, str) or family not in family_levels
                or type(level) is not int or level not in family_levels[family]
                or level > min(stage, 7) or type(updates) is not int or updates <= 0):
            raise ValueError("memory addition family, curriculum eligibility or positive update count differs")
        identity = (stage, family, level)
        if identity in seen:
            raise ValueError("duplicate memory addition stage/family/difficulty")
        seen.add(identity)
        result.append(dict(value))
    return result


def continuous_curriculum(info, memory_only_additions):
    """An explicit single full-domain stage; legacy stages are provenance only."""
    additions = normalize_memory_additions(memory_only_additions)
    if (not isinstance(info, dict) or info.get("schema") != CONTINUOUS_SCHEMA
            or type(info.get("window_updates")) is not int or not 32 <= info["window_updates"] <= 512
            or info.get("origin_updates") != sum(STAGE_UPDATES) + sum(item["updates"] for item in additions)
            or type(info.get("added_long_updates")) is not int or info["added_long_updates"] < 0
            or info.get("updates") != info["origin_updates"] + info["added_long_updates"]
            or info.get("question_exposures") != info["updates"] * 4
            or info.get("long_target_fraction") != .08
            or info.get("full_difficulty_from_first_step") != 7
            or info.get("validation_scope") != "all_checkpoint_selection_difficulties_from_first_step"
            or info.get("validation_intervals") != "global_QA_cursor_every_1024_and_final"
            or info.get("world_internal_order") != "unchanged"):
        raise ValueError("continuous mix budget or full-domain contract differs")
    counts = info.get("question_counts", {})
    if (set(counts) != set(KIND_WEIGHTS) or any(type(value) is not int or value < 0 for value in counts.values())
            or sum(counts.values()) != info["question_exposures"]):
        raise ValueError("continuous mix question budget differs")
    fractions = {kind: counts[kind] / info["question_exposures"] for kind in KIND_WEIGHTS}
    stage = {"name": CONTINUOUS_STAGE, "max_difficulty": 7, "updates": info["updates"],
        "warmup": False, "questions_per_update": 4, "replay_fraction": 1.,
        "kind_weights": fractions, "question_counts": dict(counts), "actual_kind_fractions": fractions}
    return {"schema": CURRICULUM_SCHEMA, "data_revision": DATA_REVISION,
        "schedule_mode": CONTINUOUS_MODE, "base_stage_updates": list(STAGE_UPDATES),
        "memory_only_additions": additions, "continuous_mix": info, "stages": [stage]}


def normalize_curriculum(config):
    if config.get("schema") != CURRICULUM_SCHEMA or config.get("data_revision") != DATA_REVISION:
        raise ValueError("formal V7 curriculum schema required")
    mode = config.get("schedule_mode", "staged")
    if mode == CONTINUOUS_MODE:
        expected = continuous_curriculum(config.get("continuous_mix"), config.get("memory_only_additions"))
        if config != expected:
            raise ValueError("continuous mix requires a single full-difficulty non-warmup stage")
        return expected
    if mode != "staged":
        raise ValueError("unknown V7 schedule mode")
    if config.get("base_stage_updates", list(STAGE_UPDATES)) != list(STAGE_UPDATES):
        raise ValueError("formal V7 baseline stage allocation differs")
    normalized = normalize_v5({**config, "schema": "v5_curriculum_schedule_v1"})
    normalized["schema"] = CURRICULUM_SCHEMA
    normalized["data_revision"] = DATA_REVISION
    additions = normalize_memory_additions(config.get("memory_only_additions"))
    normalized["memory_only_additions"] = additions
    normalized["base_stage_updates"] = list(STAGE_UPDATES)
    stages = normalized["stages"]
    if len(stages) != len(STAGE_UPDATES) or len({s["name"] for s in stages}) != len(stages):
        raise ValueError("formal V7 stage budgets or declared question counts differ")
    for index, (stage, baseline_updates) in enumerate(zip(stages, STAGE_UPDATES)):
        extra = sum(item["updates"] for item in additions if item["stage_index"] == index)
        baseline_counts = stage_kind_counts(baseline_updates, stage_index=index)
        counts = {**baseline_counts, "memory": baseline_counts["memory"] + extra * 4}
        baseline_weights = HOTPOT_KIND_WEIGHTS if index == HOTPOT_STAGE else KIND_WEIGHTS
        fractions = {kind: count / ((baseline_updates + extra) * 4) for kind, count in counts.items()}
        expected_weights = fractions if extra else baseline_weights
        if (stage["updates"] != baseline_updates + extra or stage["questions_per_update"] != 4
                or stage["kind_weights"] != expected_weights or stage.get("question_counts") != counts
                or stage.get("base_updates", baseline_updates) != baseline_updates
                or stage.get("baseline_kind_weights", baseline_weights) != baseline_weights
                or stage.get("baseline_question_counts", baseline_counts) != baseline_counts
                or stage.get("memory_only_added_updates", extra) != extra
                or stage.get("actual_kind_fractions", fractions) != fractions):
            raise ValueError("formal V7 baseline plus memory-only addition budget differs")
        stage.update(base_updates=baseline_updates, baseline_kind_weights=dict(baseline_weights),
                     baseline_question_counts=baseline_counts, memory_only_added_updates=extra,
                     actual_kind_fractions=fractions)
    return normalized


def _bind_split(owners, key, split, label):
    if not isinstance(key, str) or not key.strip():
        raise ValueError(label + " requires a nonempty group ID")
    if key in owners and owners[key] != split:
        raise ValueError(label + " crosses dataset splits")
    owners[key] = split


def load_worlds(path, *, require_train_and_val=True):
    worlds = list(read_jsonl(path))
    ids, groups, semantic_groups, fact_groups = set(), {}, {}, {}
    for world in worlds:
        if world.get("schema") != WORLD_SCHEMA:
            raise ValueError("formal V7 world schema required; design samples are not training inputs")
        for field in ("id", "group_id", "family", "variant"):
            if not isinstance(world.get(field), str) or not world[field].strip():
                raise ValueError("world requires nonempty " + field)
        if world["id"] in ids:
            raise ValueError("duplicate world ID")
        ids.add(world["id"])
        split = world.get("split")
        if split not in ("train", "val", "test"):
            raise ValueError("invalid world split")
        metadata = world.get("metadata", {})
        _formal(metadata, "world")
        babi_pair_metadata(world)
        _bind_split(groups, source_memory_id(world), split, "source memory world")
        _bind_split(groups, world["group_id"], split, "source group")
        dependencies = metadata.get("dependency_group_ids", [])
        if not isinstance(dependencies, list):
            raise ValueError("dependency group IDs must be a list")
        for group in dependencies:
            _bind_split(groups, group, split, "source/dependency group")
        if type(world.get("difficulty")) is not int or not 0 <= world["difficulty"] <= 7:
            raise ValueError("world difficulty must be an integer in 0..7")
        if not isinstance(world.get("blocks"), list) or any(not isinstance(b, str) for b in world["blocks"]):
            raise ValueError("blocks must be public source strings")
        questions = world.get("questions")
        if not isinstance(questions, list) or not questions:
            raise ValueError("world requires questions")
        if metadata.get("controlled_task_revision") is not None:
            from v7_slot_retention_data import validate_world
            validate_world(world)
            admission = metadata.get("slot_retention_structural_admission", {})
            if (admission.get("all_roles_match") is not True or admission.get("source_only") is not True
                    or admission.get("budget_observed") is not False
                    or admission.get("questions_sha256") != canonical(world["questions"])
                    or admission.get("trace", {}).get("source_sha256") != canonical(world["blocks"])):
                raise ValueError("formal slot-retention worlds require a matching source-only structural admission")
        qids = set()
        for question in questions:
            for field in ("id", "question", "answer", "original_gold", "semantic_group_id"):
                if not isinstance(question.get(field), str) or not question[field].strip():
                    raise ValueError("question requires nonempty " + field)
            if question["id"] in qids:
                raise ValueError("duplicate question ID within world")
            qids.add(question["id"])
            _bind_split(semantic_groups, question["semantic_group_id"], split, "semantic question group")
            _bind_split(fact_groups, fact_identity(question), split, "independent fact group")
            if question.get("kind") not in KIND_WEIGHTS:
                raise ValueError("invalid question kind")
            if (not isinstance(question.get("recall"), list)
                    or any(not isinstance(text, str) or not text.strip() for text in question["recall"])):
                raise ValueError("recall must be a list of nonempty support strings")
            if canonical_numeric_answer(question["original_gold"]) != canonical_numeric_answer(question["answer"]):
                raise ValueError("answer differs from the preserved independent gold")
            source_group = question.get("source_group_id")
            if source_group is not None:
                _bind_split(groups, source_group, split, "question source group")
            for arm in ("R", "X"):
                target_text(question, arm=arm)
            surface = question.get("question_surface")
            family = world["family"]
            if question["kind"] != "common" and family in ("controlled_relation_time", "babi_qa1", "babi_qa2"):
                if not isinstance(surface, dict):
                    raise ValueError("controlled/bAbI question requires split-bound surface metadata")
            if surface is not None:
                template = surface.get("template_id")
                training_lexicon = "babi_unchanged" if family in ("babi_qa1", "babi_qa2") else "train"
                if (surface.get("split") != split or template not in TRAIN_TEMPLATES + TEST_TEMPLATES + ("B0",)
                        or (split != "test" and (template not in TRAIN_TEMPLATES or surface.get("lexicon") != training_lexicon))):
                    raise ValueError("question surface violates train/val T and test-only H isolation")
                if family == "controlled_relation_time":
                    validate_controlled_surface(question, split=split)
                elif family in ("babi_qa1", "babi_qa2"):
                    text, expected = render_babi_question(question["query"], task=family, split=split,
                        template_id=template, scoped=surface["scoped"], synonym_index=surface["synonym_index"])
                    if text != question["question"] or expected != surface:
                        raise ValueError("bAbI question differs from the split-bound surface")
    if not worlds or (require_train_and_val and not {"train", "val"}.issubset({w["split"] for w in worlds})):
        raise ValueError("formal inputs require train and validation worlds")
    return worlds, {"schema": WORLD_SCHEMA, "data_revision": DATA_REVISION,
        "dataset_sha256": file_sha(path), "worlds": len(worlds), "independent_facts": len(fact_groups),
        "groups": len(groups), "semantic_groups": len(semantic_groups),
        "worlds_by_split": dict(Counter(w["split"] for w in worlds)),
        "questions_by_kind": dict(Counter(q["kind"] for w in worlds for q in w["questions"])),
        "data_role": "formal_training", "generation_complete": True,
        "group_split_isolation": True, "semantic_group_split_isolation": True,
        "heldout_surface_isolation": True}


def verify_validation_plan(plan, worlds, *, dataset_sha256, split="val"):
    if (split != "val" or plan.get("schema") != VALIDATION_SCHEMA or plan.get("split") != split
            or plan.get("data_revision") != DATA_REVISION
            or plan.get("seed") != PROTOCOL_SEED or plan.get("dataset_sha256") != dataset_sha256
            or plan.get("selection_uses_model_outputs") is not False
            or plan.get("plan_sha256") != canonical({k: v for k, v in plan.items() if k != "plan_sha256"})):
        raise ValueError("V7 validation schema, split, seed, data identity or digest differs")
    indexed = {w["id"]: w for w in worlds}
    occurrence_ids, facts = set(), {}
    items = plan.get("items", [])
    counts = Counter()
    if not isinstance(items, list) or not items:
        raise ValueError("V7 validation requires frozen occurrences")
    strata = plan.get("strata")
    if (not isinstance(strata, list) or not strata
            or any(not isinstance(name, str) or not name.strip() for name in strata)
            or len(set(strata)) != len(strata)):
        raise ValueError("V7 validation strata must be a nonempty list of unique nonblank strings")
    for item in items:
        world = indexed.get(item.get("world_id"))
        if (world is None or world["split"] != split
                or world.get("metadata", {}).get("evaluation_role") != "checkpoint_selection"
                or canonical(world) != item.get("world_sha256")):
            raise ValueError("validation world differs from the locked split")
        questions = [q for q in world["questions"] if q["id"] == item.get("question_id")]
        if len(questions) != 1 or canonical(questions[0]) != item.get("question_sha256"):
            raise ValueError("validation question differs")
        fact = fact_identity(questions[0])
        kind = questions[0]["kind"]
        if fact in facts and not (kind == facts[fact] == "common"):
            raise ValueError("validation repeats an independent fact through another world, variant or wording")
        facts[fact] = kind
        counts[kind] += 1
        if not item.get("id") or item["id"] in occurrence_ids:
            raise ValueError("duplicate or missing validation occurrence ID")
        occurrence_ids.add(item["id"])
        if any(item.get(key) != world[key] for key in ("group_id", "family", "difficulty", "variant")):
            raise ValueError("validation occurrence metadata differs from the world")
        if not isinstance(item.get("stratum"), str) or not item["stratum"]:
            raise ValueError("validation occurrence requires a stratum")
    if set(strata) != {item["stratum"] for item in items}:
        raise ValueError("V7 validation strata differ from its frozen occurrences")
    if plan.get("counts") != {"occurrences": len(items), "by_kind": dict(counts)}:
        raise ValueError("V7 validation counts differ from its frozen occurrences")
    return indexed


def load_frozen_inputs(dataset, curriculum, schedule, validation_plan, *,
                       inputs_manifest, inputs_manifest_sha256, seed=PROTOCOL_SEED):
    if seed != PROTOCOL_SEED:
        raise ValueError("formal V7 inputs require seed 17")
    manifest_path = Path(inputs_manifest)
    if not _sha(inputs_manifest_sha256) or file_sha(manifest_path) != inputs_manifest_sha256:
        raise ValueError("V7 inputs manifest SHA256 differs")
    binding = _read(manifest_path)
    if binding.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("formal V7 inputs manifest schema required")
    _formal(binding, "inputs manifest")
    paths = {"dataset": Path(dataset), "curriculum": Path(curriculum),
             "schedule": Path(schedule), "validation_plan": Path(validation_plan)}
    source_files = binding.get("source_files", {})
    if set(source_files) != set(INPUT_NAMES):
        raise ValueError("V7 inputs manifest must bind all four input files")
    for name, path in paths.items():
        if not _sha(source_files[name].get("sha256")) or file_sha(path) != source_files[name]["sha256"]:
            raise ValueError("frozen V7 " + name + " bytes differ")
    if binding.get("schedule_mode") == CONTINUOUS_MODE:
        return _load_continuous_inputs(paths, manifest_path, inputs_manifest_sha256, binding, seed)
    if binding.get("schedule_mode", "staged") != "staged":
        raise ValueError("unknown frozen V7 schedule mode")
    normalized = normalize_curriculum(_read(paths["curriculum"]))
    expected_counts = [stage["question_counts"] for stage in normalized["stages"]]
    stage_updates = [stage["updates"] for stage in normalized["stages"]]
    total_updates = sum(stage_updates)
    total_counts = {kind: sum(counts[kind] for counts in expected_counts) for kind in KIND_WEIGHTS}
    total_fractions = {kind: count / (total_updates * 4) for kind, count in total_counts.items()}
    additions = normalized["memory_only_additions"]
    components = {"memory_addition:" + str(i): value for i, value in enumerate(additions)}
    if (binding.get("seed") != seed or binding.get("stage_updates") != stage_updates
            or binding.get("questions_per_update") != QUESTIONS_PER_UPDATE
            or binding.get("updates") != total_updates
            or binding.get("question_exposures") != total_updates * QUESTIONS_PER_UPDATE
            or binding.get("base_stage_updates") != list(STAGE_UPDATES)
            or binding.get("memory_only_additions") != additions
            or binding.get("question_counts") != total_counts
            or binding.get("actual_kind_fractions") != total_fractions
            or binding.get("stage_actual_kind_fractions") != [stage["actual_kind_fractions"] for stage in normalized["stages"]]
            or binding.get("stage_question_counts") != expected_counts):
        raise ValueError("V7 inputs manifest budget or stage question mix differs")
    worlds, data_manifest = load_worlds(paths["dataset"])
    pair_registry = babi_pair_registry(worlds)
    stream, plan = _read(paths["schedule"]), _read(paths["validation_plan"])
    entries = stream.get("entries", [])
    if (stream.get("schema") != CURRICULUM_SCHEMA or stream.get("data_revision") != DATA_REVISION
            or stream.get("seed") != seed
            or stream.get("dataset_sha256") != data_manifest["dataset_sha256"]
            or stream.get("curriculum") != normalized or stream.get("updates") != total_updates
            or stream.get("memory_only_additions") != additions
            or stream.get("base_stage_updates") != list(STAGE_UPDATES)
            or stream.get("question_counts") != total_counts or stream.get("actual_kind_fractions") != total_fractions
            or len(entries) != total_updates or stream.get("question_exposures") != total_updates * 4):
        raise ValueError("V7 schedule identity or update/exposure budget differs")
    lookup = {(w["id"], q["id"]): (w, q) for w in worlds for q in w["questions"]}
    addition_sampling = stream.get("memory_only_addition_sampling")
    if (binding.get("memory_only_addition_sampling") != addition_sampling
            or (additions and not isinstance(addition_sampling, dict))):
        raise ValueError("memory-only addition sampling metadata is missing or differs")
    baseline_hash, baseline_step = hashlib.sha256(), 0
    initial_memory_counts = Counter({fact_identity(q): 0 for w in worlds if w["split"] == "train"
                                    for q in w["questions"] if q["kind"] == "memory"})
    addition_ordinals = {name: set() for name in components}
    pairing_stages = []
    cursor = 0
    for index, stage in enumerate(normalized["stages"]):
        counts, baseline_counts, component_counts = Counter(), Counter(), Counter()
        pairing = {name: Counter() for name in ("baseline", "memory_additions")}
        hotpot_updates, replay_updates = 0, 0
        for entry in entries[cursor:cursor + stage["updates"]]:
            cursor += 1
            questions = entry.get("questions", [])
            if (entry.get("step") != cursor or entry.get("stage_index") != index
                    or entry.get("stage") != stage["name"] or entry.get("warmup") != stage["warmup"]
                    or len(questions) != QUESTIONS_PER_UPDATE
                    or len({(q.get("world_id"), q.get("question_id")) for q in questions}) != QUESTIONS_PER_UPDATE):
                raise ValueError("V7 schedule requires ordered stages and four distinct question references")
            pairs = []
            for selected in questions:
                pair = selected.get("world_id"), selected.get("question_id")
                if pair not in lookup:
                    raise ValueError("V7 schedule references an unknown question")
                world, question = lookup[pair]
                if world["split"] != "train" or world["difficulty"] > stage["max_difficulty"]:
                    raise ValueError("V7 schedule includes an ineligible question")
                counts[question["kind"]] += 1
                pairs.append((world, question))
            verify_batch(pairs)
            if len({w["difficulty"] for w, _ in pairs}) != 1:
                raise ValueError("V7 update must belong to one curriculum difficulty")
            component = entry.get("budget_component", "baseline")
            component_counts[component] += 1
            pairing["baseline" if component == "baseline" else "memory_additions"].update(
                batch_pairing_counts(pairs, pair_registry, require_full=component == "baseline"))
            if component == "baseline":
                baseline_counts.update(q["kind"] for _, q in pairs)
                if addition_sampling is not None:
                    baseline_step += 1
                    baseline_hash.update(baseline_entry_bytes(entry, baseline_step))
                    initial_memory_counts.update(fact_identity(q) for _, q in pairs if q["kind"] == "memory")
            else:
                addition = components.get(component)
                if (addition is None or addition["stage_index"] != index
                        or any(q["kind"] != "memory" or w["family"] != addition["family"]
                               or w["difficulty"] != addition["difficulty"] for w, q in pairs)):
                    raise ValueError("memory-only addition component differs from its frozen family/difficulty")
                ordinal = entry.get("selection_ordinal")
                if (type(ordinal) is not int or not 0 <= ordinal < addition["updates"]
                        or ordinal in addition_ordinals[component]):
                    raise ValueError("memory-only addition requires unique frozen selection ordinals")
                addition_ordinals[component].add(ordinal)
            if index == HOTPOT_STAGE and component == "baseline":
                if all(w["family"] == "hotpotqa" for w, _ in pairs):
                    hotpot_updates += 1
                elif all(w["difficulty"] <= 6 and w["family"] != "hotpotqa" for w, _ in pairs):
                    replay_updates += 1
                else:
                    raise ValueError("Hotpot stage replay must use difficulty 0..6")
        if dict(counts) != expected_counts[index]:
            raise ValueError("actual V7 stage question mix differs from the frozen allocation")
        expected_components = {"baseline": STAGE_UPDATES[index], **{name: value["updates"]
            for name, value in components.items() if value["stage_index"] == index}}
        if (dict(component_counts) != expected_components
                or dict(baseline_counts) != stage["baseline_question_counts"]):
            raise ValueError("actual V7 baseline or memory-only addition component budget differs")
        if index == HOTPOT_STAGE and (hotpot_updates != HOTPOT_UPDATES or replay_updates != 1000):
            raise ValueError("Hotpot stage requires exactly 3000 Hotpot and 1000 replay updates")
        pairing_stages.append(pairing)
    if addition_sampling is not None and addition_sampling != memory_addition_sampling_receipt(
            baseline_hash.hexdigest(), initial_memory_counts, pair_registry):
        raise ValueError("memory-only addition complete-baseline content or initial count hash differs")
    pairing_receipt = stream.get("babi_pairing")
    if (pair_registry or pairing_receipt is not None or binding.get("babi_pairing") is not None) and (
            pairing_receipt != babi_pairing_receipt(pair_registry, pairing_stages)
            or binding.get("babi_pairing") != pairing_receipt):
        raise ValueError("bAbI pair registry or actual pairing statistics differ")
    verify_validation_plan(plan, worlds, dataset_sha256=data_manifest["dataset_sha256"])
    receipt = {"schema": MANIFEST_SCHEMA, "data_revision": DATA_REVISION, "source_files": {
        name: {"path": str(path.resolve()), "sha256": source_files[name]["sha256"]} for name, path in paths.items()},
        "inputs_manifest": {"path": str(manifest_path.resolve()), "sha256": inputs_manifest_sha256},
        "schedule_sha256": canonical(stream), "validation_plan_sha256": plan["plan_sha256"],
        "seed": seed, "updates": total_updates, "question_exposures": total_updates * 4,
        "stage_updates": stage_updates, "stage_question_counts": expected_counts,
        "base_stage_updates": list(STAGE_UPDATES), "memory_only_additions": additions,
        "memory_only_addition_sampling": addition_sampling,
        "babi_pairing": pairing_receipt,
        "stage_actual_kind_fractions": [stage["actual_kind_fractions"] for stage in normalized["stages"]],
        "question_counts": total_counts, "actual_kind_fractions": total_fractions,
        "data_role": "formal_training", "generation_complete": True, "resampled": False,
        "target_token_budget": "arm-specific; recount after R/X target tokenization"}
    return worlds, data_manifest, stream, plan, receipt


def _load_continuous_inputs(paths, manifest_path, manifest_sha, binding, seed):
    """Verify the new full-domain stream independently of legacy stage order."""
    normalized = normalize_curriculum(_read(paths["curriculum"]))
    if normalized.get("schedule_mode") != CONTINUOUS_MODE:
        raise ValueError("continuous manifest requires a continuous curriculum")
    info = normalized["continuous_mix"]
    stream, plan = _read(paths["schedule"]), _read(paths["validation_plan"])
    stage = normalized["stages"][0]
    additions = normalized["memory_only_additions"]
    counts = stage["question_counts"]
    fractions = stage["actual_kind_fractions"]
    if (stream.get("schema") != CURRICULUM_SCHEMA or stream.get("data_revision") != DATA_REVISION
            or stream.get("schedule_mode") != CONTINUOUS_MODE or stream.get("seed") != seed
            or stream.get("curriculum") != normalized or stream.get("continuous_mix") != info
            or stream.get("updates") != info["updates"] or stream.get("question_exposures") != info["question_exposures"]
            or stream.get("question_counts") != counts or stream.get("actual_kind_fractions") != fractions
            or stream.get("base_stage_updates") != list(STAGE_UPDATES)
            or stream.get("memory_only_additions") != additions or stream.get("shared_by_arms") != ["R", "X"]
            or stream.get("sampling_reads_gold_or_model_outputs") is not False):
        raise ValueError("continuous schedule identity or allocation differs")
    if (binding.get("seed") != seed or binding.get("continuous_mix") != info
            or binding.get("updates") != info["updates"] or binding.get("questions_per_update") != 4
            or binding.get("question_exposures") != info["question_exposures"]
            or binding.get("stage_updates") != [info["updates"]]
            or binding.get("stage_question_counts") != [counts]
            or binding.get("stage_actual_kind_fractions") != [fractions]
            or binding.get("question_counts") != counts or binding.get("actual_kind_fractions") != fractions
            or binding.get("base_stage_updates") != list(STAGE_UPDATES)
            or binding.get("memory_only_additions") != additions):
        raise ValueError("continuous manifest budget differs")
    worlds, data_manifest = load_worlds(paths["dataset"])
    if stream.get("dataset_sha256") != data_manifest["dataset_sha256"]:
        raise ValueError("continuous dataset identity differs")
    lookup = {(world["id"], question["id"]): (world, question) for world in worlds for question in world["questions"]}
    registry = babi_pair_registry(worlds)
    entries = stream.get("entries", [])
    if len(entries) != info["updates"]:
        raise ValueError("continuous stream update count differs")
    observed, strata, extra_batches = Counter(), Counter(), Counter()
    pairing = {name: Counter() for name in ("baseline", "memory_additions")}
    origins, extra_ordinals, identity_seen = {}, set(), set()
    all_pairs, long_count, original_long = {}, 0, 0
    for step, entry in enumerate(entries, 1):
        refs = entry.get("questions", [])
        if (entry.get("step") != step or entry.get("stage_index") != 0
                or entry.get("stage") != CONTINUOUS_STAGE or entry.get("warmup") is not False
                or len(refs) != 4):
            raise ValueError("continuous stream requires ordered steps in one full-domain stage")
        try:
            pairs = [lookup[(ref["world_id"], ref["question_id"])] for ref in refs]
        except (KeyError, TypeError):
            raise ValueError("continuous stream references an unknown question") from None
        if any(world["split"] != "train" or not 0 <= world["difficulty"] <= 7 for world, _ in pairs):
            raise ValueError("continuous stream includes non-TRAIN or ineligible data")
        verify_batch(pairs)
        stratum = continuous_stratum(pairs)
        if entry.get("mix_stratum") != stratum:
            raise ValueError("continuous stratum differs from actual source metadata")
        identity = continuous_entry_identity(entry)
        if identity in identity_seen:
            raise ValueError("continuous stream repeats an origin update identity")
        identity_seen.add(identity)
        all_pairs[identity] = pairs
        observed.update(question["kind"] for _, question in pairs)
        strata[stratum] += 1
        long = "/long/" in stratum
        long_count += long
        component = entry.get("budget_component")
        if not isinstance(component, str) or not component:
            raise ValueError("continuous update requires its declared budget component")
        if "origin_step" in entry:
            origin_step, metadata = entry["origin_step"], entry.get("origin_metadata")
            if (type(origin_step) is not int or not 1 <= origin_step <= info["origin_updates"]
                    or not isinstance(metadata, dict) or metadata.get("step") != origin_step
                    or metadata.get("budget_component", "baseline") != component
                    or "questions" in metadata or "long_addition_ordinal" in entry):
                raise ValueError("continuous original-update provenance differs")
            origins[origin_step] = {**metadata, "questions": refs}
            original_long += long
        else:
            ordinal = entry.get("long_addition_ordinal")
            if (component != "continuous_long_addition" or not long or type(ordinal) is not int
                    or not 0 <= ordinal < info["added_long_updates"] or ordinal in extra_ordinals
                    or "origin_metadata" in entry):
                raise ValueError("continuous long addition identity or source differs")
            extra_ordinals.add(ordinal)
            extra_batches[stratum.rsplit("/", 1)[1]] += 1
        pairing_component = "memory_additions" if component.startswith("memory_addition:") else "baseline"
        pairing[pairing_component].update(batch_pairing_counts(pairs, registry, require_full=pairing_component == "baseline"))
    if (set(origins) != set(range(1, info["origin_updates"] + 1))
            or extra_ordinals != set(range(info["added_long_updates"])) or observed != counts
            or dict(sorted(strata.items())) != info.get("stratum_counts")
            or long_count != info.get("long_updates") or original_long != info.get("origin_long_updates")
            or dict(extra_batches) != {key: value for key, value in info.get("added_long_updates_by_batch", {}).items() if value}
            or info.get("long_question_fraction") != long_count / len(entries)
            or info.get("added_long_updates") != max(0, (2 * info["origin_updates"] - 25 * original_long + 22) // 23)):
        raise ValueError("continuous actual coverage, long quota or question counts differ")
    expected_order = continuous_mix_order(entries, seed=seed, window_updates=info["window_updates"])
    if [continuous_entry_identity(entry) for entry in entries] != [continuous_entry_identity(entry) for entry in expected_order]:
        raise ValueError("continuous deterministic stratified-window order differs")
    origin_header = info.get("origin_schedule_header", {})
    original = {**origin_header, "entries": [origins[step] for step in range(1, info["origin_updates"] + 1)]}
    if (origin_header.get("schema") != CURRICULUM_SCHEMA or origin_header.get("data_revision") != DATA_REVISION
            or origin_header.get("seed") != seed or origin_header.get("dataset_sha256") != data_manifest["dataset_sha256"]
            or origin_header.get("updates") != info["origin_updates"]
            or info.get("origin_updates_preserved_exactly_once") is not True
            or not _sha(info.get("origin_schedule_sha256")) or canonical(original) != info["origin_schedule_sha256"]):
        raise ValueError("continuous original schedule coverage receipt differs")
    origin_curriculum = normalize_curriculum(origin_header.get("curriculum", {}))
    if origin_curriculum.get("schedule_mode", "staged") != "staged" or origin_curriculum["memory_only_additions"] != additions:
        raise ValueError("continuous origin must be the declared legacy QA coverage")
    _verify_continuous_origin(original, origin_curriculum, all_pairs, worlds, registry)
    if (stream.get("memory_only_addition_sampling") != origin_header.get("memory_only_addition_sampling")
            or binding.get("memory_only_addition_sampling") != stream.get("memory_only_addition_sampling")
            or stream.get("babi_pairing") != babi_pairing_receipt(registry, [pairing])
            or binding.get("babi_pairing") != stream.get("babi_pairing")):
        raise ValueError("continuous origin sampling or actual bAbI pairing differs")
    verify_validation_plan(plan, worlds, dataset_sha256=data_manifest["dataset_sha256"])
    receipt = {"schema": MANIFEST_SCHEMA, "data_revision": DATA_REVISION,
        "schedule_mode": CONTINUOUS_MODE, "continuous_mix": info,
        "source_files": {name: {"path": str(path.resolve()), "sha256": binding["source_files"][name]["sha256"]}
                         for name, path in paths.items()},
        "inputs_manifest": {"path": str(manifest_path.resolve()), "sha256": manifest_sha},
        "schedule_sha256": canonical(stream), "validation_plan_sha256": plan["plan_sha256"],
        "seed": seed, "updates": info["updates"], "question_exposures": info["question_exposures"],
        "stage_updates": [info["updates"]], "stage_question_counts": [counts],
        "stage_actual_kind_fractions": [fractions], "base_stage_updates": list(STAGE_UPDATES),
        "memory_only_additions": additions, "memory_only_addition_sampling": stream["memory_only_addition_sampling"],
        "babi_pairing": stream["babi_pairing"], "question_counts": counts, "actual_kind_fractions": fractions,
        "data_role": "formal_training", "generation_complete": True, "resampled": False,
        "target_token_budget": "arm-specific; recount after R/X target tokenization"}
    return worlds, data_manifest, stream, plan, receipt


def _verify_continuous_origin(original, curriculum, all_pairs, worlds, registry):
    """Check the preserved old coverage without treating its stages as live."""
    additions = curriculum["memory_only_additions"]
    components = {"memory_addition:" + str(index): item for index, item in enumerate(additions)}
    ordinal_sets = {name: set() for name in components}
    baseline_hash, baseline_step, cursor = hashlib.sha256(), 0, 0
    memory_counts = Counter({fact_identity(question): 0 for world in worlds if world["split"] == "train"
                             for question in world["questions"] if question["kind"] == "memory"})
    pairing_stages = []
    for index, stage in enumerate(curriculum["stages"]):
        counts, base_counts, actual_components = Counter(), Counter(), Counter()
        pairing = {name: Counter() for name in ("baseline", "memory_additions")}
        hotpot = 0
        for entry in original["entries"][cursor:cursor + stage["updates"]]:
            cursor += 1
            if (entry.get("step") != cursor or entry.get("stage_index") != index
                    or entry.get("stage") != stage["name"] or entry.get("warmup") != stage["warmup"]):
                raise ValueError("continuous origin stage identity differs")
            pairs = all_pairs["origin:" + str(cursor)]
            if any(world["difficulty"] > stage["max_difficulty"] for world, _ in pairs):
                raise ValueError("continuous preserved origin eligibility differs")
            component = entry.get("budget_component", "baseline")
            actual_components[component] += 1
            counts.update(question["kind"] for _, question in pairs)
            p = "baseline" if component == "baseline" else "memory_additions"
            pairing[p].update(batch_pairing_counts(pairs, registry, require_full=p == "baseline"))
            if component == "baseline":
                base_counts.update(question["kind"] for _, question in pairs)
                baseline_step += 1
                baseline_hash.update(baseline_entry_bytes(entry, baseline_step))
                memory_counts.update(fact_identity(question) for _, question in pairs if question["kind"] == "memory")
                if index == HOTPOT_STAGE:
                    hotpot += all(world["family"] == "hotpotqa" for world, _ in pairs)
            else:
                addition = components.get(component)
                ordinal = entry.get("selection_ordinal")
                if (addition is None or addition["stage_index"] != index
                        or type(ordinal) is not int or not 0 <= ordinal < addition["updates"]
                        or ordinal in ordinal_sets[component]
                        or any(question["kind"] != "memory" or world["family"] != addition["family"]
                               or world["difficulty"] != addition["difficulty"] for world, question in pairs)):
                    raise ValueError("continuous origin memory addition differs")
                ordinal_sets[component].add(ordinal)
        expected_components = {"baseline": STAGE_UPDATES[index], **{name: item["updates"]
            for name, item in components.items() if item["stage_index"] == index}}
        if (counts != stage["question_counts"] or base_counts != stage["baseline_question_counts"]
                or dict(actual_components) != expected_components or (index == HOTPOT_STAGE and hotpot != HOTPOT_UPDATES)):
            raise ValueError("continuous preserved origin budget differs")
        pairing_stages.append(pairing)
    if (original.get("memory_only_addition_sampling") != memory_addition_sampling_receipt(baseline_hash.hexdigest(), memory_counts, registry)
            or original.get("babi_pairing") != babi_pairing_receipt(registry, pairing_stages)):
        raise ValueError("continuous preserved origin sampling receipt differs")

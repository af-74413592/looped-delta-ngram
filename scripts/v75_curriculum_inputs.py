"""Strict, reproducible V7.5 slimming of already frozen V7 QA inputs.

The old four-file input contract is verified first. This module never promotes
the legacy simple worlds to V7 formal-world schema or changes validation bytes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import re
import shutil

import v7_curriculum_inputs as v7
from train_v5_curriculum import canonical, file_sha
from prepare_v75_simple_component import _verified_worlds, make_batches

MANIFEST_SCHEMA = "v75_frozen_slim_inputs_v1"
SCHEDULE_SCHEMA = "v75_slim_qa_schedule_v1"
CURRICULUM_SCHEMA = "v75_slim_curriculum_v1"
COMPONENT_SCHEMA = "v75_extra_train_component_v1"
CONTROLLED = "controlled_relation_time"
STAGE = "continuous_v75_slim"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha(path), "bytes": path.stat().st_size}


def checked(path, expected):
    path = Path(path)
    if file_sha(path) != expected.get("sha256") or path.stat().st_size != expected.get("bytes"):
        raise ValueError("frozen V7.5 input bytes differ: " + str(path))
    return path


def round_half_up(numerator, denominator):
    return (2 * numerator + denominator) // (2 * denominator)


def _allocation(groups, total, seed):
    available = sum(map(len, groups.values()))
    if not 0 <= total <= available:
        raise ValueError("insufficient old controlled short updates for the 25% QA quota")
    quotas = {key: total * len(values) // available for key, values in groups.items()} if available else {}
    remaining = total - sum(quotas.values())
    order = sorted(groups, key=lambda key: (-(total * len(groups[key]) % available),
        canonical([seed, "v75-stratum-remainder", key]), key))
    for key in order[:remaining]:
        quotas[key] += 1
    return quotas


def _pairs(refs, indexed):
    if not isinstance(refs, list) or len(refs) != 4:
        raise ValueError("every V7.5 QA update requires four intact questions")
    try:
        pairs = [indexed[ref["world_id"], ref["question_id"]] for ref in refs]
    except (KeyError, TypeError) as error:
        raise ValueError("unknown V7.5 question reference") from error
    if any(world["split"] != "train" for world, _ in pairs):
        raise ValueError("V7.5 schedule may use TRAIN worlds only")
    return pairs


def _stratum(pairs):
    families = {world["family"] for world, _ in pairs}
    levels = {world["difficulty"] for world, _ in pairs}
    lengths = {"long" if world.get("metadata", {}).get("memory_length_class") == "long" else "short"
               for world, _ in pairs}
    kinds = Counter(question["kind"] for _, question in pairs)
    shape = {tuple(sorted({"memory": 4}.items())): "memory4",
             tuple(sorted({"memory": 2, "common": 1, "absent": 1}.items())): "mixed",
             tuple(sorted({"memory": 3, "absent": 1}.items())): "simple_3m1a"}.get(tuple(sorted(kinds.items())))
    if len(families) != 1 or len(levels) != 1 or len(lengths) != 1 or shape is None:
        raise ValueError("V7.5 update must have one family, difficulty, length and approved batch shape")
    return "/".join((next(iter(families)), str(next(iter(levels))), next(iter(lengths)), shape))


def verify_component(component, source_dir, base_worlds):
    """Rebuild the complete simple component from its unchanged legacy source."""
    name = component.get("name")
    if (component.get("schema") != COMPONENT_SCHEMA or component.get("kind") != "simple"
            or not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)):
        raise ValueError("this revision accepts a named frozen simple component only")
    source_dir = Path(source_dir)
    provenance = component.get("provenance", {})
    if (file_sha(source_dir / "manifest.json") != provenance.get("source_manifest_sha256")
            or file_sha(source_dir / "train.jsonl") != provenance.get("train_sha256")):
        raise ValueError("simple source manifest/TRAIN hash binding differs")
    worlds, verified = _verified_worlds(source_dir)
    if worlds != component.get("worlds") or make_batches(worlds, seed=17) != component.get("batches"):
        raise ValueError("simple component changed source worlds or the complete once-only batch sequence")
    for key, value in verified.items():
        if key not in ("source_manifest", "train_path") and provenance.get(key) != value:
            raise ValueError("simple component source provenance differs: " + key)
    base_ids = {world["id"] for world in base_worlds}
    heldout = [world for world in base_worlds if world["split"] != "train"]
    def identities(world):
        meta = world.get("metadata", {})
        values = [world.get("group_id"), meta.get("source_memory_id"), meta.get("base_id"),
            meta.get("parent_source_group_id"), *meta.get("dependency_group_ids", [])]
        values.extend(question.get("source_group_id") for question in world.get("questions", []))
        return {value for value in values if isinstance(value, str) and value}
    heldout_ids = set().union(*(identities(world) for world in heldout)) if heldout else set()
    if any(world["id"] in base_ids or identities(world) & heldout_ids for world in worlds):
        raise ValueError("simple TRAIN identity overlaps base worlds or held-out mother sources")
    if (provenance.get("seed") != 17 or provenance.get("full_sample_once") is not True
            or provenance.get("labels_changed") is not False
            or provenance.get("raw_world_objects_changed") is not False
            or provenance.get("validation_used_for_training") is not False
            or provenance.get("test_opened") is not False):
        raise ValueError("simple component once-only TRAIN provenance differs")
    return worlds


def build_schedule(base_worlds, base_schedule, components, *, seed=17, long_fraction=0., mix_window=128):
    if seed != 17 or long_fraction not in (0., .02):
        raise ValueError("V7.5 slimming requires seed17 and an active long fraction of 0 or .02")
    if long_fraction:
        raise ValueError("active .02 requires an audited complete long_niah component; this revision only freezes slimming")
    indexed = {(world["id"], question["id"]): (world, question)
               for world in base_worlds for question in world["questions"]}
    groups, kept, old_long = defaultdict(list), [], []
    old_entries = base_schedule["entries"]
    for position, entry in enumerate(old_entries, 1):
        if entry.get("step") != position:
            raise ValueError("base QA schedule cursor differs")
        pairs = _pairs(entry["questions"], indexed)
        stratum = _stratum(pairs)
        item = (position, entry, stratum)
        family = pairs[0][0]["family"]
        if family != CONTROLLED:
            kept.append(item)
        elif "/long/" in stratum:
            old_long.append(item)
        else:
            groups[stratum].append(item)
    if not kept:
        raise ValueError("slimming requires noncontrolled QA updates")
    controlled_target = round_half_up(len(kept), 3)
    extra_updates = sum(len(component["batches"]) for component in components)
    old_target = controlled_target - extra_updates
    quotas = _allocation(groups, old_target, seed)
    chosen = []
    for key, values in groups.items():
        chosen.extend(sorted(values, key=lambda item: (
            canonical([seed, "v75-short-selection", key, item[0]]), item[0]))[:quotas[key]])
    base_selected = sorted(kept + chosen, key=lambda item: item[0])
    entries = []
    for position, entry, stratum in base_selected:
        entries.append({"origin_step": position, "base_schedule_step": position, "v75_source": "base",
            "origin_metadata": {key: value for key, value in entry.items() if key != "questions"},
            "source_entry_sha256": canonical(entry), "questions": copy.deepcopy(entry["questions"]),
            "budget_component": entry.get("budget_component", "baseline"), "mix_stratum": stratum})
    names, extra_ids, extra_counts = set(), set(), Counter()
    base_world_ids = {world["id"] for world in base_worlds}
    for component in components:
        name = component["name"]
        if name in names or component.get("kind") != "simple":
            raise ValueError("duplicate component name or unsupported extra kind")
        names.add(name)
        component_index = {}
        for world in component["worlds"]:
            if world["id"] in extra_ids or world["id"] in base_world_ids:
                raise ValueError("duplicate component/base world identity")
            extra_ids.add(world["id"])
            for question in world["questions"]:
                component_index[world["id"], question["id"]] = world, question
        exposed = Counter()
        for ordinal, refs in enumerate(component["batches"]):
            pairs = _pairs(refs, component_index)
            if len({world["group_id"] for world, _ in pairs}) != 4:
                raise ValueError("simple batch requires four distinct mother groups")
            stratum = _stratum(pairs)
            exposed.update((ref["world_id"], ref["question_id"]) for ref in refs)
            entries.append({"origin_step": len(old_entries) + sum(extra_counts.values()) + 1,
                "v75_source": name, "component_ordinal": ordinal, "budget_component": "v75_simple:" + name,
                "questions": copy.deepcopy(refs), "mix_stratum": stratum})
            extra_counts[name] += 1
        if set(exposed) != set(component_index) or any(count != 1 for count in exposed.values()):
            raise ValueError("simple component must expose every original question exactly once")
        indexed.update(component_index)
    entries = v7.continuous_mix_order(entries, seed=seed, window_updates=mix_window)
    question_counts, family_updates, strata = Counter(), Counter(), Counter()
    for step, entry in enumerate(entries, 1):
        entry.update(step=step, stage_index=0, stage=STAGE, warmup=False)
        pairs = _pairs(entry["questions"], indexed)
        question_counts.update(question["kind"] for _, question in pairs)
        family_updates[pairs[0][0]["family"]] += 1
        strata[entry["mix_stratum"]] += 1
    updates = len(entries)
    fractions = {key: value / (4 * updates) for key, value in sorted(question_counts.items())}
    curriculum = {"schema": CURRICULUM_SCHEMA, "seed": seed, "schedule_mode": "continuous_mix",
        "questions_per_update": 4, "stages": [{"name": STAGE, "updates": updates,
            "max_difficulty": 7, "warmup": False, "question_counts": dict(question_counts),
            "actual_kind_fractions": fractions}]}
    slimming = {"schema": "v75_qa_slimming_v1", "controlled_target_fraction": .25,
        "denominator": "all QA question exposures; every update contains four questions; raw LM excluded",
        "controlled_definition": [CONTROLLED, "simple", "future_long_niah"],
        "controlled_fraction_scope": "old controlled_relation_time plus V6 simple; bAbI remains separately classified by its original family; this is not a count of all synthetic data",
        "active_long_fraction": 0., "future_target_long_fraction": .02,
        "rounding": "nearest whole four-question update, half up; controlled=round_half_up(noncontrolled/3)",
        "noncontrolled_updates": len(kept), "controlled_updates": controlled_target,
        "actual_controlled_fraction": controlled_target / updates,
        "old_controlled_short_candidates": sum(map(len, groups.values())),
        "old_controlled_short_selected": old_target, "old_controlled_long_removed": len(old_long),
        "extra_component_updates": dict(extra_counts), "updates": updates,
        "question_exposures": 4 * updates, "window_updates": mix_window,
        "stratum_selection_quotas": dict(sorted(quotas.items())),
        "stratum_counts": dict(sorted(strata.items())), "updates_by_family": dict(sorted(family_updates.items())),
        "noncontrolled_base_steps": [item[0] for item in kept],
        "noncontrolled_original_subsequence_sha256": canonical([item[1] for item in kept]),
        "selected_controlled_base_steps": sorted(item[0] for item in chosen),
        "noncontrolled_preserved_exactly_once": True, "simple_questions_used_exactly_once": True,
        "validation_unchanged": True, "selection_uses_model_outputs": False,
        "selection_rule": "Hamilton quotas by difficulty and batch type; seed17 SHA256 ordering without replacement within each stratum"}
    return {"schema": SCHEDULE_SCHEMA, "schedule_mode": "continuous_mix", "seed": seed,
        "shared_by_arms": True, "dataset_sha256": base_schedule["dataset_sha256"],
        "base_schedule_canonical_sha256": canonical(base_schedule), "curriculum": curriculum,
        "entries": entries, "updates": updates, "question_exposures": updates * 4,
        "question_counts": dict(question_counts), "actual_kind_fractions": fractions,
        "slimming": slimming}


def prepare(dataset, curriculum, schedule, validation_plan, *, inputs_manifest,
            inputs_manifest_sha256, out, extra_components=(), seed=17, long_fraction=0., mix_window=128):
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to overwrite frozen V7.5 inputs: " + str(out))
    base_paths = dict(zip(v7.INPUT_NAMES, map(Path, (dataset, curriculum, schedule, validation_plan))))
    base_worlds, data_manifest, base_schedule, plan, _ = v7.load_frozen_inputs(**base_paths,
        inputs_manifest=inputs_manifest, inputs_manifest_sha256=inputs_manifest_sha256, seed=seed)
    components, sources = [], []
    for path in extra_components:
        component = read(path)
        source_dir = Path(component["provenance"]["source_manifest"]).parent
        verify_component(component, source_dir, base_worlds)
        components.append(component)
        sources.append((Path(path), source_dir))
    stream = build_schedule(base_worlds, base_schedule, components, seed=seed,
                            long_fraction=long_fraction, mix_window=mix_window)
    out.mkdir(parents=True)
    write(out / "curriculum.json", stream["curriculum"])
    write(out / "schedule.json", stream)
    frozen_components = []
    for component, (component_path, source_dir) in zip(components, sources):
        name = component["name"]
        directory = out / "components" / name
        directory.mkdir(parents=True)
        component_dest = out / "components" / (name + ".json")
        shutil.copyfile(component_path, component_dest)
        for filename in ("manifest.json", "train.jsonl"):
            shutil.copyfile(source_dir / filename, directory / filename)
        frozen_components.append({"name": name, "component": {"file": "components/" + name + ".json",
            **{key: value for key, value in record(component_dest).items() if key != "path"}},
            "source_files": {filename: {"file": "components/" + name + "/" + filename,
                **{key: value for key, value in record(directory / filename).items() if key != "path"}}
                for filename in ("manifest.json", "train.jsonl")}})
    paths = {**base_paths, "curriculum": out / "curriculum.json", "schedule": out / "schedule.json"}
    binding = {"schema": MANIFEST_SCHEMA, "status": "complete", "seed": seed,
        "data_role": "derived_training_inputs", "generation_complete": True,
        "base_inputs_manifest": record(inputs_manifest), "base_source_files": {k: record(v) for k, v in base_paths.items()},
        "source_files": {k: record(v) for k, v in paths.items()}, "components": frozen_components,
        "settings": {"seed": seed, "long_fraction": long_fraction, "mix_window": mix_window},
        "dataset_sha256": data_manifest["dataset_sha256"], "schedule_sha256": canonical(stream),
        "validation_plan_sha256": plan["plan_sha256"], "slimming": stream["slimming"]}
    binding["content_sha256"] = canonical(binding)
    write(out / "inputs_manifest.json", binding)
    receipt = {"schema": "v75_slim_preparation_receipt_v1", "status": "complete",
        "training_started": False, "gpu_preflight_passed": False, "slimming": stream["slimming"],
        "trainer_inputs": {**{k: str(v.resolve()) for k, v in paths.items()},
            "inputs_manifest": str((out / "inputs_manifest.json").resolve()),
            "inputs_manifest_sha256": file_sha(out / "inputs_manifest.json")}}
    write(out / "receipt.json", receipt)
    return receipt


def _local(root, item):
    name = item.get("file")
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("component binding requires a safe relative path")
    return checked(root / name, item)


def load_frozen_inputs(dataset, curriculum, schedule, validation_plan, *, inputs_manifest,
                       inputs_manifest_sha256, seed=17):
    path = Path(inputs_manifest)
    if file_sha(path) != inputs_manifest_sha256:
        raise ValueError("V7.5 inputs manifest SHA256 differs")
    binding = read(path)
    content = {key: value for key, value in binding.items() if key != "content_sha256"}
    if (binding.get("schema") != MANIFEST_SCHEMA or binding.get("status") != "complete"
            or binding.get("generation_complete") is not True or binding.get("seed") != seed or seed != 17
            or binding.get("data_role") != "derived_training_inputs"
            or canonical(content) != binding.get("content_sha256")):
        raise ValueError("V7.5 frozen manifest contract differs")
    paths = dict(zip(v7.INPUT_NAMES, map(Path, (dataset, curriculum, schedule, validation_plan))))
    if set(binding.get("source_files", {})) != set(v7.INPUT_NAMES):
        raise ValueError("V7.5 manifest must bind all four trainer inputs")
    for name, current in paths.items():
        checked(current, binding["source_files"][name])
    base_paths = {name: Path(item["path"]) for name, item in binding["base_source_files"].items()}
    # The large unchanged dataset and validation plan may be relocated by CLI.
    base_paths.update(dataset=paths["dataset"], validation_plan=paths["validation_plan"])
    for name, current in base_paths.items():
        checked(current, binding["base_source_files"][name])
    base_manifest = binding["base_inputs_manifest"]
    checked(base_manifest["path"], base_manifest)
    worlds, data_manifest, base_schedule, plan, _ = v7.load_frozen_inputs(**base_paths,
        inputs_manifest=base_manifest["path"], inputs_manifest_sha256=base_manifest["sha256"], seed=seed)
    components = []
    for item in binding["components"]:
        component = read(_local(path.parent, item["component"]))
        source_files = {name: _local(path.parent, value) for name, value in item["source_files"].items()}
        if (set(source_files) != {"manifest.json", "train.jsonl"}
                or source_files["manifest.json"].parent != source_files["train.jsonl"].parent
                or component["name"] != item["name"]):
            raise ValueError("V7.5 component source layout differs")
        verify_component(component, source_files["manifest.json"].parent, worlds)
        components.append(component)
    expected = build_schedule(worlds, base_schedule, components, **binding["settings"])
    actual = read(paths["schedule"])
    if (actual != expected or read(paths["curriculum"]) != expected["curriculum"]
            or canonical(actual) != binding["schedule_sha256"] or actual["slimming"] != binding["slimming"]
            or data_manifest["dataset_sha256"] != binding["dataset_sha256"]
            or plan["plan_sha256"] != binding["validation_plan_sha256"]):
        raise ValueError("V7.5 derived schedule, coverage or unchanged validation differs")
    needed = {ref["world_id"] for entry in expected["entries"] for ref in entry["questions"]}
    needed.update(item["world_id"] for item in plan["items"])
    all_worlds = worlds + [world for component in components for world in component["worlds"]]
    selected = [world for world in all_worlds if world["id"] in needed]
    v7.verify_validation_plan(plan, selected, dataset_sha256=data_manifest["dataset_sha256"])
    aggregate = canonical({"base_manifest": base_manifest["sha256"],
        "source_files": {key: value["sha256"] for key, value in binding["source_files"].items()},
        "components": binding["components"]})
    data_manifest = {**data_manifest, "training_inputs_aggregate_sha256": aggregate,
        "v75_selected_worlds": len(selected), "legacy_component_schemas_preserved": True}
    receipt = {**binding, "source_files": {k: record(v) for k, v in paths.items()},
        "inputs_manifest": record(path), "training_inputs_aggregate_sha256": aggregate,
        "updates": expected["updates"], "question_exposures": expected["question_exposures"],
        "resampled": False, "derived_schedule_rebuilt_and_verified": True}
    return selected, data_manifest, expected, plan, receipt

"""Verify and prepare the byte-frozen QA/raw curriculum without a backbone."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from ...compat import mean_slot_inputs as legacy
from ...common.scoring import VALIDATION_STRATA

INITIAL_WRITER_SHA256 = legacy.INITIAL_WRITER_SHA256
PATH_FIELDS = ("dataset", "curriculum", "schedule", "validation_plan", "inputs_manifest",
    "joint_inputs_manifest", "raw_inputs_manifest", "worlds_index", "protocol", "model",
    "frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration", "out")
DEFAULTS = dict(seed=17, device="cuda:0", cache_sources=256, activation_checkpointing=False,
    lr=3e-4, weight_decay=.01, clip_norm=1., max_new_tokens=256, val_every=1024, checkpoint_every=1024)
OPERATIONAL_FIELDS = {"command", "prepare_only", "resume", "stop_after_step", "stop_after_updates"}


def canonical(value):
    return legacy.canonical(value)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_config(config, *, base_dir=None, out=None):
    """Resolve locations and enforce the registered numerical configuration.

    Operational stopping/resume flags do not become persisted configuration.
    Validation and checkpoint intervals remain configurable positive integers;
    preparation excludes them and the training contract binds their final values.
    """
    if not isinstance(config, Mapping):
        raise ValueError("configuration must be a mapping")
    result = {**DEFAULTS, **{key: value for key, value in config.items() if key not in OPERATIONAL_FIELDS}}
    arm = result.get("arm", result.get("readout_arm"))
    if arm not in ("R", "X") or result.get("readout_arm", arm) != arm:
        raise ValueError("configuration requires one matching R/X readout arm")
    result.update(arm=arm, readout_arm=arm, architecture=legacy.normalize_architecture(result.get("architecture")))
    if (type(result["seed"]) is not int or result["seed"] != 17 or result["lr"] != 3e-4
            or result["weight_decay"] != .01 or result["clip_norm"] != 1.
            or type(result["max_new_tokens"]) is not int or result["max_new_tokens"] != 256):
        raise ValueError("requires seed 17, AdamW 3e-4/.01, clip norm 1 and 256 generated tokens")
    for name in ("val_every", "checkpoint_every"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if type(result["cache_sources"]) is not int or result["cache_sources"] < 0:
        raise ValueError("cache_sources must be a nonnegative integer")
    if type(result["activation_checkpointing"]) is not bool:
        raise ValueError("activation_checkpointing must be boolean")
    if not isinstance(result["device"], str) or not result["device"].strip():
        raise ValueError("device must be nonempty")
    for key, expected in (("inputs_manifest_sha256", legacy.QA_MANIFEST_SHA256),
                          ("joint_inputs_manifest_sha256", legacy.JOINT_MANIFEST_SHA256)):
        if result.get(key, expected) != expected:
            raise ValueError("configuration selects a different frozen " + key)
        result[key] = expected
    base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    if out is not None:
        result["out"] = out
    for key in PATH_FIELDS:
        if result.get(key) is not None:
            if not isinstance(result[key], (str, os.PathLike)) or not str(result[key]).strip():
                raise ValueError("invalid path: " + key)
            path = Path(result[key])
            result[key] = str((path if path.is_absolute() else base / path).resolve())
    return result


def read_config(path):
    path = Path(path).resolve()
    return canonical_config(json.loads(path.read_bytes()), base_dir=path.parent)


def _read(path):
    value = json.loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError("frozen JSON input must be an object")
    return value


def _record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_sha(path), bytes=path.stat().st_size)


def _checked(path, expected, *, label="input"):
    path = Path(path).resolve()
    if (not path.is_file() or file_sha(path) != expected.get("sha256")
            or ("bytes" in expected and path.stat().st_size != expected["bytes"])):
        raise ValueError("frozen " + label + " bytes or SHA256 differ")
    return path


def _bound(root, item, *, subdirectories=False):
    name = item.get("file") if isinstance(item, dict) else None
    if (not isinstance(name, str) or not name or Path(name).is_absolute()
            or ".." in Path(name).parts or "\\" in name
            or (not subdirectories and Path(name).name != name) or name in (".", "..")):
        raise ValueError("frozen input requires a safe relative filename")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("frozen input path escapes its manifest directory")
    return _checked(path, item, label=name)


def _verify_content(value):
    if value.get("content_sha256") != canonical({key: item for key, item in value.items() if key != "content_sha256"}):
        raise ValueError("manifest content digest differs")


def _selected_worlds(config, binding, qa, val):
    expected = {}
    for entry in qa["entries"]:
        for ref in entry["questions"]:
            expected[ref["world_id"]] = "train"
    for item in val["items"]:
        if expected.setdefault(item["world_id"], "val") != "val":
            raise ValueError("world is scheduled in both TRAIN and VAL")
    dataset = Path(config["dataset"])
    dataset_record = _record(dataset)
    exported = dataset_record["sha256"] == legacy.EXPORTED_DATASET_SHA256
    original = (dataset_record["sha256"] == binding["source_files"]["dataset"]["sha256"]
                and dataset_record["bytes"] == binding["source_files"]["dataset"].get("bytes", dataset_record["bytes"]))
    if not exported and not original:
        raise ValueError("dataset is neither the frozen source nor its registered selected export")
    worlds, identities = [], set()
    index_record = None
    if config.get("worlds_index") is not None:
        if not exported:
            raise ValueError("the registered world index belongs to the selected export")
        index_path = _checked(config["worlds_index"], {"sha256": legacy.WORLDS_INDEX_SHA256}, label="world index")
        index_record = _record(index_path)
        index = _read(index_path)
        legacy.require_schema(index, "world_index")
        entries = index.get("entries", {})
        if (index.get("file") != dataset.name or index.get("bytes") != dataset_record["bytes"]
                or index.get("sha256") != dataset_record["sha256"] or entries.keys() != expected.keys()
                or any(info.get("split") != expected[wid] for wid, info in entries.items())):
            raise ValueError("world index differs from the registered TRAIN/VAL population")
        with dataset.open("rb") as stream:
            for wid, info in entries.items():
                if (type(info.get("offset")) is not int or info["offset"] != stream.tell()
                        or type(info.get("bytes")) is not int or info["bytes"] < 1):
                    raise ValueError("world index offsets must be contiguous")
                raw = stream.read(info["bytes"])
                if len(raw) != info["bytes"] or hashlib.sha256(raw).hexdigest() != info.get("sha256"):
                    raise ValueError("world row hash differs")
                world = json.loads(raw)
                if world.get("id") != wid or world.get("split") != expected[wid]:
                    raise ValueError("world row identity differs")
                worlds.append(world)
                identities.add(wid)
            if stream.tell() != dataset_record["bytes"] or stream.read(1):
                raise ValueError("world index does not cover all dataset bytes")
    else:
        # The index is optional: scan exactly the same frozen bytes, without
        # resampling or rewriting worlds. A full source also has frozen extras.
        with dataset.open("rb") as stream:
            for line in stream:
                world = json.loads(line)
                wid = world.get("id")
                if not isinstance(wid, str) or not wid or wid in identities:
                    raise ValueError("duplicate or missing world ID")
                identities.add(wid)
                if wid in expected:
                    if world.get("split") != expected[wid]:
                        raise ValueError("selected world split differs")
                    worlds.append(world)
        if original and not exported:
            for item in binding.get("components", []):
                component = _read(_bound(Path(config["inputs_manifest"]).parent, item["component"], subdirectories=True))
                legacy.require_schema(component, "component")
                if component.get("name") != item.get("name") or component.get("kind") != "simple":
                    raise ValueError("frozen extra component identity differs")
                for spec in item["source_files"].values():
                    _bound(Path(config["inputs_manifest"]).parent, spec, subdirectories=True)
                for world in component["worlds"]:
                    wid = world["id"]
                    if wid in identities:
                        raise ValueError("component world repeats a source identity")
                    identities.add(wid)
                    if wid in expected:
                        if world.get("split") != expected[wid]:
                            raise ValueError("component world split differs")
                        worlds.append(world)
        if exported and identities != expected.keys():
            raise ValueError("selected export contains a different world population")
    if {world["id"] for world in worlds} != expected.keys():
        raise ValueError("the curriculum or validation references an unavailable world")
    groups = {split: {world.get("group_id") for world in worlds if world["split"] == split} for split in ("train", "val")}
    if None in groups["train"] or None in groups["val"] or groups["train"] & groups["val"]:
        raise ValueError("QA TRAIN and VAL mother groups overlap or are missing")
    return worlds, dataset_record, index_record


def verify_validation_plan(plan, worlds, *, dataset_sha256, split="val"):
    legacy.require_schema(plan, "validation_plan")
    if (split != "val" or plan.get("split") != split or not legacy.validation_revision_matches(plan)
            or plan.get("seed") != 17 or plan.get("dataset_sha256") != dataset_sha256
            or plan.get("selection_uses_model_outputs") is not False
            or plan.get("plan_sha256") != canonical({key: value for key, value in plan.items() if key != "plan_sha256"})):
        raise ValueError("validation split, seed, data identity or digest differs")
    indexed = {world["id"]: world for world in worlds}
    if len(indexed) != len(worlds):
        raise ValueError("duplicate world identity")
    items, strata = plan.get("items"), plan.get("strata")
    if (not isinstance(items, list) or len(items) != legacy.COURSE["validation_questions"]
            or not isinstance(strata, list) or len(strata) != legacy.COURSE["validation_strata"]
            or len(set(strata)) != len(strata) or set(strata) != set(VALIDATION_STRATA)):
        raise ValueError("validation requires the complete registered questions and strata")
    occurrences, facts, counts = set(), {}, Counter()
    for item in items:
        world = indexed.get(item.get("world_id"))
        if (world is None or world.get("split") != "val"
                or world.get("metadata", {}).get("evaluation_role") != "checkpoint_selection"
                or canonical(world) != item.get("world_sha256")):
            raise ValueError("validation world differs from its frozen identity")
        questions = [question for question in world["questions"] if question["id"] == item.get("question_id")]
        if len(questions) != 1 or canonical(questions[0]) != item.get("question_sha256"):
            raise ValueError("validation question differs from its frozen identity")
        question = questions[0]
        fact, kind = question.get("fact_identity"), question.get("kind")
        if not isinstance(fact, str) or not fact:
            raise ValueError("validation question requires an independent fact identity")
        if fact in facts and not (kind == facts[fact] == "common"):
            raise ValueError("validation repeats an independent fact")
        facts[fact] = kind
        counts[kind] += 1
        identifier = item.get("id")
        if not identifier or identifier in occurrences:
            raise ValueError("duplicate or missing validation occurrence")
        occurrences.add(identifier)
        if (any(item.get(key) != world.get(key) for key in ("group_id", "family", "difficulty", "variant"))
                or item.get("stratum") != world["family"] + "/" + kind):
            raise ValueError("validation occurrence metadata differs")
    if set(strata) != {item["stratum"] for item in items} or plan.get("counts") != {"occurrences": len(items), "by_kind": dict(counts)}:
        raise ValueError("validation counts differ from frozen occurrences")
    return indexed


def _validate_qa(qa, curriculum, worlds):
    legacy.require_schema(qa, "qa_schedule")
    legacy.require_schema(curriculum, "curriculum")
    if (qa.get("seed") != 17 or qa.get("schedule_mode") != "continuous_mix" or qa.get("curriculum") != curriculum
            or len(curriculum.get("stages", [])) != 1 or qa.get("updates") != legacy.COURSE["qa_updates"]
            or len(qa.get("entries", [])) != legacy.COURSE["qa_updates"]
            or qa.get("question_exposures") != 4 * legacy.COURSE["qa_updates"]):
        raise ValueError("frozen QA curriculum budget or identity differs")
    indexed = {world["id"]: world for world in worlds}
    for step, entry in enumerate(qa["entries"], 1):
        refs = entry.get("questions", [])
        if entry.get("step") != step or len(refs) != 4 or len({(q["world_id"], q["question_id"]) for q in refs}) != 4:
            raise ValueError("QA requires ordered intact four-question updates")
        for ref in refs:
            world = indexed.get(ref["world_id"])
            if (world is None or world.get("split") != "train"
                    or sum(question.get("id") == ref["question_id"] for question in world["questions"]) != 1):
                raise ValueError("QA references an unknown or non-TRAIN question")


def load_raw_inputs(manifest_path, expected_sha256):
    path = _checked(manifest_path, {"sha256": expected_sha256}, label="raw manifest")
    manifest = _read(path)
    legacy.require_schema(manifest, "raw_manifest")
    _verify_content(manifest)
    if (manifest.get("status") != "complete" or manifest.get("seed") != 17
            or manifest.get("episode_tokens") != 2048 or manifest.get("prediction_block_tokens") != 512
            or manifest.get("prefix_tokens") != 128 or manifest.get("actual_source_write_chunk_tokens") != 128
            or manifest.get("tokenizer_identity") != legacy.TOKENIZER_IDENTITY
            or manifest.get("formal_tokenizer_verified") is not True
            or manifest.get("tokenizer_file", {}).get("sha256") != legacy.TOKENIZER_FILE_SHA256):
        raise ValueError("raw predict-before-write input contract differs")
    episodes, groups, token_hashes = {}, {}, {}
    for split in ("train", "val"):
        source = _bound(path.parent, manifest["files"][split + ".jsonl"])
        rows, identities = [], set()
        with source.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                legacy.require_schema(row, "raw_episode")
                identifier, articles = row.get("id"), row.get("articles")
                if (row.get("split") != split or row.get("kind") != "document"
                        or not isinstance(identifier, str) or not identifier or identifier in identities
                        or not row.get("group_id") or not isinstance(articles, list) or len(articles) != 1):
                    raise ValueError("raw document episode identity differs")
                ids = articles[0].get("token_ids")
                if not isinstance(ids, list) or len(ids) != 2048 or any(type(value) is not int or value < 0 for value in ids):
                    raise ValueError("raw original episode tokens differ")
                meta, origin = row.get("metadata", {}), row.get("origin", {})
                start, end = origin.get("document_token_start"), origin.get("document_token_end")
                document, original_sha = origin.get("document_id"), origin.get("original_document_tokens_sha256")
                if (type(start) is not int or type(end) is not int or start < 0 or start % 2048 or end - start != 2048
                        or not isinstance(document, str) or not document
                        or not isinstance(original_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", original_sha)
                        or not isinstance(origin.get("original_source_group_id"), str) or not origin["original_source_group_id"]
                        or articles[0].get("id") != f"{document}:{start}:{end}"
                        or not legacy.raw_identity_matches(row, document, start, end)):
                    raise ValueError("raw original document provenance differs")
                if (meta.get("contiguous_original_tokens") is not True or meta.get("bridged_pool_gaps") is not False
                        or meta.get("source_group_split") != split or meta.get("source_only_selection") is not True
                        or legacy.source_group_split(row["group_id"]) != split
                        or (split == "val" and legacy.validation_role(row["group_id"]) != "checkpoint_selection")
                        or meta.get("data_role") != ("formal_training" if split == "train" else "raw_validation")
                        or meta.get("evaluation_role") != ("training" if split == "train" else "checkpoint_selection")
                        or row.get("source") not in manifest.get("source_files", {})
                        or origin.get("source_file_sha256") != manifest["source_files"].get(row.get("source"), {}).get("sha256")
                        or origin.get("final_document_group_id") != row["group_id"]
                        or meta.get("protected_entities_absent") is not True
                        or meta.get("tokenizer_identity") != manifest["tokenizer_identity"]
                        or origin.get("window_tokens_sha256") != canonical(ids)):
                    raise ValueError("raw source admission or isolation differs")
                identities.add(identifier)
                rows.append(row)
        counts = manifest["counts"][split]
        if (not rows or len(rows) != counts["episodes"] or len({row["group_id"] for row in rows}) != counts["groups"]
                or sum(len(row["articles"][0]["token_ids"]) - 512 for row in rows) != counts["target_tokens_per_epoch"]):
            raise ValueError("raw input budget differs")
        episodes[split] = rows
        groups[split] = {row["group_id"] for row in rows}
        token_hashes[split] = {row["origin"]["window_tokens_sha256"] for row in rows}
    if groups["train"] & groups["val"] or token_hashes["train"] & token_hashes["val"]:
        raise ValueError("raw TRAIN and VAL overlap")
    return episodes, manifest


def joint_schedule(qa, train_episodes, *, schema, qa_per_raw=4, loss_weight=1.):
    """Rebuild the registered ordered stream, preserving every QA reference."""
    if (qa.get("schedule_mode") != "continuous_mix" or len(qa["curriculum"]["stages"]) != 1
            or type(qa_per_raw) is not int or qa_per_raw != 4 or loss_weight != 1.):
        raise ValueError("joint stream requires the registered four-to-one unit-weight course")
    ids = [row["id"] for row in train_episodes]
    if not ids or len(set(ids)) != len(ids) or any(row["split"] != "train" for row in train_episodes):
        raise ValueError("joint raw stream requires unique TRAIN episodes")
    entries, raw_index, epoch_order = [], 0, []
    for index, item in enumerate(qa["entries"], 1):
        if item.get("step") != index or len(item.get("questions", [])) != 4:
            raise ValueError("QA stream order differs")
        entries.append({**copy.deepcopy(item), "update_kind": "qa", "qa_step": index, "qa_entry_sha256": canonical(item)})
        if index % qa_per_raw == 0 or index == len(qa["entries"]):
            if raw_index % len(ids) == 0:
                epoch = raw_index // len(ids)
                epoch_order = sorted(ids, key=lambda identity: canonical(["raw-epoch", 17, epoch, identity]))
            identity = epoch_order[raw_index % len(ids)]
            raw_index += 1
            entries.append(dict(update_kind="raw_lm", raw_ordinal=raw_index, episode_ids=[identity],
                raw_loss_weight=loss_weight, questions=[]))
    for step, item in enumerate(entries, 1):
        item.update(step=step, stage_index=0, stage="continuous_qa_raw", warmup=False)
    curriculum = copy.deepcopy(qa["curriculum"])
    curriculum["stages"][0].update(name="continuous_qa_raw", updates=len(entries), max_difficulty=7, warmup=False,
        qa_updates=len(qa["entries"]), raw_updates=raw_index)
    by_id = {row["id"]: row for row in train_episodes}
    raw_tokens = sum(len(by_id[item["episode_ids"][0]]["articles"][0]["token_ids"]) - 512
        for item in entries if item["update_kind"] == "raw_lm")
    return dict(schema=schema, schedule_mode="continuous_qa_raw", seed=17, shared_by_arms=True,
        curriculum=curriculum, entries=entries, updates=len(entries), qa_updates=len(qa["entries"]),
        raw_updates=raw_index, question_exposures=qa["question_exposures"], raw_target_token_exposures=raw_tokens,
        qa_schedule_canonical_sha256=canonical(qa),
        interleaving=dict(qa_per_raw=qa_per_raw, raw_loss_weight=loss_weight,
            actual_raw_update_fraction=raw_index / len(entries), qa_subsequence_preserved_exactly=True,
            raw_epoch_order="seed17 content-addressed permutation without replacement per epoch"),
        validation=dict(cursor="joint_optimizer_attempt", qa_selection="full QA plan every1024 and final",
            raw_validation="separate mean NLL; never selects QA checkpoint", early_role_diagnostic=2000),
        denominators=dict(qa_long_fraction="QA substream only", raw_fraction="all optimizer attempts",
            loss="QA or raw group target-token mean for its own update; no unequal token sums added"))


def load_inputs(config):
    """Return worlds, data identity, full joint schedule, VAL, raw, and receipts."""
    config = canonical_config(config)
    for key in ("dataset", "curriculum", "schedule", "validation_plan", "inputs_manifest", "joint_inputs_manifest"):
        if config.get(key) is None:
            raise ValueError("missing frozen input: " + key)
    manifest_path = _checked(config["inputs_manifest"], {"sha256": legacy.QA_MANIFEST_SHA256}, label="QA manifest")
    binding = _read(manifest_path)
    legacy.require_schema(binding, "qa_manifest")
    _verify_content(binding)
    if (binding.get("status") != "complete" or binding.get("generation_complete") is not True
            or binding.get("seed") != 17 or binding.get("data_role") != "derived_training_inputs"
            or binding.get("settings") != dict(seed=17, long_fraction=0., mix_window=128)
            or set(binding.get("source_files", {})) != {"dataset", "curriculum", "schedule", "validation_plan"}):
        raise ValueError("frozen QA manifest protocol differs")
    sources = {}
    for name in ("curriculum", "schedule", "validation_plan"):
        sources[name] = _record(_checked(config[name], binding["source_files"][name], label=name))
    qa, curriculum, val = (_read(config[name]) for name in ("schedule", "curriculum", "validation_plan"))
    if (canonical(qa) != binding.get("schedule_sha256") or qa.get("dataset_sha256") != binding.get("dataset_sha256")
            or qa.get("slimming") != binding.get("slimming") or val.get("plan_sha256") != binding.get("validation_plan_sha256")):
        raise ValueError("QA schedule or VAL differs from its manifest")
    worlds, dataset_record, index_record = _selected_worlds(config, binding, qa, val)
    sources["dataset"] = dataset_record
    if index_record is not None:
        sources["worlds_index"] = index_record
    _validate_qa(qa, curriculum, worlds)
    verify_validation_plan(val, worlds, dataset_sha256=binding["dataset_sha256"])
    joint_path = _checked(config["joint_inputs_manifest"], {"sha256": legacy.JOINT_MANIFEST_SHA256}, label="joint manifest")
    joint_manifest = _read(joint_path)
    legacy.require_schema(joint_manifest, "joint_manifest")
    _verify_content(joint_manifest)
    if joint_manifest.get("seed") != 17 or joint_manifest.get("status") != "complete":
        raise ValueError("joint manifest protocol differs")
    _checked(config["schedule"], joint_manifest["qa_schedule"], label="joint QA schedule")
    raw_path = config.get("raw_inputs_manifest") or joint_manifest["raw_manifest"]["path"]
    raw, raw_manifest = load_raw_inputs(raw_path, joint_manifest["raw_manifest"]["sha256"])
    schedule_path = _bound(joint_path.parent, joint_manifest["files"]["joint_schedule.json"])
    if file_sha(schedule_path) != legacy.JOINT_SCHEDULE_SHA256:
        raise ValueError("joint schedule bytes differ from the registered full course")
    actual = _read(schedule_path)
    legacy.require_schema(actual, "joint_schedule")
    expected = joint_schedule(qa, raw["train"], schema=legacy.joint_schedule_schema(joint_manifest),
        qa_per_raw=joint_manifest["qa_per_raw"], loss_weight=joint_manifest["raw_loss_weight"])
    if actual != expected:
        raise ValueError("joint update content/order differs from verified QA and raw inputs")
    for key in ("updates", "qa_updates", "raw_updates", "question_exposures", "raw_target_token_exposures"):
        if actual[key] != joint_manifest[key] or (key in legacy.COURSE and actual[key] != legacy.COURSE[key]):
            raise ValueError("joint budget differs: " + key)
    joint = dict(manifest_sha256=legacy.JOINT_MANIFEST_SHA256, joint_schedule_sha256=canonical(actual),
        raw_manifest_sha256=joint_manifest["raw_manifest"]["sha256"],
        qa_schedule_sha256=joint_manifest["qa_schedule"]["sha256"],
        **{key: actual[key] for key in ("updates", "qa_updates", "raw_updates", "question_exposures", "raw_target_token_exposures")},
        validation=actual["validation"], denominators=actual["denominators"],
        raw_objective=raw_manifest["training_objective"], resampled=False)
    aggregate = canonical(dict(qa_manifest=legacy.QA_MANIFEST_SHA256,
        source_files={key: value["sha256"] for key, value in sources.items()}, joint_inputs=joint))
    receipt = dict(inputs_manifest_sha256=legacy.QA_MANIFEST_SHA256, source_files=sources,
        settings=binding["settings"], training_inputs_aggregate_sha256=aggregate, selected_worlds=len(worlds),
        original_dataset_sha256=binding["dataset_sha256"], resampled=False, joint_inputs=joint)
    manifest = dict(dataset_sha256=binding["dataset_sha256"], exported_dataset_sha256=dataset_record["sha256"],
        selected_worlds=len(worlds), training_inputs_aggregate_sha256=aggregate)
    return worlds, manifest, actual, val, raw, receipt


def artifact_receipt(config, *, prepare_only=False):
    """Bind every calibration/frequency artifact, including frequency arrays.

    Preparation does not waive any formal binding. It hashes calibration bytes
    and small receipts, without loading a tokenizer or frozen model weights.
    """
    records = {}
    for name, expected in legacy.ARTIFACTS.items():
        if config.get(name) is None:
            raise ValueError("missing frozen artifact: " + name)
        records[name] = _record(_checked(config[name], {"sha256": expected}, label=name))
    frequency = _read(config["frequencies"])
    _verify_content(frequency)
    frequency_files = [frequency["normalized_pieces"], frequency["token_id_to_piece_id"]]
    if set(frequency["orders"]) != {"1", "2", "3"}:
        raise ValueError("frequency manifest must bind all three orders")
    for order in ("1", "2", "3"):
        frequency_files.extend(frequency["orders"][order][key] for key in ("keys", "df"))
    for record in frequency_files:
        _bound(Path(config["frequencies"]).parent, record)
    pool_receipt_path = Path(config["pool_calibration"]).with_suffix(".receipt.json")
    pool_receipt = _read(pool_receipt_path)
    if pool_receipt.get("calibration_sha256") != records["pool_calibration"]["sha256"]:
        raise ValueError("pool calibration receipt differs from the frozen artifact")
    records["pool_calibration"]["receipt_sha256"] = file_sha(pool_receipt_path)
    cap = _read(config["cap_calibration"])
    if cap.get("status") != "complete" or cap.get("epsilon") != .01 * cap.get("c_max", float("nan")):
        raise ValueError("cap calibration protocol differs")
    return records


def protocol_receipt(path):
    return _record(_checked(path, {"sha256": legacy.PROTOCOL_SHA256}, label="protocol"))


def _immutable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if _read(path) != value:
            raise ValueError("existing prepared run differs")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".prepared-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8"))
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if _read(path) != value:
                raise ValueError("concurrent prepared run differs")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(config, out=None):
    """Validate the complete course; optionally publish immutable prepared.json."""
    config = canonical_config(config)
    if not config.get("model") or not config.get("protocol"):
        raise ValueError("preparation requires model location and protocol, without loading model weights")
    _, manifest, schedule, val, _, frozen = load_inputs(config)
    artifacts, protocol = artifact_receipt(config, prepare_only=True), protocol_receipt(config["protocol"])
    # Intervals are selected on the first train call, then resume binds them in
    # its method contract. Stopping and output location never affect preparation.
    config_binding = {key: config[key] for key in ("arm", "readout_arm", "seed", "architecture", "model",
        "cache_sources", "activation_checkpointing", "max_new_tokens")}
    binding = dict(config=config_binding, protocol=protocol, artifacts=artifacts,
        frozen_inputs=frozen, dataset_sha256=manifest["dataset_sha256"])
    prepared = dict(schema="mean_slot_prepared", arm=config["arm"], seed=17, protocol=protocol,
        joint_inputs=frozen["joint_inputs"], inputs_manifest_sha256=legacy.QA_MANIFEST_SHA256,
        joint_schedule_file_sha256=legacy.JOINT_SCHEDULE_SHA256, expected_artifacts=dict(legacy.ARTIFACTS),
        validation_plan_sha256=val["plan_sha256"], frozen_inputs=frozen, artifacts=artifacts,
        config_binding=config_binding, binding_sha256=canonical(binding),
        initial_writer_sha256=INITIAL_WRITER_SHA256,
        course={key: schedule[key] for key in ("updates", "qa_updates", "raw_updates")},
        training_inputs_aggregate_sha256=frozen["training_inputs_aggregate_sha256"])
    if out is not None:
        _immutable_json(Path(out) / "prepared.json", prepared)
    return prepared

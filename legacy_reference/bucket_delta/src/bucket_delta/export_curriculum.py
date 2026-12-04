"""Export already frozen V7 QA/raw selections without sampling or model loads.

Run with ``python -m bucket_delta.export_curriculum --config OLD_CONFIG
--output NEW_DIRECTORY --start-step 1 --updates 12288``. The old configuration
supplies input paths and externally frozen manifest hashes, never executable
code. All source files are read-only. Output worlds/episodes are external
indexed JSONL tables; schedule lines contain references, not repeated text.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import sys
import types
from pathlib import Path, PurePosixPath
from itertools import chain

from .data import WorldStore, EpisodeStore, file_sha256, write_indexed_jsonl, resolve_questions
from .probes import build_controlled_probe
from .text import encode_target, question_prompt, target_text, tokenize_source_blocks, validate_arm


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _legacy_json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def legacy_tokenizer_identity(tokenizer):
    """Original raw corpus identity, from delta_ngram.raw_lm (not file SHA).

The historic fingerprint hashes this receipt using ASCII-escaped canonical
JSON. It binds the wrapper class, complete vocabulary, serialized backend
pipeline, and special IDs. Keep its serialization distinct from ``canonical``.
    """
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else tokenizer.mapping
    identity = {"class": type(tokenizer).__name__, "vocab_sha256": _legacy_json_hash(vocab),
        "pipeline_sha256": _legacy_json_hash(json.loads(tokenizer.backend_tokenizer.to_str())) if hasattr(tokenizer, "backend_tokenizer") else None,
        "special_tokens": {name: getattr(tokenizer, name, None) for name in ("pad_token_id", "eos_token_id", "bos_token_id")}}
    return {"identity": identity, "fingerprint": "sha256:" + _legacy_json_hash(identity)}


def _raw_fingerprint_binding(tokenizer, root, actual, expected):
    if actual["fingerprint"] == expected:
        return {"mode": "exact_raw_fingerprint", "actual": actual, "historical": actual,
                "observed_historical_backend_differences": []}
    # This is a recorded migration of the *receipt*, not a generic tokenizer
    # equivalence assertion. The training backend must still equal every field
    # of the frozen source file. Only the four observed 5.5 serialization flags
    # and its declared wrapper class may reconstruct the old corpus receipt.
    if type(tokenizer).__name__ != "Qwen2TokenizerFast":
        raise ValueError("loaded tokenizer differs from frozen raw semantic identity")
    source = _read(root / "tokenizer.json")
    current = json.loads(tokenizer.backend_tokenizer.to_str())
    if _legacy_json_hash(current) != _legacy_json_hash(source):
        raise ValueError("raw receipt compatibility requires the complete backend to equal frozen file")
    if _read(root / "tokenizer_config.json").get("tokenizer_class") != "Qwen2Tokenizer":
        raise ValueError("raw receipt compatibility has an unexpected declared tokenizer class")
    historical = json.loads(json.dumps(source))
    changes = []
    try:
        decoder = historical["decoder"]
        pretokenizer = historical["pre_tokenizer"]["pretokenizers"][1]
        if decoder["type"] != "ByteLevel" or historical["pre_tokenizer"]["type"] != "Sequence" or pretokenizer["type"] != "ByteLevel":
            raise ValueError("raw receipt compatibility has an unexpected backend shape")
        for container, path, key in [(decoder, "$.decoder", name) for name in
                ("add_prefix_space", "trim_offsets", "use_regex")] + [
                (pretokenizer, "$.pre_tokenizer.pretokenizers[1]", "trim_offsets")]:
            if container[key] is not False:
                raise ValueError("raw receipt compatibility requires the four observed false source flags")
            container[key] = True
            changes.append({"path": path + "." + key, "frozen_file_and_current_backend": False,
                            "historical_generator_backend": True})
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("raw receipt compatibility has an unexpected backend shape") from error
    reconstructed = {**actual["identity"], "class": "Qwen2Tokenizer", "pipeline_sha256": _legacy_json_hash(historical)}
    generated = {"identity": reconstructed, "fingerprint": "sha256:" + _legacy_json_hash(reconstructed)}
    if generated["fingerprint"] != expected:
        raise ValueError("reconstructed historical raw semantic identity differs")
    return {"mode": "byte_bound_qwen_457_to_55_receipt", "actual": actual, "historical": generated,
            "current_backend_equals_complete_frozen_file": True,
            "frozen_file_pipeline_sha256": _legacy_json_hash(source),
            "observed_historical_backend_differences": changes,
            "scope": "Original raw IDs are not re-tokenized. All four tokenizer files are byte-identical. Current QA/source token parity is audited separately; this does not assert general equivalence of tokenizer versions or decoder/offset behavior."}


def verify_export_tokenizer(tokenizer, tokenizer_path, config, raw_manifest=None):
    """Check byte identity and historic semantic identity as separate gates."""
    root = Path(tokenizer_path)
    files = {name: file_sha256(root / name) for name in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja")
        if (root / name).is_file()}
    required = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}
    if not required.issubset(files):
        raise ValueError("local tokenizer files are incomplete")
    identity = legacy_tokenizer_identity(tokenizer)
    if raw_manifest is not None:
        if files["tokenizer.json"] != raw_manifest.get("tokenizer_file", {}).get("sha256"):
            raise ValueError("loaded tokenizer differs from frozen raw tokenizer file bytes")
    if not config.get("tokenizer_verification"):
        raise ValueError("local tokenizer requires the frozen byte-verification receipt")
    receipt = _read(config["tokenizer_verification"])
    if receipt.get("status") != "passed" or receipt.get("all_files_identical") is not True:
        raise ValueError("tokenizer byte verification has not passed")
    records = receipt.get("files", {})
    if not isinstance(records, dict) or not required.issubset(records):
        raise ValueError("tokenizer byte verification is incomplete")
    for name, row in records.items():
        if (name not in files or not isinstance(row, dict) or row.get("equal") is not True
                or row.get("reference_sha256") != files[name] or row.get("candidate_sha256") != files[name]):
            raise ValueError("actual tokenizer differs from frozen byte-verification receipt: " + name)
    binding = _raw_fingerprint_binding(tokenizer, root, identity, raw_manifest.get("tokenizer_identity")) if raw_manifest else None
    return {**identity, "raw_binding": binding, "files_sha256": files,
            "verification_sha256": file_sha256(config["tokenizer_verification"])}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _bound(path, expected, label):
    path = Path(path).resolve()
    if not isinstance(expected, str) or len(expected) != 64 or file_sha256(path) != expected:
        raise ValueError(label + " SHA256 differs from frozen input")
    return path


def _local_file(root, item):
    name = item.get("file")
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute() or any(p in (".", "..") for p in name.split("/"))):
        raise ValueError("manifest filename must remain beneath its input root")
    path = _bound(Path(root) / name, item.get("sha256"), name)
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("manifest file escapes its input root")
    if path.stat().st_size != item.get("bytes"):
        raise ValueError("manifest file size differs")
    return path


def _self_hash(value):
    content = dict(value)
    expected = content.pop("content_sha256", None)
    if canonical(content) != expected:
        raise ValueError("manifest content hash differs")


def _new_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _jsonl(path):
    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("frozen tables cannot contain blank lines")
            yield json.loads(line)


def _qa_batch(refs, worlds, *, allow_simple=False):
    if len(refs) != 4 or len({(r["world_id"], r["question_id"]) for r in refs}) != 4:
        raise ValueError("frozen QA update must retain four distinct question references")
    resolved = list(resolve_questions({"id": "export-check", "split": "train", "questions": refs}, worlds))
    counts = Counter(row["question"]["kind"] for row in resolved)
    simple = counts == {"memory": 3, "absent": 1} and allow_simple
    if counts not in ({"memory": 4}, {"memory": 2, "common": 1, "absent": 1}) and not simple:
        raise ValueError("QA must be memory4 or 2M1C1A")
    facts = [row["question"].get("fact_identity") for row in resolved]
    if not allow_simple and (None in facts or len(set(facts)) != 4):
        raise ValueError("QA update must retain four distinct independent facts")
    if counts.get("absent") and not simple:
        memory_worlds = {r["world_id"] for r in resolved if r["question"]["kind"] == "memory"}
        if next(r["world_id"] for r in resolved if r["question"]["kind"] == "absent") not in memory_worlds:
            raise ValueError("absent question must share its exact memory world")
    return resolved, "simple_3m1a" if simple else "memory4" if counts == {"memory": 4} else "2M1C1A"


def load_reference_formatters(source):
    """Audit-only import of four inspected pure formatting modules.

Import boundaries reject a helper that now imports a model/runtime. Modules
are removed/restored afterward; the production runner never uses this path.
    """
    root = Path(source)
    if (root / "scripts").is_dir():
        root = root / "scripts"
    names = ("v5_curriculum_contract", "v6_readout_contract", "v7_answer_contract", "v7_text_contract")
    modules, old, hashes = {}, {}, {}
    try:
        for name in names:
            path = root / (name + ".py")
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imported = [node.module]
                else:
                    continue
                if any(item not in {"re", "__future__", *names} for item in imported):
                    raise ValueError("reference formatter has a non-formatting dependency")
            old[name] = sys.modules.get(name)
            module = types.ModuleType(name)
            module.__file__ = str(path)
            sys.modules[name] = module
            exec(compile(tree, str(path), "exec"), module.__dict__)
            modules[name], hashes[path.name] = module, file_sha256(path)
        return modules["v6_readout_contract"], modules["v7_text_contract"], hashes
    finally:
        for name, module in old.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def export_frozen_inputs(config, output, *, start_step=1, updates=None, tokenizer=None,
                         reference_source=None, tokenizer_path=None, arms=("R", "X")):
    """Convert a contiguous slice of the exact saved joint/QA schedule.

``config`` uses the original run's dataset/curriculum/schedule/validation_plan,
inputs_manifest + hash, and (when present) joint_inputs_manifest + hash and
raw_inputs_manifest. Explicit overrides relocate byte-identical frozen data.
``tokenizer`` is optional; its prompt/target IDs are counted, never estimated.
    """
    config = dict(config)
    if (not isinstance(arms, (list, tuple)) or not arms or len(set(arms)) != len(arms)):
        raise ValueError("export arms must be a nonempty unique R/X list")
    arms = tuple(validate_arm(arm) for arm in arms)
    if reference_source is not None and tokenizer is None:
        raise ValueError("token parity audit requires an actual local tokenizer")
    reference = load_reference_formatters(reference_source) if reference_source else None
    checked_worlds, checked_questions = set(), {arm: set() for arm in arms}
    source_token_digest = hashlib.sha256()
    token_digests = {arm: hashlib.sha256() for arm in arms}
    def audit_question(row, arm):
        question = row["question"]
        prompt, target = question_prompt(tokenizer, question["question"], arm=arm), target_text(question, arm=arm)
        encoded = encode_target(tokenizer, prompt, target, arm=arm)
        if reference is not None:
            readout, text, _ = reference
            if prompt != readout.question_prompt(tokenizer, question["question"], arm=arm) or target != text.target_text(question, arm=arm):
                raise ValueError("QA prompt/target differs from frozen formatting")
            original = readout.encode_target(tokenizer, prompt, target, arm=arm)
            for key in ("prompt_ids", "target_ids", "loss_denominator"):
                if encoded[key] != original[key]:
                    raise ValueError("QA token IDs or complete denominator differ from frozen formatting")
            world_id = row["world_id"]
            if world_id not in checked_worlds:
                ids = tokenize_source_blocks(tokenizer, row["source_blocks"])
                if ids != text.tokenize_source_blocks(tokenizer, row["source_blocks"]):
                    raise ValueError("source token chunks differ from frozen formatting")
                source_token_digest.update(canonical([world_id, ids]).encode())
                checked_worlds.add(world_id)
            pair = (world_id, row["question_id"])
            if pair not in checked_questions[arm]:
                token_digests[arm].update(canonical([pair, encoded["prompt_ids"], encoded["target_ids"]]).encode())
                checked_questions[arm].add(pair)
        return len(encoded["target_ids"])
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError("export requires a new output directory")
    manifest_path = _bound(config["inputs_manifest"], config.get("inputs_manifest_sha256"), "QA manifest")
    manifest = _read(manifest_path)
    slim = manifest.get("schema") == "v75_frozen_slim_inputs_v1"
    if (manifest.get("seed") != 17 or manifest.get("generation_complete") is not True
            or (slim and (manifest.get("data_role") != "derived_training_inputs" or manifest.get("status") != "complete"))
            or (not slim and (manifest.get("schema") != "v7_frozen_curriculum_inputs_v2"
                or manifest.get("questions_per_update") != 4 or manifest.get("data_role") != "formal_training"))):
        raise ValueError("formal frozen four-question input manifest required")
    sources = {"inputs_manifest": manifest_path}
    for name in ("dataset", "curriculum", "schedule", "validation_plan"):
        spec = manifest["source_files"][name]
        sources[name] = _bound(config.get(name, spec["path"]), spec.get("sha256"), name)
    qa, plan = _read(sources["schedule"]), _read(sources["validation_plan"])
    if qa.get("schema") != ("v75_slim_qa_schedule_v1" if slim else "v7_curriculum_schedule_v2") or qa.get("seed") != 17:
        raise ValueError("frozen QA schedule schema differs")
    dataset_sha = manifest["source_files"]["dataset"]["sha256"]
    if qa.get("dataset_sha256") != dataset_sha:
        raise ValueError("QA schedule dataset identity differs")
    if (plan.get("schema") != "v7_fixed_validation_plan_v2" or plan.get("split") != "val"
            or plan.get("dataset_sha256") != dataset_sha
            or plan.get("counts") != {"occurrences": 320, "by_kind": {"memory": 208, "common": 56, "absent": 56}}):
        raise ValueError("original frozen VAL320 plan required")
    plan_content = dict(plan)
    if plan_content.pop("plan_sha256", None) != canonical(plan_content):
        raise ValueError("VAL plan self hash differs")
    entries = qa.get("entries")
    if not isinstance(entries, list) or not entries or any(e.get("step") != i for i, e in enumerate(entries, 1)):
        raise ValueError("QA schedule step order differs")
    qa_entries = entries
    component_worlds = []
    simple_world_ids = set()
    if slim:
        _self_hash(manifest)
        if canonical(qa) != manifest.get("schedule_sha256") or plan.get("plan_sha256") != manifest.get("validation_plan_sha256"):
            raise ValueError("slim schedule or unchanged VAL plan identity differs")
        for spec in manifest.get("components", []):
            name = spec["name"]
            sources["component:" + name] = _local_file(manifest_path.parent, spec["component"])
            component = _read(sources["component:" + name])
            if component.get("schema") != "v75_extra_train_component_v1" or component.get("kind") != "simple" or component.get("name") != name:
                raise ValueError("unsupported frozen component")
            for label, item in spec["source_files"].items():
                sources[f"component:{name}:{label}"] = _local_file(manifest_path.parent, item)
            provenance = component["provenance"]
            if (provenance.get("source_manifest_sha256") != spec["source_files"]["manifest.json"]["sha256"]
                    or provenance.get("train_sha256") != spec["source_files"]["train.jsonl"]["sha256"]
                    or provenance.get("raw_world_objects_changed") is not False
                    or provenance.get("validation_used_for_training") is not False
                    or provenance.get("test_opened") is not False):
                raise ValueError("component source provenance differs")
            for world in component["worlds"]:
                if world.get("split") != "train" or world["id"] in simple_world_ids:
                    raise ValueError("component worlds must be unique TRAIN records")
                simple_world_ids.add(world["id"])
                component_worlds.append(world)
            if list(_jsonl(sources[f"component:{name}:train.jsonl"])) != component["worlds"]:
                raise ValueError("component worlds differ from original frozen TRAIN objects")
    raw_path, raw_manifest = None, None
    if config.get("joint_inputs_manifest"):
        sources["joint_inputs_manifest"] = _bound(config["joint_inputs_manifest"],
            config.get("joint_inputs_manifest_sha256"), "joint manifest")
        joint = _read(sources["joint_inputs_manifest"])
        _self_hash(joint)
        if (joint.get("schema") != "v7_joint_qa_raw_inputs_v1" or joint.get("seed") != 17
                or joint.get("status") != "complete" or joint["qa_schedule"]["sha256"] != file_sha256(sources["schedule"])):
            raise ValueError("joint manifest differs from frozen QA")
        sources["joint_schedule"] = _local_file(sources["joint_inputs_manifest"].parent, joint["files"]["joint_schedule.json"])
        stream = _read(sources["joint_schedule"])
        if stream.get("schema") != "v7_joint_qa_raw_schedule_v1" or stream.get("seed") != 17:
            raise ValueError("joint schedule schema differs")
        entries = stream["entries"]
        if any(e.get("step") != i for i, e in enumerate(entries, 1)):
            raise ValueError("joint schedule step order differs")
        joint_qa = [e for e in entries if e.get("update_kind") == "qa"]
        if len(joint_qa) != len(qa_entries):
            raise ValueError("joint QA subsequence length differs")
        for index, (entry, original) in enumerate(zip(joint_qa, qa_entries), 1):
            if (entry.get("qa_step") != index or entry.get("qa_entry_sha256") != canonical(original)
                    or entry.get("questions") != original.get("questions")):
                raise ValueError("joint QA subsequence changed content or order")
        sources["raw_inputs_manifest"] = _bound(config.get("raw_inputs_manifest", joint["raw_manifest"]["path"]),
            joint["raw_manifest"]["sha256"], "raw manifest")
        raw_manifest = _read(sources["raw_inputs_manifest"])
        _self_hash(raw_manifest)
        if (raw_manifest.get("schema") != "v7_raw_lm_inputs_v1" or raw_manifest.get("status") != "complete"
                or raw_manifest.get("seed") != 17 or raw_manifest.get("prediction_block_tokens") != 512
                or raw_manifest.get("prefix_tokens") != 128
                or raw_manifest.get("actual_source_write_chunk_tokens") != 128
                or raw_manifest.get("formal_tokenizer_verified") is not True
                or raw_manifest.get("tokenizer_identity") != joint.get("raw_tokenizer_identity")):
            raise ValueError("raw source/tokenizer/predict-before-write contract differs")
        raw_path = _local_file(sources["raw_inputs_manifest"].parent, raw_manifest["files"]["train.jsonl"])
        sources["raw_train"] = raw_path
    tokenizer_files, tokenizer_identity = {}, None
    if tokenizer_path is not None:
        if tokenizer is None:
            raise ValueError("tokenizer_path requires an actual tokenizer")
        tokenizer_identity = verify_export_tokenizer(tokenizer, tokenizer_path, config, raw_manifest)
        tokenizer_files = tokenizer_identity["files_sha256"]
        sources["tokenizer_verification"] = Path(config["tokenizer_verification"]).resolve()
    if type(start_step) is not int or not 1 <= start_step <= len(entries):
        raise ValueError("start_step is outside the frozen schedule")
    updates = len(entries) - start_step + 1 if updates is None else updates
    if type(updates) is not int or updates < 1 or start_step + updates - 1 > len(entries):
        raise ValueError("requested slice is outside the frozen schedule")
    selected = entries[start_step - 1:start_step - 1 + updates]
    world_ids = {r["world_id"] for e in selected if e.get("update_kind", "qa") == "qa" for r in e["questions"]}
    world_ids.update(item["world_id"] for item in plan["items"])
    episode_ids = {key for e in selected if e.get("update_kind") == "raw_lm" for key in e["episode_ids"]}
    out.mkdir(parents=True)
    table = write_indexed_jsonl(out / "worlds.jsonl", (w for w in chain(_jsonl(sources["dataset"]), component_worlds) if w.get("id") in world_ids))
    worlds = WorldStore(table["path"])
    if set(worlds.entries) != world_ids:
        raise ValueError("selected world not found in frozen dataset")
    raw_table, episodes = None, None
    if episode_ids:
        if raw_path is None:
            raise ValueError("raw schedule entries require frozen original episodes")
        raw_table = write_indexed_jsonl(out / "episodes.jsonl", (e for e in _jsonl(raw_path) if e.get("id") in episode_ids))
        episodes = EpisodeStore(raw_table["path"])
        if set(episodes.entries) != episode_ids:
            raise ValueError("selected raw episode not found")
    counts, batch_counts, content = Counter(), Counter(), hashlib.sha256()
    validation, val_counts = [], Counter()
    for item in plan["items"]:
        world = worlds[item["world_id"]]
        if world["split"] != "val" or world.get("metadata", {}).get("evaluation_role") != "checkpoint_selection":
            raise ValueError("VAL plan references a non-selection world")
        record = {**item, "split": "val", "kind": "qa"}
        row = next(resolve_questions(record, worlds))
        if canonical(world) != item["world_sha256"] or canonical(row["question"]) != item["question_sha256"]:
            raise ValueError("VAL occurrence world/question identity differs")
        val_counts[row["question"]["kind"]] += 1
        annotation = build_controlled_probe(row, world, tokenizer=tokenizer)
        record.update(annotation)
        record["probes_by_arm"] = {arm: annotation["probes"] if arm == "R" else [] for arm in arms}
        record["probe_metadata_by_arm"] = {arm: annotation["probe_metadata"] if arm == "R" else {
            "kind": "bare_answer_first_token", "recall_probe_applicable": False,
            "reason": "X has no Recall continuation; use its answer-first prediction position"} for arm in arms}
        record["tags"] = list(dict.fromkeys([item["stratum"], row["family"], row["question"]["kind"], *annotation["tags"]]))
        if row["question"].get("memory_role") == "retain" and "retain" not in record["tags"]:
            record["tags"].append("retain")
        if row["family"] in ("babi_qa1", "babi_qa2") and "babi" not in record["tags"]:
            record["tags"].append("babi")
        if tokenizer is not None:
            record["target_tokens_by_arm"] = {arm: audit_question(row, arm) for arm in arms}
        validation.append(record)
    if len(validation) != 320 or dict(val_counts) != plan["counts"]["by_kind"]:
        raise ValueError("VAL320 counts differ from references")
    if set(plan["strata"]) != {v["stratum"] for v in validation}:
        raise ValueError("VAL strata differ")
    def converted():
        for ordinal, entry in enumerate(selected, 1):
            kind = entry.get("update_kind", "qa")
            row = {"id": f"frozen-step-{entry['step']:06d}", "split": "train",
                   "original_schedule_step": entry["step"], "original_entry_sha256": canonical(entry)}
            if kind == "qa":
                resolved, batch = _qa_batch(entry["questions"], worlds,
                    allow_simple=all(ref["world_id"] in simple_world_ids for ref in entry["questions"]))
                row.update(kind="qa", questions=entry["questions"], batch_kind=batch)
                counts["qa"] += 1
                counts["question_exposures"] += 4
                batch_counts[batch] += 1
                for question in resolved:
                    content.update(canonical({"world_id": question["world_id"],
                        "question": question["question"], "blocks": question["source_blocks"]}).encode())
                if tokenizer is not None:
                    row["target_tokens_by_arm"] = {arm: sum(audit_question(q, arm) for q in resolved) for arm in arms}
            elif kind == "raw_lm":
                if entry.get("questions") or not entry.get("episode_ids"):
                    raise ValueError("raw update must contain only episode references")
                row.update(kind="raw", episode_ids=entry["episode_ids"],
                    loss_weight=entry["raw_loss_weight"], prediction_block_tokens=512, prefix_tokens=128)
                if len(set(entry["episode_ids"])) != len(entry["episode_ids"]):
                    raise ValueError("raw update repeats an episode")
                for identity in entry["episode_ids"]:
                    episode = episodes[identity]
                    if episode.get("split") != "train":
                        raise ValueError("raw schedule references non-TRAIN data")
                    for article in episode["articles"]:
                        ids = article["token_ids"]
                        if any(type(token) is not int or token < 0 for token in ids):
                            raise ValueError("invalid original raw IDs")
                        if article.get("token_ids_sha256", canonical(ids)) != canonical(ids):
                            raise ValueError("raw token hash differs")
                    content.update(canonical(episode).encode())
                counts["raw"] += 1
            else:
                raise ValueError("unknown frozen update kind")
            yield row
    schedule = write_indexed_jsonl(out / "schedule.jsonl", converted())
    val = write_indexed_jsonl(out / "val.jsonl", validation)
    _new_json(out / "val_plan.json", plan)
    result = {"schema": "bucket_delta_frozen_export_v1", "seed": 17, "resampled": False,
        "readout_arms": list(arms),
        "original_steps": [start_step, start_step + updates - 1], "updates": updates,
        "counts": dict(counts), "batch_counts": dict(batch_counts), "validation_counts": plan["counts"],
        "ordered_selected_content_sha256": content.hexdigest(),
        "token_contract": {"raw_ids": "preserved original integer arrays; no re-tokenization",
            "qa": "raw blocks/question objects unchanged; shared line-boundary rendering and joint prompt/target tokenization",
            "R": "Recall supports when required, then Answer: short answer; supervise complete continuation plus EOS",
            "X": "bare canonical short answer only; no Recall or Answer marker; supervise complete answer plus EOS",
            "loss_denominator": "each arm sums its own full target token counts across the same ordered four-question update; raw counts shared",
            "qa_target_counts_computed": tokenizer is not None},
        "reference_token_audit": {"enabled": reference is not None, "worlds": len(checked_worlds),
            "questions": len(set().union(*checked_questions.values())),
            "questions_by_arm": {arm: len(values) for arm, values in checked_questions.items()},
            "source_tokens_sha256": source_token_digest.hexdigest() if reference else None,
            "tokens_sha256_by_arm": {arm: value.hexdigest() if reference else None for arm, value in token_digests.items()},
            "formatter_sha256": reference[2] if reference else {},
            "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None), "tokenizer_files_sha256": tokenizer_files},
        "tokenizer_binding": tokenizer_identity,
        "inputs": {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in sources.items()},
        "worlds": table, "episodes": raw_table, "schedule": schedule, "validation": val,
        "val_plan_sha256": file_sha256(out / "val_plan.json"),
        "config_paths": {"worlds": table["path"], "worlds_index": table["index_path"], "schedule": schedule["path"],
            "scoring_plan": str(out / "val_plan.json"),
            **({"episodes": raw_table["path"], "episodes_index": raw_table["index_path"]} if raw_table else {})},
        "test_accessed_for_evaluation": False, "model_loaded": False}
    result["config_paths_by_arm"] = {arm: {**result["config_paths"], "readout_arm": arm} for arm in arms}
    _new_json(out / "export_manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-step", type=int, default=1)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--tokenizer", help="optional local frozen tokenizer; never downloads weights")
    parser.add_argument("--reference-source", help="frozen source root for pure-formatting token parity audit")
    parser.add_argument("--readout-arms", nargs="+", choices=("R", "X"), default=["R", "X"],
                        help="arm-specific prompt/target audits over one shared frozen course (default R X)")
    args = parser.parse_args(argv)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    result = export_frozen_inputs(_read(args.config), args.output, start_step=args.start_step,
                                 updates=args.updates, tokenizer=tokenizer, reference_source=args.reference_source,
                                 tokenizer_path=args.tokenizer, arms=args.readout_arms)
    print(json.dumps({key: result[key] for key in ("updates", "counts", "validation_counts", "config_paths")}))


if __name__ == "__main__":
    main()

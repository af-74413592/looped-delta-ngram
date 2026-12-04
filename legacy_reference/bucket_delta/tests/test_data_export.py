import hashlib
import json
from pathlib import Path

import pytest

from bucket_delta import data
from bucket_delta.data import WorldStore, EpisodeStore, resolve_questions, resolve_episodes, write_indexed_jsonl
from bucket_delta.export_curriculum import canonical, export_frozen_inputs, legacy_tokenizer_identity, verify_export_tokenizer


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return {"path": str(path), "file": path.name, "sha256": data.file_sha256(path), "bytes": path.stat().st_size}


def question(identifier, kind="memory"):
    return {"id": identifier, "question": "Where is Ada?", "kind": kind,
            "answer": "unknown" if kind == "absent" else "Rome", "answer_aliases": ["Roma", "Rome"],
            "needs_recall": kind == "memory", "recall": ["Ada lives in Rome."] if kind == "memory" else [],
            "fact_identity": "fact:" + identifier}


def world(identifier, questions, split="train"):
    return {"id": identifier, "split": split, "family": "controlled_relation_time", "difficulty": 3,
            "blocks": ["Ada lives in Rome."], "questions": questions,
            "metadata": {"evaluation_role": "training" if split == "train" else "checkpoint_selection"}}


def fixture(tmp_path, *, slim=False):
    root = tmp_path / "frozen"
    root.mkdir()
    train = [world("train0", [question("m0"), question("a0", "absent"), question("c0", "common")])]
    train += [world(f"train{i}", [question(f"m{i}")]) for i in range(1, 4)]
    val = [world(f"val{i}", [question(f"v{i}", kind)], "val") for i, kind in enumerate(
        ["memory"] * 208 + ["common"] * 56 + ["absent"] * 56)]
    dataset = root / "worlds.jsonl"
    dataset.write_text("".join(json.dumps(w) + "\n" for w in train + val), encoding="utf-8")
    dataset_sha = data.file_sha256(dataset)
    refs = [{"world_id": "train0", "question_id": "m0"}, {"world_id": "train0", "question_id": "a0"},
            {"world_id": "train0", "question_id": "c0"}, {"world_id": "train1", "question_id": "m1"}]
    entries = [{"step": 1, "questions": refs}, {"step": 2,
        "questions": [{"world_id": f"train{i}", "question_id": f"m{i}"} for i in range(4)]}]
    qa = {"schema": "v75_slim_qa_schedule_v1" if slim else "v7_curriculum_schedule_v2", "seed": 17,
          "dataset_sha256": dataset_sha, "entries": entries}
    items = [{"id": f"occurrence-{i}", "world_id": w["id"], "question_id": w["questions"][0]["id"],
              "world_sha256": canonical(w), "question_sha256": canonical(w["questions"][0]),
              "stratum": w["family"] + "/" + w["questions"][0]["kind"]} for i, w in enumerate(val)]
    plan = {"schema": "v7_fixed_validation_plan_v2", "split": "val", "dataset_sha256": dataset_sha,
            "items": items, "counts": {"occurrences": 320, "by_kind": {"memory": 208, "common": 56, "absent": 56}},
            "strata": sorted({i["stratum"] for i in items})}
    plan["plan_sha256"] = canonical(plan)
    source_files = {"dataset": {"path": str(dataset), "sha256": dataset_sha},
                    "curriculum": write(root / "curriculum.json", {}),
                    "schedule": write(root / "schedule.json", qa),
                    "validation_plan": write(root / "plan.json", plan)}
    manifest = {"schema": "v75_frozen_slim_inputs_v1" if slim else "v7_frozen_curriculum_inputs_v2",
                "seed": 17, "questions_per_update": 4, "generation_complete": True,
                "data_role": "derived_training_inputs" if slim else "formal_training", "status": "complete",
                "source_files": source_files, "schedule_sha256": canonical(qa),
                "validation_plan_sha256": plan["plan_sha256"], "components": []}
    if slim:
        manifest["content_sha256"] = canonical(manifest)
    spec = write(root / "inputs_manifest.json", manifest)
    config = {key: value["path"] for key, value in source_files.items()}
    config.update(inputs_manifest=spec["path"], inputs_manifest_sha256=spec["sha256"])
    episode = {"id": "episode1", "kind": "document", "split": "train",
               "articles": [{"id": "a1", "token_ids": list(range(2048))}]}
    train_raw = root / "train.jsonl"
    train_raw.write_text(json.dumps(episode) + "\n", encoding="utf-8")
    raw = {"schema": "v7_raw_lm_inputs_v1", "seed": 17, "status": "complete",
           "prediction_block_tokens": 512, "prefix_tokens": 128, "actual_source_write_chunk_tokens": 128,
           "formal_tokenizer_verified": True, "tokenizer_identity": "fixture-tokenizer", "files": {
               "train.jsonl": {"file": "train.jsonl", "sha256": data.file_sha256(train_raw), "bytes": train_raw.stat().st_size}}}
    raw["content_sha256"] = canonical(raw)
    raw_spec = write(root / "raw_manifest.json", raw)
    joint_entries = [{**entries[0], "qa_step": 1, "qa_entry_sha256": canonical(entries[0]), "update_kind": "qa"},
        {"step": 2, "update_kind": "raw_lm", "episode_ids": ["episode1"], "questions": [], "raw_loss_weight": 1.0},
        {**entries[1], "step": 3, "qa_step": 2, "qa_entry_sha256": canonical(entries[1]), "update_kind": "qa"}]
    joint_spec = write(root / "joint_schedule.json", {"schema": "v7_joint_qa_raw_schedule_v1", "seed": 17, "entries": joint_entries})
    joint = {"schema": "v7_joint_qa_raw_inputs_v1", "seed": 17, "status": "complete", "raw_tokenizer_identity": "fixture-tokenizer",
             "qa_schedule": source_files["schedule"], "raw_manifest": raw_spec, "files": {"joint_schedule.json": joint_spec}}
    joint["content_sha256"] = canonical(joint)
    joint_spec = write(root / "joint_manifest.json", joint)
    config.update(joint_inputs_manifest=joint_spec["path"], joint_inputs_manifest_sha256=joint_spec["sha256"], raw_inputs_manifest=raw_spec["path"])
    return config, train, val, episode


def test_store_sidecar_avoids_decoding_worlds_at_startup_and_detects_tampering(tmp_path, monkeypatch):
    path = tmp_path / "worlds.jsonl"
    write_indexed_jsonl(path, [world("a", [question("a")]), world("b", [question("b")])])
    calls, original = [], json.loads
    def tracked(text, *a, **kw):
        calls.append(len(text))
        return original(text, *a, **kw)
    monkeypatch.setattr(data.json, "loads", tracked)
    store = WorldStore(path)
    assert len(calls) == 1  # Only the compact index, no world rows.
    assert store["b"]["questions"][0]["id"] == "b"
    assert len(calls) == 2
    path.write_bytes(path.read_bytes().replace(b"Rome", b"Milan", 1))
    with pytest.raises(ValueError, match="changed"):
        store["a"]


def test_lazy_resolution_order_split_aliases_and_no_ambiguous_override(tmp_path):
    write_indexed_jsonl(tmp_path / "worlds.jsonl", [world("w", [question("m"), question("a", "absent")])])
    store = WorldStore(tmp_path / "worlds.jsonl")
    record = {"id": "step", "split": "train", "questions": [
        {"world_id": "w", "question_id": "a"}, {"world_id": "w", "question_id": "m"}]}
    rows = list(resolve_questions(record, store))
    assert [r["question"]["id"] for r in rows] == ["a", "m"]
    assert rows[0]["question"]["answer_aliases"] == ["Roma", "Rome"]
    with pytest.raises(ValueError, match="split"):
        list(resolve_questions({**record, "split": "val"}, store))
    with pytest.raises(ValueError, match="override|overriding"):
        list(resolve_questions({**record, "questions": [{"world_id": "w", "question_id": "m", "question": question("fake")}]}, store))


@pytest.mark.parametrize("slim", [False, True])
def test_export_preserves_every_batch_reference_world_question_raw_id_and_val_occurrence(tmp_path, slim):
    config, train, val, episode = fixture(tmp_path, slim=slim)
    result = export_frozen_inputs(config, tmp_path / "out")
    schedule = [json.loads(line) for line in Path(result["schedule"]["path"]).read_text().splitlines()]
    assert [r["kind"] for r in schedule] == ["qa", "raw", "qa"]
    assert [r["original_schedule_step"] for r in schedule] == [1, 2, 3]
    assert result["counts"] == {"qa": 2, "question_exposures": 8, "raw": 1}
    assert result["batch_counts"] == {"2M1C1A": 1, "memory4": 1}
    worlds = WorldStore(result["worlds"]["path"])
    assert all(worlds[w["id"]] == w for w in train + val)
    assert [r["question"]["id"] for r in resolve_questions(schedule[0], worlds)] == ["m0", "a0", "c0", "m1"]
    episodes = EpisodeStore(result["episodes"]["path"])
    resolved = list(resolve_episodes(schedule[1], episodes))
    assert resolved[0]["episode"] == episode
    assert resolved[0]["prediction_block_tokens"] == 512 and resolved[0]["loss_weight"] == 1
    validation = [json.loads(line) for line in Path(result["validation"]["path"]).read_text().splitlines()]
    assert len(validation) == 320
    assert len(validation[0]["probes"]) == 1
    assert "support_write_index" not in validation[0]["probes"][0]
    assert result["config_paths"]["scoring_plan"].endswith("val_plan.json")
    assert "source_blocks" not in json.dumps(schedule)
    with pytest.raises(FileExistsError):
        export_frozen_inputs(config, tmp_path / "out")


def test_export_contiguous_slice_and_manifest_tampering_rejected(tmp_path):
    config, _, _, _ = fixture(tmp_path)
    result = export_frozen_inputs(config, tmp_path / "slice", start_step=2, updates=1)
    assert result["counts"] == {"raw": 1} and result["original_steps"] == [2, 2]
    Path(config["schedule"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        export_frozen_inputs(config, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_export_rejects_tokenizer_different_from_frozen_raw_identity_before_output(tmp_path):
    from bucket_delta.audit import CharacterTokenizer
    config, _, _, _ = fixture(tmp_path)
    tokenizer_dir = tmp_path / "wrong_tokenizer"
    tokenizer_dir.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        (tokenizer_dir / name).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer differs"):
        export_frozen_inputs(config, tmp_path / "wrong", tokenizer=CharacterTokenizer(), tokenizer_path=tokenizer_dir)
    assert not (tmp_path / "wrong").exists()


def tokenizer_fixture(tmp_path):
    class Backend:
        def to_str(self):
            return json.dumps({"model": {"type": "WordLevel", "vocab": {"a": 0, "字": 1}}})
    class Tokenizer:
        backend_tokenizer = Backend()
        pad_token_id, eos_token_id, bos_token_id = 0, 2, None
        def get_vocab(self):
            return {"a": 0, "字": 1}
    tokenizer = Tokenizer()
    root = tmp_path / "tokenizer"
    root.mkdir()
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        (root / name).write_text(name + " fixture bytes", encoding="utf-8")
        digest = data.file_sha256(root / name)
        files[name] = {"equal": True, "reference_sha256": digest, "candidate_sha256": digest}
    receipt = tmp_path / "tokenizer_verification.json"
    write(receipt, {"status": "passed", "all_files_identical": True, "files": files})
    config = {"tokenizer_verification": str(receipt)}
    raw = {"tokenizer_file": {"sha256": files["tokenizer.json"]["candidate_sha256"]},
           "tokenizer_identity": legacy_tokenizer_identity(tokenizer)["fingerprint"]}
    return tokenizer, root, config, raw


def test_raw_semantic_identity_uses_original_ascii_receipt_and_distinct_file_gate(tmp_path):
    tokenizer, path, config, raw = tokenizer_fixture(tmp_path)
    h = lambda value: hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    receipt = {"class": type(tokenizer).__name__, "vocab_sha256": h(tokenizer.get_vocab()),
               "pipeline_sha256": h(json.loads(tokenizer.backend_tokenizer.to_str())),
               "special_tokens": {key: getattr(tokenizer, key, None) for key in ("pad_token_id", "eos_token_id", "bos_token_id")}}
    result = verify_export_tokenizer(tokenizer, path, config, raw)
    assert result["identity"] == receipt
    assert result["fingerprint"] == "sha256:" + h(receipt) == raw["tokenizer_identity"]
    assert result["fingerprint"] != "sha256:" + raw["tokenizer_file"]["sha256"]


def test_loaded_tokenizer_identity_change_rejected_despite_identical_files(tmp_path):
    tokenizer, path, config, raw = tokenizer_fixture(tmp_path)
    tokenizer.eos_token_id += 1
    with pytest.raises(ValueError, match="semantic identity"):
        verify_export_tokenizer(tokenizer, path, config, raw)


def test_tokenizer_file_change_rejected_despite_same_semantic_identity(tmp_path):
    tokenizer, path, config, raw = tokenizer_fixture(tmp_path)
    (path / "tokenizer.json").write_text("different bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="file bytes"):
        verify_export_tokenizer(tokenizer, path, config, raw)


def test_byte_verification_receipt_is_checked_beyond_tokenizer_json(tmp_path):
    tokenizer, path, config, raw = tokenizer_fixture(tmp_path)
    (path / "tokenizer_config.json").write_text("different template", encoding="utf-8")
    with pytest.raises(ValueError, match="byte-verification receipt"):
        verify_export_tokenizer(tokenizer, path, config, raw)


def qwen_receipt_fixture(tmp_path):
    source = {"model": {"vocab": {"a": 0}}, "decoder": {"type": "ByteLevel", "add_prefix_space": False,
        "trim_offsets": False, "use_regex": False}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split"}, {"type": "ByteLevel", "trim_offsets": False, "add_prefix_space": False, "use_regex": False}]}}
    class Backend:
        def __init__(self):
            self.payload = json.loads(json.dumps(source))
        def to_str(self):
            return json.dumps(self.payload)
    tokenizer = type("Qwen2TokenizerFast", (), {"get_vocab": lambda self: {"a": 0},
        "backend_tokenizer": Backend(), "pad_token_id": 0, "eos_token_id": 2, "bos_token_id": None})()
    root = tmp_path / "qwen"
    root.mkdir()
    files = {}
    for name, value in {"tokenizer.json": source, "tokenizer_config.json": {"tokenizer_class": "Qwen2Tokenizer"},
                        "vocab.json": {"a": 0}, "merges.txt": []}.items():
        write(root / name, value)
        digest = data.file_sha256(root / name)
        files[name] = {"equal": True, "reference_sha256": digest, "candidate_sha256": digest}
    receipt = tmp_path / "qwen_verification.json"
    write(receipt, {"status": "passed", "all_files_identical": True, "files": files})
    config = {"tokenizer_verification": str(receipt)}
    old = json.loads(json.dumps(source))
    old["decoder"].update(add_prefix_space=True, trim_offsets=True, use_regex=True)
    old["pre_tokenizer"]["pretokenizers"][1]["trim_offsets"] = True
    h = lambda value: hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    historic = {"class": "Qwen2Tokenizer", "vocab_sha256": h({"a": 0}), "pipeline_sha256": h(old),
                "special_tokens": {"pad_token_id": 0, "eos_token_id": 2, "bos_token_id": None}}
    raw = {"tokenizer_file": {"sha256": files["tokenizer.json"]["candidate_sha256"]},
           "tokenizer_identity": "sha256:" + h(historic)}
    return tokenizer, root, config, raw


def test_narrow_qwen_receipt_migration_preserves_actual_and_historical_evidence(tmp_path):
    tokenizer, root, config, raw = qwen_receipt_fixture(tmp_path)
    result = verify_export_tokenizer(tokenizer, root, config, raw)
    binding = result["raw_binding"]
    assert binding["mode"] == "byte_bound_qwen_457_to_55_receipt"
    assert binding["current_backend_equals_complete_frozen_file"] is True
    assert binding["actual"]["fingerprint"] == result["fingerprint"] != raw["tokenizer_identity"]
    assert binding["historical"]["fingerprint"] == raw["tokenizer_identity"]
    assert len(binding["observed_historical_backend_differences"]) == 4
    assert json.loads(tokenizer.backend_tokenizer.to_str()) == json.loads((root / "tokenizer.json").read_text())


def test_qwen_receipt_migration_rejects_extra_backend_change(tmp_path):
    tokenizer, root, config, raw = qwen_receipt_fixture(tmp_path)
    tokenizer.backend_tokenizer.payload["extra_field"] = True
    with pytest.raises(ValueError, match="complete backend"):
        verify_export_tokenizer(tokenizer, root, config, raw)


def test_qwen_receipt_migration_rejects_special_id_change(tmp_path):
    tokenizer, root, config, raw = qwen_receipt_fixture(tmp_path)
    tokenizer.eos_token_id = 9
    with pytest.raises(ValueError, match="historical raw semantic identity"):
        verify_export_tokenizer(tokenizer, root, config, raw)


def test_qwen_receipt_migration_rejects_any_other_wrapper_class(tmp_path):
    tokenizer, root, config, raw = qwen_receipt_fixture(tmp_path)
    tokenizer.__class__ = type("DifferentFastWrapper", (tokenizer.__class__,), {})
    with pytest.raises(ValueError, match="semantic identity"):
        verify_export_tokenizer(tokenizer, root, config, raw)


def test_export_real_frozen_format_helpers_have_identical_tokens(tmp_path):
    from bucket_delta.audit import CharacterTokenizer
    reference = Path(__file__).resolve().parents[2] / "tmp/v85_prepare_20261116/source"
    if not reference.exists():
        pytest.skip("historical formatting fixture is local to this workspace")
    config, _, _, _ = fixture(tmp_path)
    result = export_frozen_inputs(config, tmp_path / "parity", tokenizer=CharacterTokenizer(), reference_source=reference)
    assert result["reference_token_audit"]["questions"] == 326
    assert result["reference_token_audit"]["questions_by_arm"] == {"R": 326, "X": 326}
    assert result["reference_token_audit"]["worlds"] == 324
    assert len(result["reference_token_audit"]["formatter_sha256"]) == 4
    assert result["token_contract"]["qa_target_counts_computed"]
    assert result["readout_arms"] == ["R", "X"]
    paths_r, paths_x = result["config_paths_by_arm"]["R"], result["config_paths_by_arm"]["X"]
    assert {k: v for k, v in paths_r.items() if k != "readout_arm"} == {k: v for k, v in paths_x.items() if k != "readout_arm"}
    rows = [json.loads(line) for line in Path(result["schedule"]["path"]).read_text().splitlines()]
    for row in rows:
        if row["kind"] == "qa":
            assert row["target_tokens_by_arm"]["R"] > row["target_tokens_by_arm"]["X"]
            assert "target_tokens" not in row
        else:
            assert "target_tokens_by_arm" not in row
    val = json.loads(Path(result["validation"]["path"]).read_text().splitlines()[0])
    assert val["probes_by_arm"]["R"] == val["probes"] and val["probes_by_arm"]["X"] == []


def test_slim_preserves_simple_component_3m1a_and_memory4_without_relabeling(tmp_path):
    config, _, _, _ = fixture(tmp_path, slim=True)
    root = Path(config["inputs_manifest"]).parent
    directory = root / "components" / "simple"
    directory.mkdir(parents=True)
    worlds = [world(f"simple{i}", [question(f"sq{i}", "absent" if i == 4 else "memory")]) for i in range(5)]
    for w in worlds:
        w["questions"][0].pop("fact_identity")  # Historical simple data has no fact IDs.
    path = directory / "train.jsonl"
    path.write_text("".join(json.dumps(w) + "\n" for w in worlds), encoding="utf-8")
    source_spec = {"file": "components/simple/train.jsonl", "bytes": path.stat().st_size, "sha256": data.file_sha256(path)}
    manifest_spec = write(directory / "manifest.json", {"frozen": True})
    manifest_spec["file"] = "components/simple/manifest.json"
    component = {"schema": "v75_extra_train_component_v1", "kind": "simple", "name": "simple", "worlds": worlds,
                 "provenance": {"source_manifest_sha256": manifest_spec["sha256"], "train_sha256": source_spec["sha256"],
                                "raw_world_objects_changed": False, "validation_used_for_training": False, "test_opened": False}}
    component_spec = write(root / "components" / "simple.json", component)
    component_spec["file"] = "components/simple.json"
    qa = json.loads(Path(config["schedule"]).read_text())
    refs = lambda order: [{"world_id": f"simple{i}", "question_id": f"sq{i}"} for i in order]
    qa["entries"][0]["questions"] = refs([4, 1, 0, 2])
    qa["entries"][1]["questions"] = refs([0, 1, 2, 3])
    qa_spec = write(Path(config["schedule"]), qa)
    manifest = json.loads(Path(config["inputs_manifest"]).read_text())
    manifest["source_files"]["schedule"] = qa_spec
    manifest["schedule_sha256"] = canonical(qa)
    manifest["components"] = [{"name": "simple", "component": component_spec,
                              "source_files": {"train.jsonl": source_spec, "manifest.json": manifest_spec}}]
    manifest.pop("content_sha256")
    manifest["content_sha256"] = canonical(manifest)
    config["inputs_manifest_sha256"] = write(Path(config["inputs_manifest"]), manifest)["sha256"]
    joint = json.loads((root / "joint_schedule.json").read_text())
    for index, original in zip((0, 2), qa["entries"]):
        joint["entries"][index].update(questions=original["questions"], qa_entry_sha256=canonical(original))
    joint_spec = write(root / "joint_schedule.json", joint)
    joint_manifest = json.loads(Path(config["joint_inputs_manifest"]).read_text())
    joint_manifest.update(qa_schedule=qa_spec, files={"joint_schedule.json": joint_spec})
    joint_manifest.pop("content_sha256")
    joint_manifest["content_sha256"] = canonical(joint_manifest)
    config["joint_inputs_manifest_sha256"] = write(Path(config["joint_inputs_manifest"]), joint_manifest)["sha256"]
    result = export_frozen_inputs(config, tmp_path / "simple_out")
    assert result["batch_counts"] == {"simple_3m1a": 1, "memory4": 1}
    exported = WorldStore(result["worlds"]["path"])
    assert all(exported[w["id"]] == w for w in worlds)
    first = json.loads(Path(result["schedule"]["path"]).read_text().splitlines()[0])
    assert first["questions"] == refs([4, 1, 0, 2])

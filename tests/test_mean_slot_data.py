"""Model-free admission and immutable preparation of frozen curriculum inputs."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from looped_delta_ngram.compat import mean_slot_inputs as legacy
from looped_delta_ngram.qwen8b.mean_slot import data


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    return path


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf8")
    return path


def record(path, *, bound=False):
    return {("file" if bound else "path"): path.name if bound else str(path),
            "sha256": data.file_sha(path), "bytes": path.stat().st_size}


def seal(value):
    value = {key: item for key, item in value.items() if key != "content_sha256"}
    return {**value, "content_sha256": data.canonical(value)}


def world(identifier, split, family="babi_qa1", kind="memory", *, questions=1):
    return dict(id=identifier, split=split, group_id=identifier + "-group", family=family,
        difficulty=1, variant="base", blocks=[dict(text="A source fact.")],
        metadata=dict(evaluation_role="training" if split == "train" else "checkpoint_selection"),
        questions=[dict(id=identifier + ":" + str(i), question="Who?", answer="Ada", kind=kind,
            needs_recall=kind == "memory", recall=["Ada is here."], fact_identity=identifier + ":fact:" + str(i))
            for i in range(questions)])


def raw_episode(split):
    group = next("raw-group-" + str(i) for i in range(10000)
                 if legacy.source_group_split("raw-group-" + str(i)) == split
                 and (split != "val" or legacy.validation_role("raw-group-" + str(i)) == "checkpoint_selection"))
    document = split + "-document"
    ids = list(range(2048)) if split == "train" else list(range(1, 2049))
    return dict(schema=legacy.SCHEMAS["raw_episode"][0],
        id=legacy.raw_episode_identifier(document, 0, 2048), split=split, kind="document", group_id=group,
        source="books", articles=[dict(id=f"{document}:0:2048", token_ids=ids)],
        metadata=dict(contiguous_original_tokens=True, bridged_pool_gaps=False, source_group_split=split,
            source_only_selection=True, data_role="formal_training" if split == "train" else "raw_validation",
            evaluation_role="training" if split == "train" else "checkpoint_selection",
            protected_entities_absent=True, tokenizer_identity=legacy.TOKENIZER_IDENTITY),
        origin=dict(document_token_start=0, document_token_end=2048, document_id=document,
            original_document_tokens_sha256="a" * 64, original_source_group_id=group,
            source_file_sha256="b" * 64, final_document_group_id=group, window_tokens_sha256=data.canonical(ids)))


@pytest.fixture
def course(tmp_path, monkeypatch):
    monkeypatch.setattr(legacy, "COURSE", dict(updates=5, qa_updates=4, raw_updates=1,
        validation_questions=10, validation_strata=10))
    training_world = world("train-world", "train", questions=4)
    validation_worlds = [world("val-" + str(i), "val", *stratum.split("/"))
                         for i, stratum in enumerate(data.VALIDATION_STRATA)]
    worlds = [training_world, *validation_worlds]
    dataset = write_lines(tmp_path / "worlds.jsonl", worlds)
    entries = {}
    with dataset.open("rb") as stream:
        for item in worlds:
            offset = stream.tell()
            line = stream.readline()
            entries[item["id"]] = dict(offset=offset, bytes=len(line), sha256=hashlib.sha256(line).hexdigest(), split=item["split"])
    index = write_json(tmp_path / "worlds.jsonl.index.json", dict(schema=legacy.SCHEMAS["world_index"][0],
        file=dataset.name, bytes=dataset.stat().st_size, sha256=data.file_sha(dataset), entries=entries))
    monkeypatch.setattr(legacy, "EXPORTED_DATASET_SHA256", data.file_sha(dataset))
    monkeypatch.setattr(legacy, "WORLDS_INDEX_SHA256", data.file_sha(index))
    logical_dataset_sha = "c" * 64
    items = []
    for item in validation_worlds:
        question = item["questions"][0]
        items.append(dict(id=item["id"] + "::" + question["id"], world_id=item["id"], question_id=question["id"],
            world_sha256=data.canonical(item), question_sha256=data.canonical(question),
            stratum=item["family"] + "/" + question["kind"],
            **{key: item[key] for key in ("group_id", "family", "difficulty", "variant")}))
    counts = {kind: sum(w["questions"][0]["kind"] == kind for w in validation_worlds) for kind in ("memory", "absent", "common")}
    val = dict(schema=legacy.SCHEMAS["validation_plan"][1], split="val", seed=17,
        dataset_sha256=logical_dataset_sha, selection_uses_model_outputs=False, items=items,
        strata=list(data.VALIDATION_STRATA), counts=dict(occurrences=10, by_kind=counts))
    val["plan_sha256"] = data.canonical(val)
    val_path = write_json(tmp_path / "val_plan.json", val)
    curriculum = dict(schema=legacy.SCHEMAS["curriculum"][1], seed=17, schedule_mode="continuous_mix",
        questions_per_update=4, stages=[dict(name="continuous", updates=4, max_difficulty=7, warmup=False)])
    curriculum_path = write_json(tmp_path / "qa/curriculum.json", curriculum)
    refs = [dict(world_id=training_world["id"], question_id=q["id"]) for q in training_world["questions"]]
    qa = dict(schema=legacy.SCHEMAS["qa_schedule"][1], seed=17, schedule_mode="continuous_mix",
        shared_by_arms=True, dataset_sha256=logical_dataset_sha, curriculum=curriculum,
        entries=[dict(step=i, stage_index=0, stage="continuous", warmup=False, questions=refs) for i in range(1, 5)],
        updates=4, question_exposures=16, slimming={})
    qa_path = write_json(tmp_path / "qa/schedule.json", qa)
    binding = seal(dict(schema=legacy.SCHEMAS["qa_manifest"][1], status="complete", generation_complete=True,
        seed=17, data_role="derived_training_inputs", settings=dict(seed=17, long_fraction=0., mix_window=128),
        source_files={name: record(path) for name, path in dict(dataset=dataset, curriculum=curriculum_path,
            schedule=qa_path, validation_plan=val_path).items()}, dataset_sha256=logical_dataset_sha,
        schedule_sha256=data.canonical(qa), validation_plan_sha256=val["plan_sha256"], slimming={}))
    qa_manifest = write_json(tmp_path / "qa/inputs_manifest.json", binding)
    monkeypatch.setattr(legacy, "QA_MANIFEST_SHA256", data.file_sha(qa_manifest))
    raw = {split: [raw_episode(split)] for split in ("train", "val")}
    raw_paths = {split: write_lines(tmp_path / "raw" / (split + ".jsonl"), rows) for split, rows in raw.items()}
    raw_manifest_value = seal(dict(schema=legacy.SCHEMAS["raw_manifest"][1], status="complete", seed=17,
        episode_tokens=2048, prediction_block_tokens=512, prefix_tokens=128, actual_source_write_chunk_tokens=128,
        tokenizer_identity=legacy.TOKENIZER_IDENTITY, formal_tokenizer_verified=True,
        tokenizer_file=dict(sha256=legacy.TOKENIZER_FILE_SHA256), source_files={"books": dict(sha256="b" * 64)},
        files={split + ".jsonl": record(path, bound=True) for split, path in raw_paths.items()},
        counts={split: dict(episodes=1, groups=1, target_tokens_per_epoch=1536) for split in raw},
        training_objective="original continuation token mean"))
    raw_manifest = write_json(tmp_path / "raw/manifest.json", raw_manifest_value)
    schedule = data.joint_schedule(qa, raw["train"], schema=legacy.SCHEMAS["joint_schedule"][1])
    schedule_path = write_json(tmp_path / "joint/joint_schedule.json", schedule)
    joint_manifest_value = seal(dict(schema=legacy.SCHEMAS["joint_manifest"][1], seed=17, status="complete",
        qa_schedule=record(qa_path), raw_manifest=record(raw_manifest),
        files={"joint_schedule.json": record(schedule_path, bound=True)}, qa_per_raw=4, raw_loss_weight=1.,
        **{key: schedule[key] for key in ("updates", "qa_updates", "raw_updates", "question_exposures", "raw_target_token_exposures")}))
    joint_manifest = write_json(tmp_path / "joint/manifest.json", joint_manifest_value)
    monkeypatch.setattr(legacy, "JOINT_MANIFEST_SHA256", data.file_sha(joint_manifest))
    monkeypatch.setattr(legacy, "JOINT_SCHEDULE_SHA256", data.file_sha(schedule_path))
    artifact_dir = tmp_path / "artifacts"
    artifacts = {name: write_json(artifact_dir / (name + ".json"), {"name": name})
                 for name in ("model_manifest", "tokenizer_verification")}
    pool = artifact_dir / "pool_calibration.pt"
    pool.write_bytes(b"small frozen calibration placeholder")
    write_json(pool.with_suffix(".receipt.json"), dict(calibration_sha256=data.file_sha(pool)))
    artifacts["pool_calibration"] = pool
    artifacts["cap_calibration"] = write_json(artifact_dir / "cap_calibration.json", dict(status="complete", c_max=10., epsilon=.1))
    arrays = {}
    for name in ("pieces", "mapping", "keys1", "df1", "keys2", "df2", "keys3", "df3"):
        path = artifact_dir / (name + ".bin")
        path.write_bytes(name.encode())
        arrays[name] = record(path, bound=True)
    frequency = seal(dict(normalized_pieces=arrays["pieces"], token_id_to_piece_id=arrays["mapping"],
        orders={str(order): dict(keys=arrays["keys" + str(order)], df=arrays["df" + str(order)]) for order in (1, 2, 3)}))
    artifacts["frequencies"] = write_json(artifact_dir / "frequencies.json", frequency)
    monkeypatch.setattr(legacy, "ARTIFACTS", {name: data.file_sha(path) for name, path in artifacts.items()})
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Frozen QA and raw course.\n", encoding="utf8")
    monkeypatch.setattr(legacy, "PROTOCOL_SHA256", data.file_sha(protocol))
    config = dict(arm="R", model=tmp_path / "model", protocol=protocol, dataset=dataset, worlds_index=index,
        curriculum=curriculum_path, schedule=qa_path, validation_plan=val_path, inputs_manifest=qa_manifest,
        joint_inputs_manifest=joint_manifest, raw_inputs_manifest=raw_manifest, **artifacts)
    return dict(config=config, worlds=worlds, raw=raw, schedule=schedule, root=tmp_path)


def test_preparation_loads_full_inputs_and_is_immutable(course, monkeypatch):
    # No tokenizer or frozen-model factory may be called by data preparation.
    from looped_delta_ngram.qwen8b.mean_slot import factory
    monkeypatch.setattr(factory, "build_runner", lambda *_: pytest.fail("prepare loaded a model"))
    config, destination = course["config"], course["root"] / "run"
    worlds, manifest, schedule, val, raw, receipt = data.load_inputs(config)
    assert worlds == course["worlds"] and raw == course["raw"]
    assert [entry["update_kind"] for entry in schedule["entries"]] == ["qa"] * 4 + ["raw_lm"]
    assert schedule["entries"][-1]["episode_ids"] == [raw["train"][0]["id"]]
    assert manifest["dataset_sha256"] != manifest["exported_dataset_sha256"]
    assert receipt["joint_inputs"]["question_exposures"] == 16
    assert val["split"] == "val"
    prepared = data.prepare(config, destination)
    original = (destination / "prepared.json").read_bytes()
    assert data.prepare({**config, "val_every": 3, "checkpoint_every": 2,
                         "stop_after_step": 5, "resume": "ignored"}, destination) == prepared
    assert (destination / "prepared.json").read_bytes() == original
    with pytest.raises(ValueError, match="prepared"):
        data.prepare({**config, "arm": "X"}, destination)
    assert (destination / "prepared.json").read_bytes() == original


def test_optional_index_preserves_the_frozen_worlds(course):
    config = {key: value for key, value in course["config"].items() if key != "worlds_index"}
    result = data.load_inputs(config)
    assert result[0] == course["worlds"] and result[2] == course["schedule"] and result[4] == course["raw"]
    assert "worlds_index" not in result[5]["source_files"]


@pytest.mark.parametrize("change", [dict(seed=18), dict(arm="R", readout_arm="X"), dict(lr=.001),
    dict(weight_decay=0.), dict(clip_norm=2.), dict(max_new_tokens=128), dict(val_every=0),
    dict(checkpoint_every=True), dict(cache_sources=-1), dict(activation_checkpointing="false")])
def test_wrong_config_is_rejected(course, change):
    with pytest.raises(ValueError):
        data.canonical_config({**course["config"], **change})


def test_relative_configuration_paths_resolve_from_config_file(course):
    path = course["root"] / "config.json"
    value = {key: str(item.relative_to(course["root"])) if isinstance(item, Path) else item
             for key, item in course["config"].items()}
    write_json(path, value)
    config = data.read_config(path)
    assert config["dataset"] == str(course["config"]["dataset"].resolve())
    assert config["val_every"] == config["checkpoint_every"] == 1024
    assert data.prepare(config)["arm"] == "R"


def test_changed_input_bytes_are_rejected(course):
    path = course["config"]["schedule"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        data.load_inputs(course["config"])


def test_joint_order_is_rebuilt_not_trusted(course, monkeypatch):
    config = course["config"]
    manifest_path = config["joint_inputs_manifest"]
    manifest = json.loads(manifest_path.read_bytes())
    schedule_path = manifest_path.parent / "joint_schedule.json"
    schedule = json.loads(schedule_path.read_bytes())
    schedule["entries"][0], schedule["entries"][1] = schedule["entries"][1], schedule["entries"][0]
    write_json(schedule_path, schedule)
    manifest["files"]["joint_schedule.json"] = record(schedule_path, bound=True)
    write_json(manifest_path, seal(manifest))
    monkeypatch.setattr(legacy, "JOINT_SCHEDULE_SHA256", data.file_sha(schedule_path))
    monkeypatch.setattr(legacy, "JOINT_MANIFEST_SHA256", data.file_sha(manifest_path))
    with pytest.raises(ValueError, match="content/order"):
        data.load_inputs(config)


def test_raw_source_provenance_is_checked_beyond_hashes(course):
    manifest_path = course["config"]["raw_inputs_manifest"]
    manifest = json.loads(manifest_path.read_bytes())
    train_path = manifest_path.parent / "train.jsonl"
    row = copy.deepcopy(course["raw"]["train"][0])
    row["origin"]["document_token_start"] = 1
    write_lines(train_path, [row])
    manifest["files"]["train.jsonl"] = record(train_path, bound=True)
    write_json(manifest_path, seal(manifest))
    with pytest.raises(ValueError, match="provenance"):
        data.load_raw_inputs(manifest_path, data.file_sha(manifest_path))


def test_frequency_arrays_are_verified_without_a_model(course):
    (course["root"] / "artifacts/df2.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        data.artifact_receipt(course["config"], prepare_only=True)


def test_validation_content_cannot_be_rebound_to_a_wrong_world(course):
    config = course["config"]
    plan = json.loads(config["validation_plan"].read_bytes())
    plan["items"][0]["question_sha256"] = "0" * 64
    plan["plan_sha256"] = data.canonical({key: value for key, value in plan.items() if key != "plan_sha256"})
    with pytest.raises(ValueError, match="question differs"):
        data.verify_validation_plan(plan, course["worlds"], dataset_sha256=plan["dataset_sha256"])


def test_safe_relative_manifest_filenames(course):
    manifest_path = course["config"]["raw_inputs_manifest"]
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"]["train.jsonl"]["file"] = "../outside.jsonl"
    write_json(manifest_path, seal(manifest))
    with pytest.raises(ValueError, match="safe relative"):
        data.load_raw_inputs(manifest_path, data.file_sha(manifest_path))

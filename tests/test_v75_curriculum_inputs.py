"""Slim QA quota, provenance, immutable source and dispatch boundary checks."""
from collections import Counter
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v75_curriculum_inputs as slim
import prepare_v75_simple_component as simple
import train_v7_curriculum as training
from test_v75_simple_component import source
from test_v7_raw_lm_inputs import raw_inputs, raw_bundle
from test_v7_curriculum_training import protocol_file
import v7_joint_inputs as joint


def base_data(noncontrolled=300, short=240, long=24):
    worlds, batches = [], {}
    for family, level, length, shape in (
        ("babi_qa1", 0, "short", "memory4"),
        ("babi_qa2", 1, "short", "memory4"),
        ("hotpotqa", 2, "short", "memory4"),
        (slim.CONTROLLED, 0, "short", "memory4"),
        (slim.CONTROLLED, 1, "short", "mixed"),
        (slim.CONTROLLED, 4, "long", "memory4")):
        key = "/".join((family, str(level), length, shape))
        refs = []
        for index in range(4):
            identifier = key + ":" + str(index)
            kind = ("memory", "memory", "common", "absent")[index] if shape == "mixed" else "memory"
            question = {"id": identifier + ":q", "kind": kind, "fact_identity": identifier,
                "question": "Where?", "answer": "blue", "recall": ["A blue key."], "needs_recall": True}
            worlds.append({"id": identifier, "split": "train", "group_id": identifier, "family": family,
                "difficulty": level, "metadata": {"memory_length_class": length}, "questions": [question]})
            refs.append({"world_id": identifier, "question_id": question["id"]})
        batches[key] = refs
    nonkeys = [key for key in batches if not key.startswith(slim.CONTROLLED)]
    shortkeys = [key for key in batches if key.startswith(slim.CONTROLLED) and "/short/" in key]
    longkey = next(key for key in batches if "/long/" in key)
    entries = []
    for i in range(max(noncontrolled, short, long)):
        selected = []
        if i < noncontrolled:
            selected.append(nonkeys[i % len(nonkeys)])
        if i < short:
            selected.append(shortkeys[i % len(shortkeys)])
        if i < long:
            selected.append(longkey)
        for key in selected:
            step = len(entries) + 1
            entries.append({"step": step, "stage_index": 0, "stage": "base", "warmup": False,
                "questions": copy.deepcopy(batches[key]), "budget_component": "original-" + str(step),
                "old_provenance": {"identity": step, "stratum": key}})
    return worlds, {"entries": entries, "dataset_sha256": "a" * 64, "updates": len(entries)}


@pytest.fixture
def component(tmp_path):
    directory, _ = source(tmp_path)
    path = tmp_path / "simple_component.json"
    value = simple.prepare(directory, path)
    return path, value, directory


def test_quota_preserves_old_noncontrolled_and_complete_simple_pass(component):
    _, extra, _ = component
    worlds, base = base_data()
    frozen = copy.deepcopy(base)
    result = slim.build_schedule(worlds, base, [extra])
    assert base == frozen
    info = result["slimming"]
    assert info["noncontrolled_updates"] == 300
    assert info["controlled_updates"] == 100
    assert info["old_controlled_short_selected"] == 37
    assert info["old_controlled_long_removed"] == 24
    assert info["extra_component_updates"] == {"v6_simple": 63}
    assert result["updates"] == 400 and result["question_exposures"] == 1600
    assert info["actual_controlled_fraction"] == .25
    assert info["active_long_fraction"] == 0. and info["future_target_long_fraction"] == .02
    preserved = sorted((entry for entry in result["entries"] if entry["v75_source"] == "base"),
                       key=lambda entry: entry["base_schedule_step"])
    for entry in preserved:
        original = base["entries"][entry["base_schedule_step"] - 1]
        assert {**entry["origin_metadata"], "questions": entry["questions"]} == original
    observed_noncontrolled = [entry["base_schedule_step"] for entry in preserved
                             if not entry["mix_stratum"].startswith(slim.CONTROLLED)]
    assert observed_noncontrolled == info["noncontrolled_base_steps"]
    assert len(observed_noncontrolled) == len(set(observed_noncontrolled)) == 300
    extra_refs = Counter((ref["world_id"], ref["question_id"]) for entry in result["entries"]
                        if entry["v75_source"] == "v6_simple" for ref in entry["questions"])
    expected_refs = {(w["id"], q["id"]) for w in extra["worlds"] for q in w["questions"]}
    assert extra_refs == Counter({ref: 1 for ref in expected_refs})
    assert not any("/long/" in entry["mix_stratum"] for entry in result["entries"])


def test_exact_real_quota_rounding_and_deterministic_whole_batch_selection():
    assert slim.round_half_up(28993, 3) == 9664
    assert 28993 + 9664 == 38657
    assert 9664 - 315 == 9349
    worlds, base = base_data(noncontrolled=301)
    one = slim.build_schedule(worlds, base, [])
    two = slim.build_schedule(list(reversed(worlds)), base, [])
    assert one == two
    assert one["slimming"]["controlled_updates"] == 100
    selected = one["slimming"]["selected_controlled_base_steps"]
    assert len(selected) == len(set(selected)) == 100
    assert one["slimming"]["stratum_selection_quotas"] == {
        slim.CONTROLLED + "/0/short/memory4": 50,
        slim.CONTROLLED + "/1/short/mixed": 50}


def test_insufficient_short_and_incomplete_long_never_write_complete(tmp_path, component):
    _, extra, _ = component
    worlds, base = base_data(noncontrolled=30)
    with pytest.raises(ValueError, match="insufficient old controlled"):
        slim.build_schedule(worlds, base, [extra])
    worlds, base = base_data()
    with pytest.raises(ValueError, match="long_niah"):
        slim.build_schedule(worlds, base, [extra], long_fraction=.02)
    with pytest.raises(ValueError, match="seed17"):
        slim.build_schedule(worlds, base, [], seed=18)


def test_component_rejects_relabeling_and_all_heldout_identity_routes(component):
    _, extra, directory = component
    assert slim.verify_component(extra, directory, []) == extra["worlds"]
    changed = copy.deepcopy(extra)
    changed["worlds"][0]["questions"][0]["answer"] = "forged"
    with pytest.raises(ValueError, match="changed source worlds"):
        slim.verify_component(changed, directory, [])
    group = extra["worlds"][0]["group_id"]
    for key in ("source_memory_id", "base_id", "parent_source_group_id", "dependency_group_ids"):
        heldout = {"id": "old-val", "split": "val", "group_id": "other", "questions": [],
            "metadata": {key: [group] if key == "dependency_group_ids" else group}}
        with pytest.raises(ValueError, match="held-out"):
            slim.verify_component(extra, directory, [heldout])
    heldout = {"id": "old-val", "split": "val", "group_id": "other", "metadata": {},
               "questions": [{"source_group_id": group}]}
    with pytest.raises(ValueError, match="held-out"):
        slim.verify_component(extra, directory, [heldout])


def prepared(tmp_path, monkeypatch, component):
    path, extra, _ = component
    worlds, base = base_data()
    base_paths = {}
    for name in slim.v7.INPUT_NAMES:
        file = tmp_path / ("base_" + name + ".json")
        slim.write(file, base if name == "schedule" else {"name": name})
        base_paths[name] = file
    manifest = tmp_path / "base_inputs.json"
    slim.write(manifest, {"schema": slim.v7.MANIFEST_SCHEMA})
    plan = {"plan_sha256": "b" * 64, "items": []}
    calls = []
    def verified_base(**kwargs):
        calls.append(kwargs)
        assert kwargs["inputs_manifest_sha256"] == slim.file_sha(manifest)
        return worlds, {"dataset_sha256": base["dataset_sha256"]}, base, plan, {}
    monkeypatch.setattr(slim.v7, "load_frozen_inputs", verified_base)
    monkeypatch.setattr(slim.v7, "verify_validation_plan", lambda *a, **k: None)
    before = {name: value.read_bytes() for name, value in base_paths.items()}
    receipt = slim.prepare(**base_paths, inputs_manifest=manifest,
        inputs_manifest_sha256=slim.file_sha(manifest), out=tmp_path / "frozen", extra_components=[path])
    assert {name: value.read_bytes() for name, value in base_paths.items()} == before
    return receipt, calls, plan


def test_freeze_load_uses_legacy_verifier_and_preserves_validation_bytes(tmp_path, monkeypatch, component):
    receipt, calls, plan = prepared(tmp_path, monkeypatch, component)
    trainer = receipt["trainer_inputs"]
    result = training.load_frozen_inputs(**trainer)
    worlds, manifest, schedule, val, frozen = result
    assert len(calls) == 2
    assert val == plan and schedule["updates"] == 400
    assert manifest["dataset_sha256"] == "a" * 64
    assert len(manifest["training_inputs_aggregate_sha256"]) == 64
    assert frozen["derived_schedule_rebuilt_and_verified"] is True
    assert Path(trainer["dataset"]).name == "base_dataset.json"
    assert Path(trainer["validation_plan"]).name == "base_validation_plan.json"
    assert all(w.get("schema") == "v5_curriculum_world_v1" for w in worlds if w["family"] in simple.FAMILIES)
    assert not list((tmp_path / "frozen").glob("*.pt"))


def test_rehashed_schedule_tampering_still_fails_reconstruction(tmp_path, monkeypatch, component):
    receipt, _, _ = prepared(tmp_path, monkeypatch, component)
    trainer = receipt["trainer_inputs"]
    path = Path(trainer["schedule"])
    schedule = slim.read(path)
    schedule["entries"][0]["questions"] = schedule["entries"][1]["questions"]
    path.write_text(json.dumps(schedule), encoding="utf-8")
    binding_path = Path(trainer["inputs_manifest"])
    binding = slim.read(binding_path)
    binding["source_files"]["schedule"] = slim.record(path)
    binding["schedule_sha256"] = slim.canonical(schedule)
    binding["content_sha256"] = slim.canonical({k: v for k, v in binding.items() if k != "content_sha256"})
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    trainer["inputs_manifest_sha256"] = slim.file_sha(binding_path)
    with pytest.raises(ValueError, match="derived schedule"):
        slim.load_frozen_inputs(**trainer)


def test_mutated_validation_and_component_bytes_rejected(tmp_path, monkeypatch, component):
    receipt, _, _ = prepared(tmp_path, monkeypatch, component)
    trainer = receipt["trainer_inputs"]
    val = Path(trainer["validation_plan"])
    original = val.read_bytes()
    val.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="input bytes differ"):
        slim.load_frozen_inputs(**trainer)
    val.write_bytes(original)
    copied = Path(trainer["inputs_manifest"]).parent / "components/v6_simple.json"
    copied.write_bytes(copied.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="input bytes differ"):
        slim.load_frozen_inputs(**trainer)


def test_joint_stream_and_trainer_prepare_only_use_new_frozen_manifest(tmp_path, monkeypatch, component, raw_bundle):
    receipt, calls, _ = prepared(tmp_path, monkeypatch, component)
    trainer = receipt["trainer_inputs"]
    _, raw_directory, _ = raw_bundle
    joint_directory = tmp_path / "joint_v75"
    joint.prepare(trainer["schedule"], raw_directory / "manifest.json", joint_directory, require_formal=False)
    joint_path = joint_directory / "manifest.json"
    qa = slim.read(trainer["schedule"])
    stream, episodes, frozen = joint.load_joint_inputs(joint_path, slim.file_sha(joint_path), qa,
        trainer["schedule"], require_formal=False)
    assert (stream["qa_updates"], stream["raw_updates"], stream["updates"]) == (400, 100, 500)
    assert stream["question_exposures"] == 1600 and stream["raw_target_token_exposures"] == 153600
    assert stream["curriculum"]["stages"][0]["max_difficulty"] == 7
    assert episodes["train"] and frozen["resampled"] is False
    monkeypatch.setattr(training, "build_runner", lambda *_: pytest.fail("prepare-only loaded model weights"))
    args = []
    for key, value in trainer.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    args.extend(["--joint-inputs-manifest", str(joint_path), "--joint-inputs-manifest-sha256", slim.file_sha(joint_path),
        "--protocol", str(protocol_file(tmp_path)), "--prepare-only", "--write-mode", "fixed_bias_corrected_ema",
        "--next-token-feature", "first_input_then_output"])
    for arm in ("R", "X"):
        out = tmp_path / ("prepare_" + arm)
        training.main(args + ["--arm", arm, "--out", str(out)])
        summary = slim.read(out / "summary.json")
        assert summary["status"] == "prepared" and summary["updates"] == 500
        assert summary["weights_loaded"] is False and summary["gpu_preflight_passed"] is False
        assert summary["joint_inputs"]["qa_updates"] == 400
        assert not list(out.glob("*.pt"))

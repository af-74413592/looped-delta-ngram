"""CPU coverage of joint QA/raw dispatch, accounting, validation and resume."""
import copy
import json
from pathlib import Path
import random
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v7_curriculum as training
import v7_joint_inputs as joint_inputs
from test_v7_curriculum_training import inputs, argv, protocol_file, tiny_runtime, fake_evaluation
from test_v7_runtime import make_runner
from test_v7_raw_lm import episode


def test_raw_steps_do_not_dilute_qa_gradient_diagnostic_denominator():
    qa = training.summarize_update_kinds([], {}, 0)
    qa['memory']['writer_gradient_norm_before_clip'] = 3.
    rows = [{'step': step, 'update_kind': 'qa', 'by_kind': copy.deepcopy(qa)} for step in range(1, 5)]
    rows.append({'step': 5, 'update_kind': 'raw_lm',
        'by_kind': training.summarize_update_kinds([], {}, 0)})
    report = training.first_500_summary(rows)
    assert report['observed_updates'] == 5
    assert report['observed_qa_updates'] == 4
    assert report['observed_raw_updates'] == 1
    assert report['by_kind']['memory']['update_gradient_norm_mean'] == 3.
    assert report['by_kind']['memory']['update_gradient_norm_rms'] == 3.


def test_joint_resume_requires_all_due_early_generation_records(tmp_path):
    contract = {'joint_inputs': {'updates': 80575}, 'validation': {'every': 1024}}
    with pytest.raises(ValueError, match='missing required early'):
        training.verify_early_free_generation_records(tmp_path, [], contract, 1024)
    with pytest.raises(ValueError, match='missing required early'):
        training.verify_early_free_generation_records(tmp_path, [{'step': 1024}], contract, 2000)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def raw_files(root):
    root.mkdir()
    tokenizer = joint_inputs.POOL_TOKENIZER_IDENTITY
    files, counts = {}, {}
    for split, first in (("train", "A"), ("val", "B")):
        text = (first + " red key. " * 120)[:1024]
        ids = [ord(char) + 3 for char in text]
        assert len(ids) == 1024
        row = episode(ids, identity=split + "-raw", split=split)
        document = split + "-original-document"
        row["articles"][0]["id"] = document + ":0:1024"
        row["id"] = "v7:raw:" + joint_inputs.canonical(row["articles"][0]["id"])
        row["group_id"] = next("joint-fixture-" + str(index) for index in range(10000)
            if joint_inputs.group_split("joint-fixture-" + str(index), 17) == split
            and (split == "train" or joint_inputs.role_for_group("val", "joint-fixture-" + str(index)) == "checkpoint_selection"))
        row["source"] = "fixture"
        row["origin"] = {"window_tokens_sha256": joint_inputs.canonical(ids),
            "document_token_start": 0, "document_token_end": len(ids),
            "source_file_sha256": "1" * 64, "final_document_group_id": row["group_id"],
            "document_id": document, "original_document_tokens_sha256": joint_inputs.canonical(ids),
            "original_source_group_id": row["group_id"]}
        row["metadata"] = {"contiguous_original_tokens": True, "bridged_pool_gaps": False,
            "source_group_split": split, "source_only_selection": True,
            "protected_entities_absent": True, "tokenizer_identity": tokenizer,
            "data_role": "formal_training" if split == "train" else "raw_validation",
            "evaluation_role": "training" if split == "train" else "checkpoint_selection"}
        path = root / (split + ".jsonl")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        record = joint_inputs.record(path)
        files[path.name] = {"file": path.name, "bytes": record["bytes"], "sha256": record["sha256"]}
        counts[split] = {"episodes": 1, "groups": 1, "target_tokens_per_epoch": 512}
    manifest = {"schema": "v7_raw_lm_inputs_v1", "status": "complete", "seed": 17,
        "prediction_block_tokens": 512, "prefix_tokens": 128, "actual_source_write_chunk_tokens": 128,
        "formal_tokenizer_verified": False, "episode_tokens": 1024,
        "tokenizer_identity": tokenizer, "files": files, "counts": counts,
        "source_files": {"fixture": {"sha256": "1" * 64}},
        "training_objective": "original text causal continuation; predict before write"}
    manifest["content_sha256"] = joint_inputs.canonical(manifest)
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def setup_joint(tmp_path, monkeypatch):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    worlds, manifest, qa, plan, frozen = training.load_frozen_inputs(**paths,
        inputs_manifest=paths["dataset"], inputs_manifest_sha256=training.file_sha(paths["dataset"]))
    qa = copy.deepcopy(qa)
    qa.update(entries=qa["entries"][:8], updates=8, question_exposures=32, schedule_mode="continuous_mix")
    qa["curriculum"]["stages"] = [{**qa["curriculum"]["stages"][-1],
        "name": "continuous_mix", "updates": 8, "max_difficulty": 7, "warmup": False}]
    for item in qa["entries"]:
        item.update(stage_index=0, stage="continuous_mix", warmup=False)
    paths["schedule"].write_text(json.dumps(qa), encoding="utf-8")
    monkeypatch.setattr(training, "load_frozen_inputs", lambda *args, **kwargs:
        copy.deepcopy((worlds, manifest, qa, plan, frozen)))
    raw_manifest = raw_files(tmp_path / "raw")
    joint_inputs.prepare(paths["schedule"], raw_manifest, tmp_path / "joint", require_formal=False)
    # This explicit fixture exception permits tiny character-token episodes;
    # production training has no flag that disables formal tokenizer checks.
    monkeypatch.setattr(training, "load_joint_inputs", lambda *args, **kwargs:
        joint_inputs.load_joint_inputs(*args, **kwargs, require_formal=False))
    joint_manifest = tmp_path / "joint" / "manifest.json"
    protocol = protocol_file(tmp_path)
    tiny_runtime(monkeypatch)
    def build(config):
        runner = make_runner(config["arm"])
        # The legacy CPU source cache quantizes float32 toy backbone features
        # to bfloat16. Disable it to compare exact resumed float32 trajectories;
        # the production backbone itself is bfloat16.
        runner.cache_sources = 0
        return runner, {}
    monkeypatch.setattr(training, "build_runner", build)
    monkeypatch.setattr(training.time, "monotonic", lambda: 0.)
    monkeypatch.setattr(training.readout, "preflight_targets", lambda *args, **kwargs: {})
    monkeypatch.setattr(training.readout, "evaluate_plan", fake_evaluation)
    files = {}
    for name in ("frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration"):
        files[name] = tmp_path / (name + ".json")
        files[name].write_text("{}", encoding="utf-8")

    def arguments(out, arm="X"):
        values = argv(paths, out, arm) + ["--protocol", str(protocol), "--model", "tiny",
            "--joint-inputs-manifest", str(joint_manifest),
            "--joint-inputs-manifest-sha256", training.file_sha(joint_manifest),
            "--raw-inputs-manifest", str(raw_manifest), "--checkpoint-every", "5", "--cache-sources", "0"]
        for name, path in files.items():
            values += ["--" + name.replace("_", "-"), str(path)]
        return values
    schedule, raw, receipt = joint_inputs.load_joint_inputs(joint_manifest, training.file_sha(joint_manifest),
        qa, paths["schedule"], raw_manifest_path=raw_manifest, require_formal=False)
    return arguments, schedule, raw, receipt


def test_joint_prepare_only_binds_raw_inputs_without_model(tmp_path, monkeypatch):
    arguments, schedule, _, receipt = setup_joint(tmp_path, monkeypatch)
    monkeypatch.setattr(training, "build_runner", lambda *a: pytest.fail("prepared inputs loaded model"))
    out = tmp_path / "prepared"
    training.main(arguments(out) + ["--prepare-only"])
    result = json.loads((out / "summary.json").read_text())
    assert result["updates"] == 10 and result["question_exposures"] == 32
    assert result["joint_inputs"] == receipt and not result["weights_loaded"]
    assert result["schedule_sha256"] == training.canonical(schedule)
    assert not list(out.glob("*.pt"))
    raw_path = tmp_path / "raw" / "train.jsonl"
    raw_path.write_text(raw_path.read_text() + "\n")
    with pytest.raises(ValueError, match="frozen input bytes differ"):
        training.main(arguments(tmp_path / "changed") + ["--prepare-only"])


@pytest.mark.parametrize("arm", ["R", "X"])
def test_native_joint_resume_after_raw_matches_continuous_and_keeps_qa_selection(tmp_path, monkeypatch, arm):
    arguments, schedule, _, receipt = setup_joint(tmp_path, monkeypatch)
    continuous, paused = tmp_path / "continuous", tmp_path / "paused"
    selected_schemas = []
    select = training.readout.update_selection
    def select_qa(old, result, **kwargs):
        selected_schemas.append(result["schema"])
        assert "raw_loss_sum" not in result
        return select(old, result, **kwargs)
    monkeypatch.setattr(training.readout, "update_selection", select_qa)
    training.main(arguments(continuous, arm))
    training.main(arguments(paused, arm) + ["--stop-after-updates", "5"])
    first = torch.load(paused / "step_000005.pt", weights_only=False)
    assert first["ledger"]["by_task"]["qa"]["attempted_updates"] == 4
    assert first["ledger"]["by_task"]["raw_lm"]["attempted_updates"] == 1
    training.main(arguments(paused, arm) + ["--resume", str(paused / "step_000005.pt")])
    left = torch.load(continuous / "final.pt", weights_only=False)
    right = torch.load(paused / "final.pt", weights_only=False)
    assert left["step"] == right["step"] == 10
    assert training.tensor_hash(left["writer"].items()) == training.tensor_hash(right["writer"].items())
    for key, values in left["optimizer"]["state"].items():
        for name, value in values.items():
            assert torch.equal(value, right["optimizer"]["state"][key][name])
    assert torch.equal(left["rng"]["torch"], right["rng"]["torch"])
    assert left["rng"]["python"] == right["rng"]["python"]
    assert left["ledger"]["by_task"] == right["ledger"]["by_task"]
    ledger = right["ledger"]
    assert ledger["question_exposures"] == ledger["by_task"]["qa"]["question_exposures"] == 32
    assert ledger["by_task"]["qa"]["attempted_updates"] == 8
    assert ledger["by_task"]["raw_lm"]["attempted_updates"] == 2
    assert ledger["by_task"]["raw_lm"]["question_exposures"] == 0
    assert ledger["by_task"]["raw_lm"]["target_tokens"] == 1024
    assert ledger["by_task"]["raw_lm"]["full_token_loss_sum"] > 0
    assert right["method_contract"]["joint_inputs"] == receipt
    assert selected_schemas == [training.VALIDATION_SCHEMA] * 2
    assert ledger["selection"]["best_step"] == 10
    rows = list(training.read_jsonl(paused / "train.jsonl"))
    assert [row["update_kind"] for row in rows] == ["qa"] * 4 + ["raw_lm"] + ["qa"] * 4 + ["raw_lm"]
    assert [len(row["questions"]) for row in rows] == [4] * 4 + [0] + [4] * 4 + [0]
    assert rows[5]["first_token_gradient_audited_questions"] == 4
    assert rows[4]["first_token_gradient_audited_questions"] == 0
    assert all(value["target_tokens"] == 0 for value in rows[4]["by_kind"].values())
    assert rows[4]["raw_write_gate_diagnostics"]["probabilities"]["alpha"]["count"] > 0
    assert "gate_by_key_type" not in rows[4] and "memory_role_metrics" not in rows[4]
    assert len(ledger["raw_validation"]) == 1 and not ledger["raw_validation"][0]["selects_checkpoint"]
    best = torch.load(paused / "best.pt", weights_only=False)
    assert best["ledger"]["raw_validation"] == ledger["raw_validation"]
    training.verify_joint_progress(schedule, rows, ledger, 10)
    for field in ("target_tokens", "full_token_loss_sum"):
        changed = copy.deepcopy(ledger)
        changed["by_task"]["raw_lm"][field] += 1
        with pytest.raises(ValueError, match="task loss/token ledger"):
            training.verify_joint_progress(schedule, rows, changed, 10)
    changed = copy.deepcopy(rows)
    changed[4]["episode_ids"] = ["other-original-document"]
    with pytest.raises(ValueError, match="raw source order"):
        training.verify_joint_progress(schedule, changed, ledger, 10)
    changed = copy.deepcopy(right)
    changed["method_contract"]["joint_inputs"]["raw_manifest_sha256"] = "changed"
    torch.save(changed, paused / "wrong_raw.pt")
    with pytest.raises(ValueError, match="method contract differs"):
        training.main(arguments(paused, arm) + ["--resume", str(paused / "wrong_raw.pt")])


def test_joint_validation_and_qa_audit_use_joint_not_qa_cursor():
    entries = [{"step": step, "stage_index": 0, "update_kind": "raw_lm" if step % 5 == 0 else "qa"}
               for step in range(1, 3001)]
    schedule = {"entries": entries, "updates": len(entries),
        "curriculum": {"stages": [{"updates": len(entries), "max_difficulty": 7}]}}
    assert not training.validation_event(schedule, 1023, 1024)["due"]
    assert training.validation_event(schedule, 1024, 1024)["eligible"]
    assert not training.validation_event(schedule, 1280, 1024)["due"]  # QA ordinal 1024 is irrelevant.
    assert not training.validation_event(schedule, 2000, 1024)["due"]
    assert training.validation_event(schedule, 3000, 1024)["eligible"]
    ledger = {"audited_stages": [0]}
    assert not training.qa_gradient_audit_due(schedule, 249, entries[249], ledger, 250)
    assert training.qa_gradient_audit_due(schedule, 250, entries[250], ledger, 250)
    assert not training.qa_gradient_audit_due(schedule, 251, entries[251], ledger, 250)


def test_early_role_contract_targets_joint_raw_step_2000():
    from test_v7_early_free_generation import cohort
    worlds, _, plan = cohort()
    entries = [{"step": step, "stage_index": 0, "update_kind": "raw_lm" if step % 5 == 0 else "qa"}
               for step in range(1, 3001)]
    schedule = {"entries": entries, "updates": len(entries),
        "curriculum": {"stages": [{"updates": len(entries), "max_difficulty": 7}]}}
    contract = training.early_role_validation_contract(worlds, schedule, plan)
    assert contract["enabled"] and contract["requested_step"] == 2000
    assert entries[contract["requested_step"] - 1]["update_kind"] == "raw_lm"
    assert sum(row["update_kind"] == "qa" for row in entries[:2000]) == 1600
    assert contract["max_difficulty"] == 7 and not contract["selection_update"]
    assert contract["memory_role_counts"] == {"slot": 1, "retain": 1}


def test_raw_validation_preserves_rng_mode_gradients_and_is_token_weighted(tmp_path, monkeypatch):
    _, schedule, raw, joint = setup_joint(tmp_path, monkeypatch)
    runner = make_runner("X")
    runner.writer.train()
    for parameter in runner.writer.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.ones_like(parameter)
    weights = training.tensor_hash(runner.writer.state_dict().items())
    gradients = {name: value.grad.clone() for name, value in runner.writer.named_parameters() if value.grad is not None}
    python_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
    directory = tmp_path / "validation" / "step_000010"
    result = training.evaluate_raw_validation(runner, raw["val"], directory, step=10, joint=joint)
    assert runner.writer.training and weights == training.tensor_hash(runner.writer.state_dict().items())
    assert random.getstate() == python_rng and torch.equal(torch.get_rng_state(), torch_rng)
    assert all(torch.equal(dict(runner.writer.named_parameters())[name].grad, value) for name, value in gradients.items())
    assert result["target_tokens"] == 512 and result["full_ce_nats_per_token"] == result["raw_loss_sum"] / 512
    record = training.raw_validation_record(result, directory / "summary.json", tmp_path)
    training.verify_raw_validation_records(tmp_path, [record], joint, 10, schedule, 1024)
    result["raw_loss_sum"] += 1
    training.dump(directory / "summary.json", result)
    with pytest.raises(ValueError, match="evidence changed"):
        training.verify_raw_validation_records(tmp_path, [record], joint, 10, schedule, 1024)
    runner.close()

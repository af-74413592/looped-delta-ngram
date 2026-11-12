"""Early free-generation observations cannot change the training trajectory."""
import copy
import json
from pathlib import Path
import random
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v7_curriculum as training
from v7_slot_retention_data import REVISION
from test_v7_curriculum_training import (TinyV7Runner, inputs, argv, protocol_file,
    tiny_runtime, evaluation)
from test_v5_curriculum_training import world


def cohort():
    train = world(0)
    train["metadata"]["controlled_task_revision"] = REVISION
    selection = [world(i, split="val", difficulty=i - 1) for i in (1, 2)]
    for source, role in zip(selection, ("slot", "retain")):
        source["metadata"]["evaluation_role"] = "checkpoint_selection"
        source["questions"][0]["memory_role"] = role
    plan = {"schema": training.INPUT_VALIDATION_SCHEMA, "split": "val",
        "selection_role": "checkpoint_selection", "plan_sha256": "frozen-plan",
        "items": [{"world_id": w["id"], "question_id": w["questions"][0]["id"],
                   "difficulty": w["difficulty"], "evaluation_role": "checkpoint_selection"}
                  for w in selection]}
    schedule = {"entries": [{"stage_index": 0}] * training.EARLY_ROLE_UPDATES,
        "curriculum": {"stages": [{"max_difficulty": 1}]}}
    return [train, *selection], schedule, plan


def metrics():
    return {"schema": "v7_memory_role_free_generation_v1", "memory_questions": 2,
        "by_memory_role": {role: {"questions": 1, "strict_answer_correct": 1,
            "free_generation_strict_accuracy": 1.} for role in ("slot", "retain")}}


def test_auto_enablement_binds_opened_selection_cohort_and_keeps_legacy_off():
    worlds, schedule, plan = cohort()
    contract = training.early_role_validation_contract(worlds, schedule, plan)
    assert contract["enabled"] and contract["requested_step"] == 2000
    assert contract["max_difficulty"] == 1 and contract["memory_role_counts"] == {"slot": 1, "retain": 1}
    assert contract["selection_update"] is False and contract["schedule_or_optimizer_update"] is False
    worlds[0]["metadata"].clear()
    assert not training.early_role_validation_contract(worlds, {"entries": []}, plan)["enabled"]


@pytest.mark.parametrize("change", ["test", "softcal", "item_role", "missing_role", "future_difficulty"])
def test_early_cohort_rejects_leakage_or_missing_opened_roles(change):
    worlds, schedule, plan = cohort()
    if change == "test":
        worlds[-1]["split"] = "test"
    elif change == "softcal":
        worlds[-1]["metadata"]["evaluation_role"] = "soft_read_calibration"
    elif change == "item_role":
        plan["items"][-1]["evaluation_role"] = "soft_read_calibration"
    elif change == "missing_role":
        worlds[-1]["questions"][0].pop("memory_role")
    else:
        plan["items"][-1]["difficulty"] = 2
    with pytest.raises(ValueError, match="diagnostic|selection cohort"):
        training.early_role_validation_contract(worlds, schedule, plan)


@pytest.mark.parametrize("fail", [False, True])
def test_diagnostic_restores_rng_and_writer_mode_even_on_failure(tmp_path, monkeypatch, fail):
    worlds, _, plan = cohort()
    runner = TinyV7Runner("X")
    runner.writer.train()
    before = training.rng_state()
    def evaluate(active, sources, frozen, directory, **kwargs):
        assert not active.writer.training and sources is worlds and frozen is plan
        assert kwargs["max_difficulty"] == 1 and kwargs["runtime"]["selection_candidate"] is False
        random.random()
        torch.rand(5)
        if fail:
            raise RuntimeError("diagnostic interrupted")
        return {"measured": True}
    monkeypatch.setattr(training, "evaluate_plan", evaluate)
    try:
        call = lambda: training.evaluate_early_role_diagnostic(runner, worlds, plan, tmp_path / "diagnostic",
            dataset_sha256="data", max_difficulty=1,
            runtime={"step": 2000, "selection_candidate": False, "diagnostic_only": True})
        if fail:
            with pytest.raises(RuntimeError, match="interrupted"):
                call()
        else:
            assert call() == {"measured": True}
        after = training.rng_state()
        assert before["python"] == after["python"] and torch.equal(before["torch"], after["torch"])
        assert runner.writer.training
    finally:
        runner.close()


def test_completed_snapshot_is_bound_to_generations_and_checked_on_resume(tmp_path):
    directory = tmp_path / "diagnostics" / "slot_retention" / "step_002000"
    directory.mkdir(parents=True)
    (directory / "outputs.jsonl").write_text('{"measured":true}\n', encoding="utf-8")
    contract = {"readout_arm": "X", "dataset_sha256": "data", "validation": {"plan_sha256": "plan"}}
    result = {"schema": training.VALIDATION_SCHEMA, "status": "complete", "split": "val",
        "readout_arm": "X", "dataset_sha256": "data", "plan_sha256": "plan", "writer_sha256": "writer",
        "runtime": {"step": 2000}, "max_difficulty": 1, "memory_role_metrics": metrics(),
        "forgetting_curve": {"measured": True}, "outputs_file": "outputs.jsonl",
        "outputs_sha256": training.file_sha(directory / "outputs.jsonl")}
    training.dump(directory / "summary.json", result)
    record = training.early_free_generation_record(result, directory, tmp_path,
        step=2000, source="diagnostic_only", contract=contract)
    assert record["memory_role_metrics"] == result["memory_role_metrics"]
    training.verify_early_free_generation_records(tmp_path, [record], contract, 2000)
    (directory / "outputs.jsonl").write_text('{"changed":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="evidence changed"):
        training.verify_early_free_generation_records(tmp_path, [record], contract, 2000)


@pytest.mark.parametrize('early_selection', [False, True])
def test_loop_extra_generation_preserves_optimizer_rng_selection_and_resume(tmp_path, monkeypatch, early_selection):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    tiny_runtime(monkeypatch)
    manifests = {}
    for name in ("frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration"):
        manifests[name] = tmp_path / (name + ".json")
        manifests[name].write_text("{}", encoding="utf-8")
    monkeypatch.setattr(training, "EARLY_ROLE_UPDATES", 4)
    enabled = {"value": False}
    monkeypatch.setattr(training, "early_role_validation_contract", lambda *args: {
        "enabled": enabled["value"], "requested_step": 4, "max_difficulty": 3})
    monkeypatch.setattr(training, "_selection_diagnostic_roles", lambda *args: {"questions": 2})
    monkeypatch.setattr(training, "build_runner", lambda config: (TinyV7Runner(config["arm"], config["seed"]), {}))
    monkeypatch.setattr(training.time, "monotonic", lambda: 0.)
    monkeypatch.setattr(evaluation, "preflight_targets", lambda *args, **kwargs: {})
    ordinary_event = training.validation_event
    monkeypatch.setattr(training, "validation_event", lambda schedule, cursor, every:
        {"due": False, "eligible": False, "max_difficulty": 3} if cursor == 4 else
        {**ordinary_event(schedule, cursor, every), 'eligible': True, 'max_difficulty': None}
        if early_selection and cursor < 4 else ordinary_event(schedule, cursor, every))
    original_save = training.save_checkpoint
    def save_with_complete_evidence(path, *args, **kwargs):
        if Path(path).name == 'best.pt' and enabled['value'] and kwargs['cursor'] <= 4:
            assert kwargs['cursor'] in [record['step'] for record in kwargs['ledger']['early_free_generation']]
        return original_save(path, *args, **kwargs)
    monkeypatch.setattr(training, 'save_checkpoint', save_with_complete_evidence)
    diagnostic_calls = []
    def evaluate(runner, worlds, plan, directory, **kwargs):
        directory.mkdir(parents=True)
        runtime = kwargs["runtime"]
        if runtime.get("diagnostic_only"):
            diagnostic_calls.append(runtime["step"])
            random.random()
            torch.rand(5)
        training.append(directory / "outputs.jsonl", {"step": runtime["step"]})
        result = {"schema": training.VALIDATION_SCHEMA, "status": "complete", "split": "val", "readout_arm": "X",
            "full_plan": kwargs["max_difficulty"] is None, "max_difficulty": kwargs["max_difficulty"],
            "macro_strict_accuracy": .25, "macro_selection_accuracy": .5, "plan_sha256": "fixed-plan",
            "dataset_sha256": kwargs["dataset_sha256"], "runtime": runtime,
            "writer_sha256": training.tensor_hash(runner.writer.state_dict().items()),
            "memory_role_metrics": metrics(), "forgetting_curve": {"measured": True},
            "outputs_file": "outputs.jsonl", "outputs_sha256": training.file_sha(directory / "outputs.jsonl")}
        training.dump(directory / "summary.json", result)
        return result
    monkeypatch.setattr(training, "evaluate_plan", evaluate)
    def run(out, extras=()):
        arguments = argv(paths, out, "X") + ["--protocol", str(protocol), "--model", "tiny", "--checkpoint-every", "7"]
        for name, path in manifests.items():
            arguments += ["--" + name.replace("_", "-"), str(path)]
        training.main(arguments + list(extras))
    try:
        control, measured, resumed = [tmp_path / name for name in ("control", "measured", "resumed")]
        run(control)
        assert diagnostic_calls == []
        enabled["value"] = True
        run(measured)
        run(resumed, ["--stop-after-updates", "4"])
        assert (resumed / "step_000004.pt").is_file()  # Required even though checkpoint-every is seven.
        run(resumed, ["--resume", str(resumed / "step_000004.pt")])
        assert diagnostic_calls == [4, 4]
        checkpoints = [torch.load(path / "final.pt", weights_only=False) for path in (control, measured, resumed)]
        reference = checkpoints[0]
        for candidate in checkpoints[1:]:
            assert training.tensor_hash(reference["writer"].items()) == training.tensor_hash(candidate["writer"].items())
            assert torch.equal(reference["rng"]["torch"], candidate["rng"]["torch"])
            assert reference["rng"]["python"] == candidate["rng"]["python"]
            assert reference["ledger"]["selection"]["best_step"] == candidate["ledger"]["selection"]["best_step"] == (1 if early_selection else 9)
            assert [r["step"] for r in reference["ledger"]["selection"]["history"]] == [
                r["step"] for r in candidate["ledger"]["selection"]["history"]]
            for pid, values in reference["optimizer"]["state"].items():
                for name, value in values.items():
                    assert torch.equal(value, candidate["optimizer"]["state"][pid][name])
        report = json.loads((resumed / "first_2000_slot_retention.json").read_text())
        assert report["free_generation"]["status"] == "complete"
        assert [row["step"] for row in report["free_generation"]["evaluations"]] == [1, 2, 3, 4]
        assert report["free_generation"]["evaluations"][-1]["source"] == "diagnostic_only"
        assert all(row["step"] != 4 for row in checkpoints[-1]["ledger"]["selection"]["history"])
    finally:
        torch.set_num_threads(old_threads)

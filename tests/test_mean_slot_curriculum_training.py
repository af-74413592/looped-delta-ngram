"""Exercise curriculum orchestration with real CPU forward/backward and AdamW."""
from copy import deepcopy
import builtins
import hashlib
import json
from pathlib import Path
import random
import shutil
import signal

import pytest
import torch

from looped_delta_ngram.compat.mean_slot_checkpoint import _content_sha256, read_bundle, tensor_hash
from looped_delta_ngram.qwen8b.mean_slot import training
from test_mean_slot_native import question, tiny_runner


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf8")


def assert_same(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert expected.dtype == actual.dtype and expected.shape == actual.shape
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_same(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert type(expected) is type(actual) and len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_same(left, right)
    else:
        assert expected == actual


def log_rows(out):
    return [json.loads(line) for line in (Path(out) / "train.jsonl").read_bytes().splitlines()]


def without_timing(value):
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key != "seconds"}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def alter_checkpoint(path, change):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    saved.pop("content_sha256")
    change(saved)
    saved["content_sha256"] = _content_sha256(saved)
    torch.save(saved, path)


@pytest.fixture
def course(monkeypatch):
    before_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    q = question()
    world = dict(id="world", family="babi_qa1", difficulty=1, split="train",
                 blocks=["A red key.", "A blue key."], questions=[q])
    entries = [dict(step=step, update_kind="qa", qa_step=step,
                    stage="start" if step <= 2 else "continuation", stage_index=int(step > 2),
                    warmup=False, questions=[dict(world_id=world["id"], question_id=q["id"])])
               for step in range(1, 5)]
    entries.append(dict(step=5, update_kind="raw_lm", raw_ordinal=1, raw_loss_weight=1.,
                        stage="continuation", stage_index=1, warmup=False, episode_ids=["article"]))
    schedule = dict(entries=entries, updates=5, qa_updates=4, raw_updates=1,
                    interleaving=dict(qa_per_raw=4, raw_loss_weight=1.))
    plan = dict(split="val", plan_sha256="d" * 64, strata=["babi_qa1/memory"],
                items=[dict(id="world::q", world_id="world", question_id="q",
                            family="babi_qa1", kind="memory")])
    episode = dict(schema="raw_lm_episode", id="article", group_id="group", split="train",
                   kind="document", articles=[dict(id="a", token_ids=([ord(x)+3 for x in "A red key."]*60)[:517])])
    raw = dict(train=[episode], val=[{**episode, "id": "validation-article", "split": "val"}])
    joint = dict(manifest_sha256="e" * 64, joint_schedule_sha256="f" * 64,
                 raw_manifest_sha256="1" * 64, qa_schedule_sha256="2" * 64,
                 updates=5, qa_updates=4, raw_updates=1, question_exposures=4,
                 raw_target_token_exposures=5, resampled=False)
    frozen = dict(source_files={}, inputs_manifest_sha256="3" * 64,
                  training_inputs_aggregate_sha256="4" * 64, settings={}, joint_inputs=joint)
    inputs = ([world], {"dataset_sha256": "5" * 64}, schedule, plan, raw, frozen)
    config = dict(arm="R", readout_arm="R", seed=17, lr=3e-4, weight_decay=.01,
                  device="cpu", max_new_tokens=256, val_every=2, checkpoint_every=3,
                  protocol="cpu-fixture", model="cpu-fixture-model")
    prepared = dict(schema="mean_slot_prepared", arm="R", seed=17,
                    binding_sha256="6" * 64, joint_inputs=joint, frozen_inputs=frozen,
                    joint_schedule_file_sha256="f" * 64, validation_plan_sha256=plan["plan_sha256"],
                    inputs_manifest_sha256="3" * 64, artifacts={}, protocol={})
    created, evaluations = [], []
    initial = tiny_runner("R")
    initial_hash = tensor_hash(initial.writer.state_dict().items())
    initial.close()

    def build(config):
        runner = tiny_runner(config.get("readout_arm", config.get("arm")))
        created.append(runner)
        return runner, {"initialization_sha256": tensor_hash(runner.writer.state_dict().items())}

    def evaluate(runner, worlds, plan, directory, *, dataset_sha256,
                 max_new_tokens=256, runtime=None, arm=None):
        assert runner.writer.training is False
        random.random()
        torch.rand(4)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        step = runtime["step"]
        scores = {2: .4, 4: .4, 5: .6}
        score = scores.get(step, .4)
        output = directory / "outputs.jsonl"
        output.write_text(json.dumps({"step": step, "tokens": [3, 2]}) + "\n", encoding="utf8")
        result = dict(status="complete", split="val", full_plan=True, readout_arm=arm,
                      writer_sha256=tensor_hash(runner.writer.state_dict().items()),
                      plan_sha256=plan["plan_sha256"], dataset_sha256=dataset_sha256,
                      selection_metric="lenient_macro", lenient_macro=score, strict_macro=.2,
                      macro_selection_accuracy=score, macro_strict_accuracy=.2,
                      outputs_file=output.name, outputs_sha256=file_hash(output), runtime=runtime)
        dump(directory / "summary.json", result)
        evaluations.append(("qa", step))
        return result

    def evaluate_raw(runner, episodes, directory, *, step, joint):
        assert runner.writer.training is False
        random.random()
        torch.rand(4)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        result = dict(status="complete", split="val", step=step, target_tokens=5,
                      raw_loss_sum=float(100-step), full_ce_nats_per_token=float(100-step)/5,
                      writer_sha256=tensor_hash(runner.writer.state_dict().items()),
                      raw_manifest_sha256=joint["raw_manifest_sha256"],
                      joint_schedule_sha256=joint["joint_schedule_sha256"],
                      selection_candidate=False, selects_checkpoint=False)
        dump(directory / "summary.json", result)
        evaluations.append(("raw", step))
        return result

    monkeypatch.setattr(training, "load_inputs", lambda config: deepcopy(inputs))
    monkeypatch.setattr(training, "prepare", lambda config, out=None: deepcopy(prepared))
    monkeypatch.setattr(training, "artifact_receipt", lambda config: {})
    monkeypatch.setattr(training, "protocol_receipt", lambda protocol: {})
    monkeypatch.setattr(training, "build_runner", build)
    monkeypatch.setattr(training, "EXPECTED_INITIAL_WRITER_SHA256", initial_hash)
    monkeypatch.setattr(training, "evaluate_plan", evaluate)
    monkeypatch.setattr(training, "evaluate_raw_validation", evaluate_raw)
    yield dict(config=config, inputs=inputs, created=created, evaluations=evaluations,
               initial_hash=initial_hash, build=build)
    for runner in created:
        runner.close()
    torch.set_num_threads(before_threads)


def test_five_real_updates_match_three_then_resume_and_validation_selection(tmp_path, course):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    direct = training.run_training(course["config"], full, val_every=2, checkpoint_every=3)
    interrupted = training.run_training(course["config"], resumed, stop_after_step=3,
                                        val_every=2, checkpoint_every=3)
    assert interrupted["step"] == 3 and interrupted["status"] == "interrupted"
    assert not (resumed / "validation" / "step_000003").exists()
    done = training.run_training(course["config"], resumed, resume=resumed / "step_000003.pt",
                                 stop_after_step=5, val_every=2, checkpoint_every=3)
    assert direct["step"] == done["step"] == 5
    assert direct["status"] == done["status"] == "complete"
    assert without_timing(log_rows(full)) == without_timing(log_rows(resumed))
    rows = log_rows(full)
    assert [row["update_kind"] for row in rows] == ["qa"] * 4 + ["raw_lm"]
    assert [row["questions"][0]["action_gradient_audited"] for row in rows[:4]] == [True, False, True, False]
    assert rows[-1]["episode_ids"] == ["article"]
    first, second = read_bundle(full / "final.pt"), read_bundle(resumed / "final.pt")
    for key in ("writer", "optimizer", "rng"):
        assert_same(first[key], second[key])
    assert read_bundle(full / "initial.pt")["writer_sha256"] == course["initial_hash"]
    selection = json.loads((resumed / "selection.json").read_bytes())
    assert [row["step"] for row in selection["history"]] == [2, 4, 5]
    assert [row["best_updated"] for row in selection["history"]] == [True, False, True]
    assert selection["best_step"] == 5 and selection["best_score"] == .6
    assert (resumed / "best.pt").read_bytes() == (resumed / "step_000005.pt").read_bytes()
    assert [row["step"] for row in second["ledger"]["raw_validation"]] == [2, 4, 5]
    assert len(course["created"]) == 3
    for runner in course["created"]:
        assert runner.writer.training is True
        assert all(not p.requires_grad and p.grad is None for p in runner.pilot.base.parameters())


def test_recovery_preserves_uncommitted_tail_and_future_artifacts(tmp_path, course):
    out = tmp_path / "run"
    training.run_training(course["config"], out, stop_after_step=3, val_every=2, checkpoint_every=3)
    prefix = (out / "train.jsonl").read_bytes()
    tail = b'{"step":4,"uncommitted":true}\n{"step":'
    (out / "train.jsonl").write_bytes(prefix + tail)
    future = {"step_000004.pt": b"uncommitted checkpoint", "best.pt": b"uncommitted winner",
              "selection.json": b'{"uncommitted":true}',
              "validation/step_000004/summary.json": b"uncommitted QA",
              "raw_validation/step_000004/summary.json": b"uncommitted raw"}
    for relative, data in future.items():
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    training.run_training(course["config"], out, resume=out / "step_000003.pt", stop_after_step=5,
                          val_every=2, checkpoint_every=3)
    assert (out / "train.jsonl").read_bytes().startswith(prefix)
    assert [row["step"] for row in log_rows(out)] == [1, 2, 3, 4, 5]
    recoveries = [path for path in (out / "recovery").iterdir() if path.is_dir()]
    assert len(recoveries) == 1
    recovered = recoveries[0]
    assert (recovered / "uncommitted-train.jsonl").read_bytes() == tail
    for relative, data in future.items():
        assert (recovered / relative).read_bytes() == data
    saved = read_bundle(out / "final.pt")
    digest = hashlib.sha256(b"").digest()
    for line in (out / "train.jsonl").read_bytes().splitlines(keepends=True):
        digest = hashlib.sha256(digest + line).digest()
    assert saved["ledger"]["history_sha256"] == digest.hex()
    assert saved["ledger"]["history_bytes"] == (out / "train.jsonl").stat().st_size


def test_corrupt_committed_evidence_is_rejected_before_loading_or_recovery(tmp_path, course, monkeypatch):
    source = tmp_path / "source"
    training.run_training(course["config"], source, stop_after_step=3, val_every=2, checkpoint_every=3)
    changes = {
        "prefix": lambda out: (out / "train.jsonl").write_bytes(b" " + (out / "train.jsonl").read_bytes()),
        "shortened": lambda out: (out / "train.jsonl").write_bytes(b""),
        "qa_outputs": lambda out: (out / "validation/step_000002/outputs.jsonl").write_bytes(b"changed"),
        "qa_summary": lambda out: (out / "validation/step_000002/summary.json").write_bytes(b"{}"),
        "raw_summary": lambda out: (out / "raw_validation/step_000002/summary.json").write_bytes(b"{}"),
        "ledger": lambda out: alter_checkpoint(out / "step_000003.pt",
            lambda saved: saved["ledger"].__setitem__("target_tokens", saved["ledger"]["target_tokens"] + 1)),
        "selection": lambda out: alter_checkpoint(out / "step_000003.pt",
            lambda saved: saved["ledger"]["selection"].__setitem__("best_score", .9)),
    }
    for name, tamper in changes.items():
        out = tmp_path / name
        shutil.copytree(source, out)
        tamper(out)
        runner, _ = course["build"](course["config"])
        optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad], lr=3e-4)
        before_writer = tensor_hash(runner.writer.state_dict().items())
        before_optimizer = _content_sha256(optimizer.state_dict())
        before_rng = (random.getstate(), torch.get_rng_state().clone())
        contract = json.loads((out / "method_contract.json").read_bytes())
        with pytest.raises((ValueError, KeyError, json.JSONDecodeError)):
            training.restore_training_checkpoint(out / "step_000003.pt", runner, optimizer,
                contract=contract, schedule=course["inputs"][2], out=out)
        assert tensor_hash(runner.writer.state_dict().items()) == before_writer
        assert _content_sha256(optimizer.state_dict()) == before_optimizer
        assert random.getstate() == before_rng[0] and torch.equal(torch.get_rng_state(), before_rng[1])
        assert not (out / "recovery").exists()


def test_validation_exception_restores_rng_mode_and_signal_handlers(tmp_path, course, monkeypatch):
    observed = {}
    original_update = training.train_update

    def update(*args, **kwargs):
        result = original_update(*args, **kwargs)
        observed["rng"] = (random.getstate(), torch.get_rng_state().clone())
        return result

    def fail(runner, *args, **kwargs):
        assert runner.writer.training is False
        random.random()
        torch.rand(5)
        runner.writer.train(True)
        raise RuntimeError("validation interrupted")

    monkeypatch.setattr(training, "train_update", update)
    monkeypatch.setattr(training, "evaluate_plan", fail)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(RuntimeError, match="validation interrupted"):
        training.run_training(course["config"], tmp_path / "run", val_every=2, checkpoint_every=3)
    assert random.getstate() == observed["rng"][0]
    assert torch.equal(torch.get_rng_state(), observed["rng"][1])
    assert course["created"][-1].writer.training is True
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_stop_signal_commits_current_update_and_restores_handlers(tmp_path, course, monkeypatch, stop_signal):
    original = training.train_update
    calls = 0

    def request_during_update(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            signal.getsignal(stop_signal)(stop_signal, None)
        return result

    monkeypatch.setattr(training, "train_update", request_during_update)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    out = tmp_path / "run"
    result = training.run_training(course["config"], out, val_every=2, checkpoint_every=3)
    assert result["status"] == "interrupted" and result["step"] == 1
    assert [row["step"] for row in log_rows(out)] == [1]
    assert read_bundle(out / "step_000001.pt")["curriculum_cursor"] == 1
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


@pytest.mark.parametrize("options", [dict(val_every=0), dict(val_every=True),
    dict(checkpoint_every=0), dict(stop_after_step=0), dict(stop_after_step=True),
    dict(stop_after_step=6), dict(stop_after_step=48323)])
def test_invalid_run_bounds_fail_before_model_construction(tmp_path, course, options):
    with pytest.raises(ValueError):
        training.run_training(course["config"], tmp_path / "run", **options)
    assert not course["created"]


def test_initial_writer_identity_and_wrong_resume_arm_are_rejected(tmp_path, course, monkeypatch):
    monkeypatch.setattr(training, "EXPECTED_INITIAL_WRITER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="initial"):
        training.run_training(course["config"], tmp_path / "wrong-initial")
    assert not (tmp_path / "wrong-initial" / "initial.pt").exists()
    monkeypatch.setattr(training, "EXPECTED_INITIAL_WRITER_SHA256", course["initial_hash"])
    out = tmp_path / "run"
    training.run_training(course["config"], out, stop_after_step=1)
    with pytest.raises(ValueError):
        training.run_training({**course["config"], "arm": "X", "readout_arm": "X"}, out,
                              resume=out / "step_000001.pt", stop_after_step=3)
    assert [row["step"] for row in log_rows(out)] == [1]


def test_audit_carries_raw_checkpoint_boundary_and_unapplied_stage():
    qa = dict(update_kind="qa", stage_index=2)
    raw = dict(update_kind="raw_lm", stage_index=2)
    schedule = dict(entries=[qa, qa, qa, qa, raw, qa])
    ledger = dict(audited_stages=[2])
    assert not training.qa_gradient_audit_due(schedule, 3, qa, ledger, 5)
    assert not training.qa_gradient_audit_due(schedule, 4, raw, ledger, 5)
    assert training.qa_gradient_audit_due(schedule, 5, qa, ledger, 5)
    assert training.qa_gradient_audit_due(schedule, 0, qa, {"audited_stages": []}, 5)


def test_frozen_backbone_version_guard_detects_inplace_change(tmp_path, course, monkeypatch):
    original = training.train_update

    def mutate_backbone(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        with torch.no_grad():
            next(runner.pilot.base.parameters()).add_(1)
        return result

    monkeypatch.setattr(training, "train_update", mutate_backbone)
    with pytest.raises(RuntimeError, match="backbone"):
        training.run_training(course["config"], tmp_path / "run", stop_after_step=1)


def test_target_preflight_rejects_overlong_targets_before_initial_checkpoint(tmp_path, course, monkeypatch):
    inputs = deepcopy(course["inputs"])
    inputs[0][0]["questions"][0]["answer"] = "long" * 100
    monkeypatch.setattr(training, "load_inputs", lambda config: inputs)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="target|token|length"):
        training.run_training(course["config"], out, stop_after_step=1)
    assert not (out / "initial.pt").exists()


def test_no_gradient_steps_preserve_writer_and_pending_stage_audits(tmp_path, course, monkeypatch):
    inputs = deepcopy(course["inputs"])
    inputs[0][0]["blocks"] = []
    monkeypatch.setattr(training, "load_inputs", lambda config: inputs)
    out = tmp_path / "run"
    result = training.run_training(course["config"], out, stop_after_step=3,
                                   val_every=2, checkpoint_every=3)
    assert result["ledger"]["audited_stages"] == []
    assert result["ledger"]["optimizer_steps"] == 0
    assert result["ledger"]["skipped_no_gradient_updates"] == 3
    rows = log_rows(out)
    assert all(row["questions"][0]["action_gradient_audited"] for row in rows)
    assert all(not row["optimizer_step_applied"] for row in rows)
    first, last = read_bundle(out / "initial.pt"), read_bundle(out / "final.pt")
    assert_same(first["writer"], last["writer"])
    assert_same(first["optimizer"], last["optimizer"])


def test_stop_signal_during_progress_publication_saves_current_cursor(tmp_path, course, monkeypatch):
    original_print = builtins.print
    signalled = False

    def request_after_checkpoint_decision(*args, **kwargs):
        nonlocal signalled
        if not signalled and args and isinstance(args[0], str) and '"update_kind"' in args[0]:
            signalled = True
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return original_print(*args, **kwargs)

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(builtins, "print", request_after_checkpoint_decision)
    out = tmp_path / "run"
    result = training.run_training(course["config"], out, val_every=1024, checkpoint_every=3)
    assert signalled and result["status"] == "interrupted" and result["step"] == 1
    assert [row["step"] for row in log_rows(out)] == [1]
    assert json.loads((out / "latest.json").read_bytes()) == {"checkpoint": "step_000001.pt", "cursor": 1}
    assert (out / "final.pt").read_bytes() == (out / "step_000001.pt").read_bytes()
    assert read_bundle(out / "final.pt")["curriculum_cursor"] == 1
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def test_recovery_archives_corrupt_mutable_publications(tmp_path, course):
    out = tmp_path / "run"
    training.run_training(course["config"], out, stop_after_step=3, val_every=2, checkpoint_every=3)
    corrupt = {"selection.json": b'{"truncated":', "summary.json": b'{"unfinished":',
               "final.pt": b"interrupted mutable checkpoint publication"}
    for name, data in corrupt.items():
        (out / name).write_bytes(data)
    result = training.run_training(course["config"], out, resume=out / "step_000003.pt",
                                   stop_after_step=5, val_every=2, checkpoint_every=3)
    assert result["status"] == "complete" and result["step"] == 5
    recoveries = [path for path in (out / "recovery").iterdir() if path.is_dir()]
    assert len(recoveries) == 1
    for name, data in corrupt.items():
        assert (recoveries[0] / name).read_bytes() == data
    assert read_bundle(out / "final.pt")["step"] == 5
    assert json.loads((out / "summary.json").read_bytes())["step"] == 5
    assert json.loads((out / "selection.json").read_bytes())["best_step"] == 5


def test_resume_completed_checkpoint_repairs_stale_latest_without_replaying(tmp_path, course):
    out = tmp_path / "run"
    training.run_training(course["config"], out, val_every=2, checkpoint_every=3)
    committed_log = (out / "train.jsonl").read_bytes()
    committed_checkpoint = (out / "step_000005.pt").read_bytes()
    evaluations = list(course["evaluations"])
    dump(out / "latest.json", {"checkpoint": "step_000003.pt", "cursor": 3})
    result = training.run_training(course["config"], out, resume=out / "step_000005.pt",
                                   val_every=2, checkpoint_every=3)
    assert result["status"] == "complete" and result["step"] == 5
    assert (out / "train.jsonl").read_bytes() == committed_log
    assert (out / "step_000005.pt").read_bytes() == committed_checkpoint
    assert (out / "final.pt").read_bytes() == committed_checkpoint
    assert course["evaluations"] == evaluations
    assert json.loads((out / "latest.json").read_bytes()) == {"checkpoint": "step_000005.pt", "cursor": 5}


def test_public_api_start_and_cli_resume_share_canonical_saved_configuration(tmp_path, course, monkeypatch):
    from looped_delta_ngram.qwen8b.mean_slot import cli, data

    monkeypatch.chdir(tmp_path)
    raw_config = {key: value for key, value in course["config"].items() if key != "readout_arm"}
    raw_config["model"] = "relative-model"
    assert "inputs_manifest_sha256" not in raw_config and "architecture" not in raw_config
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    training.run_training(raw_config, full)
    training.run_training(raw_config, resumed, stop_after_step=3)
    saved_config = json.loads((resumed / "config.json").read_bytes())
    assert saved_config == data.canonical_config(raw_config)
    assert saved_config["model"] == str((tmp_path / "relative-model").resolve())
    assert saved_config["architecture"] == "mean_slot"
    assert len(saved_config["inputs_manifest_sha256"]) == len(saved_config["joint_inputs_manifest_sha256"]) == 64
    result = cli.main(["train", "--out", str(resumed), "--resume", str(resumed / "step_000003.pt"),
                       "--stop-after-step", "5"])
    assert result["status"] == "complete" and result["step"] == 5
    assert without_timing(log_rows(full)) == without_timing(log_rows(resumed))
    expected, actual = read_bundle(full / "final.pt"), read_bundle(resumed / "final.pt")
    for key in ("writer", "optimizer", "rng"):
        assert_same(expected[key], actual[key])
    assert raw_config["model"] == "relative-model" and "inputs_manifest_sha256" not in raw_config


def test_public_api_rejects_an_unrecognized_architecture(tmp_path, course):
    with pytest.raises(ValueError, match="method|architecture"):
        training.run_training({**course["config"], "architecture": "wrong_architecture"},
                              tmp_path / "wrong-architecture", stop_after_step=1)
    assert not course["created"]

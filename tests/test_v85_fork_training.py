"""V8.5 identity, prepare/execute reuse and terminal dispatch CPU checks."""
import builtins
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

import v7_runtime
import v8_fork_training as v8
import v85_fork_training as fork
import v85_write as write
import eval_v85_terminal as terminal
from looped_delta_ngram.memory.next_token import event_successor_features as original


def base_contract(mode="control", *, updates=12288):
    return {"schema": "v8_final_r_fork_v3", "fork_mode": mode,
        "parent_step": 48322, "seed": 17, "requested_updates": 12288,
        "updates": updates, "shortfall_updates": 12288-updates,
        "source_sha256": "legacy-source-sha", "tail_slice": [48322-updates, 48322],
        "new_global_step_range": [48323, 48322+updates],
        "final_stage": {"index": 0, "name": "continuous_qa_raw",
            "available_updates": 48322, "original_first_step": 1,
            "original_last_step": 48322}, "device": "cpu"}


def fake_source():
    return {"sha256": "new-source-sha", "files": {"scripts/v85_write.py": "new"},
            "legacy_v8": {"sha256": "legacy-source-sha", "files": {"old": "unchanged"}}}


def contract(mode="control_e", **kwargs):
    return fork.extend_contract(base_contract(fork.reader_mode(mode), **kwargs), fake_source(), mode)


def metadata(value):
    return {"fork_contract": value, "fork_contract_sha256": v8.v7.canonical(value),
        "fork_mode": value["fork_mode"], "fork_updates": value["updates"],
        "fork_expected_updates": value["updates"], "step": 48322+value["updates"]}


@pytest.mark.parametrize("mode,reader", [("control_e", "control"), ("v85", "v8")])
def test_contract_keeps_exact_legacy_identity_and_distinguishes_writer(mode, reader, monkeypatch):
    monkeypatch.setattr(fork, "source_identity", fake_source)
    value = contract(mode)
    assert fork.validate_contract(value) == value
    assert value["legacy_v8_contract"] == base_contract(reader)
    assert value["legacy_v8_contract_sha256"] == v8.v7.canonical(base_contract(reader))
    assert value["reader_mode"] == reader
    assert value["writer_identity"] == write.writer_identity()
    _, view = terminal.compatibility_metadata(metadata(value))
    assert view["fork_contract"] == value["legacy_v8_contract"]
    assert view["fork_mode"] == reader and view["v85_fork_mode"] == mode
    assert view["v85_fork_contract"] == value
    assert view["v85_writer_identity"] == value["writer_identity"]
    # A new schema is never passed unchecked through a legacy verifier.
    with pytest.raises(ValueError, match="hash-bound"):
        terminal.legacy.verify_terminal_update_contract(metadata(value))


@pytest.mark.parametrize("change", [
    lambda c: c.update(schema="v8_final_r_fork_v3"),
    lambda c: c.update(fork_mode="control"),
    lambda c: c.update(reader_mode="v8"),
    lambda c: c["writer_identity"].update(feature_mode="first_input_then_output"),
    lambda c: c.update(source_sha256="wrong"),
    lambda c: c.update(m=.2),
    lambda c: c["legacy_v8_contract"].update(seed=18),
])
def test_reject_wrong_schema_arm_writer_recipe_and_sources(change, monkeypatch):
    monkeypatch.setattr(fork, "source_identity", fake_source)
    value = contract()
    change(value)
    with pytest.raises(ValueError):
        fork.validate_contract(value)


def test_source_identity_preserves_all_old_hashes_and_rejects_unapproved_v8(monkeypatch, tmp_path):
    old = v8.source_identity()
    # V8.5 can still inspect a frozen V8 bundle. The current train_v8.py
    # launches the clean model and cannot serve as that historical entry.
    with pytest.raises(ValueError, match="approved vectorized"):
        fork.source_identity()
    old["files"].update(fork.APPROVED_V8)
    old["sha256"] = v8.v7.canonical(old["files"])
    monkeypatch.setattr(v8, "source_identity", lambda: old)
    extra = tmp_path / "eval_v85_first_place.py"
    extra.write_text("# test-only evaluator identity\n", encoding="utf-8")
    monkeypatch.setattr(fork.importlib.util, "find_spec", lambda name: SimpleNamespace(origin=str(extra)))
    actual = fork.source_identity()
    assert actual["legacy_v8"] == old
    assert all(actual["files"][name] == digest for name, digest in old["files"].items())
    assert actual["additional_legacy_dependencies"]["files"] == fork.APPROVED_LEGACY_HELPERS
    assert all(actual["files"][name] == digest
               for name, digest in fork.APPROVED_LEGACY_HELPERS.items())
    assert actual["files"]["scripts/v85_write.py"] == write.writer_identity()["source_sha256"]
    changed = copy.deepcopy(old)
    changed["files"]["scripts/v8_readout.py"] = "stale"
    monkeypatch.setattr(v8, "source_identity", lambda: changed)
    with pytest.raises(ValueError, match="approved vectorized"):
        fork.source_identity()


def test_legacy_helper_closure_rejects_missing_and_changed_files(tmp_path):
    with pytest.raises(ValueError, match="helper is missing"):
        fork.legacy_helper_identity(root=tmp_path)
    for name in fork.APPROVED_LEGACY_HELPERS:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(v8.v7.ROOT) / name).read_bytes())
    identity = fork.legacy_helper_identity(root=tmp_path)
    assert identity["files"] == fork.APPROVED_LEGACY_HELPERS
    assert identity["sha256"] == v8.v7.canonical(fork.APPROVED_LEGACY_HELPERS)
    for name in fork.APPROVED_LEGACY_HELPERS:
        target = tmp_path / name
        original = target.read_bytes()
        target.write_bytes(original + b"\n# unexpected change\n")
        with pytest.raises(ValueError, match="differs from the prior run"):
            fork.legacy_helper_identity(root=tmp_path)
        target.write_bytes(original)


def test_prepare_calls_original_parent_verifier_and_never_builds_model(monkeypatch):
    calls = []
    verifier = v8.verify_parent_sources
    original_prepare = v8.prepare

    def old_prepare(args):
        assert args.fork_mode == "control"
        assert v8.verify_parent_sources is verifier
        calls.append(args.fork_mode)
        return {"contract": base_contract(), "source": fake_source()["legacy_v8"], "config": {}}

    monkeypatch.setattr(v8, "prepare", old_prepare)
    monkeypatch.setattr(fork, "source_identity", fake_source)
    monkeypatch.setattr(v8.v7, "build_runner", lambda *a, **k: pytest.fail("preparation loaded a model"))
    args = SimpleNamespace(fork_mode="control_e")
    prepared = fork.prepare(args)
    assert calls == ["control"] and args.fork_mode == "control_e"
    assert prepared["contract"]["fork_mode"] == "control_e"
    assert v8.verify_parent_sources is verifier
    # The adapter wraps rather than replacing the real preparation function.
    assert "verify_parent_sources" in original_prepare.__code__.co_names


def test_checkpoint_refuses_legacy_wrong_arm_and_wrong_cursor():
    value = contract()
    saved = {"schema": fork.SCHEMA, "fork_contract": value,
        "fork_contract_sha256": v8.v7.canonical(value), "readout_arm": "R",
        "fork_cursor": 12288, "step": 60610, "ledger": {"attempted_updates": 12288}}
    assert fork.validate_checkpoint(saved, value) is saved
    for field, replacement in (("schema", v8.SCHEMA), ("fork_cursor", 1024),
                                ("readout_arm", "X"), ("fork_contract", contract("v85"))):
        with pytest.raises(ValueError):
            fork.validate_checkpoint({**saved, field: replacement}, value)


def test_parser_allows_only_new_arms_and_preserves_original_parser():
    def modes(parser):
        return next(a.choices for a in parser._actions if a.dest == "fork_mode")
    assert tuple(modes(fork.parser())) == ("control_e", "v85")
    assert tuple(modes(v8.parser())) == ("control", "v8")


class TinyExecutionRunner:
    def __init__(self):
        self.writer = torch.nn.Linear(2, 2)
        base = torch.nn.Linear(2, 2)
        base.requires_grad_(False)
        self.pilot = SimpleNamespace(base=base)
        self.memory = SimpleNamespace(next_token_feature="first_input_then_output",
            write_mode="fixed_bias_corrected_ema", fixed_ema_alpha=.99)
        self.readout_arm = "R"
        self.closed = False

    def close(self):
        self.closed = True


def test_original_execute_bytecode_uses_private_terminal_import_and_restores(tmp_path, monkeypatch):
    # One CPU synthetic update traverses the *actual* old execute code, atomic
    # checkpoints and once marker. No model weights or GPU are loaded.
    value = contract(updates=1)
    value["out"] = str(tmp_path)
    runner = TinyExecutionRunner()
    monkeypatch.setattr(v8.v7, "build_runner", lambda config: (runner, {}))
    imported = []

    def evaluator(actual_runner, worlds, plan, out, actual_metadata):
        write.assert_input_only_active()
        assert actual_runner is runner
        assert actual_metadata["fork_contract"] == value
        assert actual_metadata["fork_mode"] == "control"
        assert (tmp_path / "validation_started.json").is_file()
        imported.append(actual_metadata)
        return {"complete": True}

    execution = fork.execution_function(value, evaluator)
    assert execution.__code__ is v8.execute.__code__
    assert execution.__globals__ is not v8.execute.__globals__
    assert execution.__builtins__ is not v8.execute.__builtins__
    assert v8.execute.__builtins__["__import__"] is builtins.__import__
    local_v7 = SimpleNamespace(**vars(execution.__globals__["v7"]))
    local_v7.empty_task_ledger = lambda: {}
    local_v7.record_task_update = lambda ledger, row: None
    steps = []

    def update(*args, **kwargs):
        write.assert_input_only_active()
        steps.append(1)
        return {"optimizer_step_applied": True, "target_tokens": 1}

    execution = v8.v7._local_function(execution, {
        "v7": local_v7, "restore_writer_optimizer": lambda actual, saved:
            torch.optim.AdamW(actual.writer.parameters(), lr=3e-4, weight_decay=.01),
        "restore_rng_for_device": lambda *a, **k: None,
        "reset_diagnostic_window": lambda *a: None,
        "diagnostic_window": lambda *a: None,
        "scheduled_function": lambda mode: update,
        "begin_update_timing": lambda *a: 0,
        "end_update_timing": lambda *a: (.01, None),
    })
    digest = v8.v7.canonical(value)
    v8.publish(tmp_path / "preparation.json", {"contract_sha256": digest})
    args = SimpleNamespace(out=tmp_path, prepared_contract_sha256=digest,
        resume_fork=None, device="cpu", fork_mode="control", fork_checkpoint_sha256="parent")
    prepared = {"contract": value, "config": {}, "saved": {"rng": {}},
        "worlds": [], "raw": {"train": []}, "manifest": {"dataset_sha256": "dataset"},
        "drift": {}, "val_plan": {}, "tail": [{"step": 48322, "update_kind": "qa"}]}
    with write.input_only_writes():
        execution(args, prepared)
    assert steps == [1] and len(imported) == 1 and runner.closed
    assert v7_runtime.event_successor_features is original
    saved = torch.load(tmp_path / "checkpoints/step_000001.pt", weights_only=False)
    assert saved["schema"] == fork.SCHEMA and saved["fork_contract"] == value
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["schema"] == fork.SCHEMA
    with write.input_only_writes(), pytest.raises(RuntimeError, match="already attempted"):
        execution(args, prepared)
    assert steps == [1] and len(imported) == 1


def test_terminal_wrapper_restores_scope_and_passes_writer_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "source_identity", fake_source)
    value = contract()
    runner = TinyExecutionRunner()
    fork.bind_runner(runner, value)
    calls = []

    def legacy_eval(runner, worlds, plan, out, view):
        write.assert_input_only_active()
        assert view["v85_fork_contract"] == value
        Path(out).mkdir()
        calls.append("legacy")
        return {"validation_calls": 1}

    def extra_eval(runner, worlds, plan, out, extra_metadata):
        write.assert_input_only_active()
        assert extra_metadata["writer_identity"] == value["writer_identity"]
        assert not runner.writer.training
        calls.append("extra")
        return {"questions": 1}

    monkeypatch.setattr(terminal.legacy, "evaluate_fork_terminal", legacy_eval)
    monkeypatch.setitem(sys.modules, "eval_v85_first_place",
        SimpleNamespace(evaluate_terminal_oracle_first_place=extra_eval))
    result = terminal.evaluate_fork_terminal(runner, [], {}, tmp_path / "terminal", metadata(value))
    assert calls == ["legacy", "extra"] and runner.writer.training
    assert result["fork_mode"] == "control_e"
    assert (tmp_path / "terminal/v85_summary.json").is_file()
    assert v7_runtime.event_successor_features is original


def test_evaluation_loader_binds_checkpoint_and_restores_after_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(fork, "source_identity", fake_source)
    parent = tmp_path / "parent"
    parent.mkdir()
    v8.publish(parent / "config.json", {})
    v8.publish(parent / "method_contract.json", {"sources": {"scripts/old.py": "old"}})
    source_check = {"verified_files": {"scripts/old.py": "old"}}
    monkeypatch.setattr(v8, "verify_parent_sources", lambda *a: source_check)
    base = {**base_contract(), "out": str(tmp_path / "fork"), "parent_run": str(parent),
        "parent_config_sha256": v8.file_sha(parent / "config.json"),
        "parent_contract_sha256": v8.file_sha(parent / "method_contract.json"),
        "parent_source_verification": source_check}
    value = fork.extend_contract(base, fake_source(), "control_e")
    checkpoint = Path(value["out"]) / "checkpoints" / "step_012288.pt"
    checkpoint.parent.mkdir(parents=True)
    runner = TinyExecutionRunner()
    weights = copy.deepcopy(runner.writer.state_dict())
    with torch.no_grad():
        runner.writer.weight.add_(1.)
    saved = {"schema": fork.SCHEMA, "fork_contract": value,
        "fork_contract_sha256": v8.v7.canonical(value), "readout_arm": "R",
        "fork_cursor": 12288, "step": 60610, "ledger": {"attempted_updates": 12288},
        "writer": weights}
    torch.save(saved, checkpoint)
    monkeypatch.setattr(v8.v7, "build_runner", lambda config: (runner, {}))
    prepared = {"contract": value, "config": {}, "saved": {"writer": weights}}
    with pytest.raises(LookupError):
        with fork.loaded_fork_runner(prepared, checkpoint, checkpoint_sha256=v8.file_sha(checkpoint)) as loaded:
            assert loaded is runner
            fork.assert_runner_identity(loaded, value)
            assert not loaded.writer.training
            assert all(torch.equal(loaded.writer.state_dict()[key], tensor) for key, tensor in weights.items())
            raise LookupError("evaluation aborted")
    assert runner.closed and v7_runtime.event_successor_features is original
    with pytest.raises(ValueError, match="SHA256"):
        with fork.loaded_fork_runner(prepared, checkpoint, checkpoint_sha256="wrong"):
            pytest.fail("incorrect checkpoint was loaded")

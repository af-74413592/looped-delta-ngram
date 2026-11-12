"""CPU checks of the V7.5 training/configuration and checkpoint boundary."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v7_curriculum as training
import v7_runtime as runtime
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v6_runtime import tiny_runner
from test_v7_curriculum_training import argv, inputs, protocol_file


FEATURE = "first_input_then_output"


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner(feature=FEATURE):
    runner = tiny_runner("R")
    runner.memory.frequencies = KeyFrequency(1, {})
    try:
        return runtime.attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema",
                                 next_token_feature=feature)
    except BaseException:
        runner.close()
        raise


@pytest.fixture
def runner():
    value = make_runner()
    try:
        yield value
    finally:
        value.close()


def configuration(feature=FEATURE):
    return {"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": .99,
            "next_token_feature": feature}


def test_contract_preserves_fixed_ema_and_rejects_semantic_changes():
    old = training.v7_protocol_contract(configuration("none"))
    new = training.v7_protocol_contract(configuration())
    assert new["schema"] == runtime.V75_RUNTIME_SCHEMA
    assert new["next_token_feature"] == FEATURE
    assert new["next_token_semantics"] == runtime.NEXT_TOKEN_SEMANTICS
    assert training.validate_runtime_contract(copy.deepcopy(new)) == new
    remaining = {key: value for key, value in new.items()
                 if key not in ("schema", "next_token_feature", "next_token_semantics")}
    assert remaining == {key: value for key, value in old.items() if key != "schema"}
    changed = copy.deepcopy(new)
    changed["next_token_semantics"]["unapproved_change"] = True
    with pytest.raises(ValueError, match="fixed EMA runtime semantics"):
        training.validate_runtime_contract(changed)
    with pytest.raises(ValueError):
        training.v7_protocol_contract({"next_token_feature": FEATURE})


def test_prepare_only_records_feature_without_loading_model(tmp_path, monkeypatch):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    frozen_schedule = paths["schedule"].read_bytes()
    monkeypatch.setattr(training, "build_runner", lambda *a, **k: pytest.fail("prepare loaded a model"))
    out = tmp_path / "prepared_v75"
    training.main(argv(paths, out) + ["--protocol", str(protocol), "--prepare-only",
        "--write-mode", "fixed_bias_corrected_ema", "--next-token-feature", FEATURE])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["v7_runtime"] == training.v7_protocol_contract(configuration())
    assert summary["updates"] == 9 and summary["question_exposures"] == 36
    assert summary["weights_loaded"] is False and summary["gpu_preflight_passed"] is False
    assert paths["schedule"].read_bytes() == frozen_schedule
    assert not list(out.glob("*.pt"))


@pytest.mark.parametrize("mode", [[], ["--write-mode", "learned_simplex"]])
def test_cli_rejects_feature_without_fixed_ema(tmp_path, monkeypatch, mode):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    monkeypatch.setattr(training, "build_runner", lambda *a, **k: pytest.fail("invalid mode loaded a model"))
    with pytest.raises(SystemExit):
        training.main(argv(paths, tmp_path / "rejected") + ["--protocol", str(protocol),
            "--prepare-only", "--next-token-feature", FEATURE] + mode)


def test_initialization_binds_projection_semantics_and_excludes_backbone(runner):
    receipt = training.initialization_receipt(runner)
    projection = runner.writer.next_token_projection
    config = runner.writer.config
    assert receipt["schema"] == runtime.V75_INITIALIZATION_SCHEMA
    assert receipt["next_token_added_parameters"] == (config.hidden_size + 1) * config.writer_width
    assert receipt["next_token_semantics"] == runtime.NEXT_TOKEN_SEMANTICS
    assert receipt["v6_common_sha256"] == receipt["v7_common_sha256"]
    assert projection.bias is None and projection.weight.requires_grad
    assert torch.count_nonzero(projection.weight) == 0
    backbone = {id(parameter) for parameter in runner.pilot.base.parameters()}
    assert not backbone.intersection(id(parameter) for parameter in runner.writer.parameters())
    assert not any("lm_head" in name or "embed_tokens" in name for name in runner.writer.state_dict())
    runner.memory.initialization_receipt["next_token_added_parameters"] += 1
    with pytest.raises(ValueError, match="V7.5 runtime"):
        training.initialization_receipt(runner)


def test_initialization_checks_zero_branch_and_full_hash(runner):
    receipt = runner.memory.initialization_receipt
    with torch.no_grad():
        runner.writer.next_token_projection.weight[0, 0] = .1
    receipt["v7_full_sha256"] = training.tensor_hash(runner.writer.state_dict().items())
    with pytest.raises(ValueError, match="zero-initialized target-only"):
        training.initialization_receipt(runner)
    with torch.no_grad():
        runner.writer.next_token_projection.weight.zero_()
    with pytest.raises(ValueError, match="declared initialization"):
        training.initialization_receipt(runner)


def test_checkpoint_roundtrip_keeps_new_parameter_and_optimizer_state(tmp_path, runner):
    contract = {"schema": training.SCHEMA, "v7_runtime": training.v7_protocol_contract(configuration())}
    optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad], lr=3e-4)
    projection = runner.writer.next_token_projection
    probe = torch.arange(2 * projection.in_features, dtype=torch.float32).reshape(2, -1) / 10
    projection(probe).sum().backward()
    optimizer.step()
    assert torch.count_nonzero(projection.weight)
    ledger = {"attempted_updates": 1, "optimizer_steps": 1}
    path = tmp_path / "v75.pt"
    training.save_checkpoint(path, runner, optimizer, contract=contract, cursor=1, ledger=ledger)
    other = make_runner()
    try:
        training.initialization_receipt(other)
        restored_optimizer = torch.optim.AdamW([p for p in other.writer.parameters() if p.requires_grad], lr=3e-4)
        cursor, restored_ledger = training.restore_checkpoint(path, other, restored_optimizer, contract)
        assert cursor == 1 and restored_ledger == ledger
        assert training.tensor_hash(other.writer.state_dict().items()) == training.tensor_hash(runner.writer.state_dict().items())
        old_state = optimizer.state[projection.weight]
        new_state = restored_optimizer.state[other.writer.next_token_projection.weight]
        assert old_state.keys() == new_state.keys()
        for key in old_state:
            torch.testing.assert_close(old_state[key], new_state[key], atol=0, rtol=0)
        changed = copy.deepcopy(contract)
        changed["v7_runtime"] = training.v7_protocol_contract(configuration("none"))
        with pytest.raises(ValueError, match="resume architecture"):
            training.restore_checkpoint(path, other, restored_optimizer, changed)
    finally:
        other.close()


def test_legacy_checkpoint_cannot_silently_fill_new_branch(runner):
    legacy = make_runner("none")
    try:
        with pytest.raises(RuntimeError, match="next_token_projection"):
            runner.writer.load_state_dict(legacy.writer.state_dict(), strict=True)
        with pytest.raises(RuntimeError, match="next_token_projection"):
            legacy.writer.load_state_dict(runner.writer.state_dict(), strict=True)
    finally:
        legacy.close()


@pytest.mark.parametrize("feature", [None, "none", FEATURE])
def test_saved_config_and_training_description_match_enabled_mode(tmp_path, monkeypatch, feature):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    manifests = {}
    for name in ("frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration"):
        manifests[name] = tmp_path / (name + ".json")
        manifests[name].write_text("{}", encoding="utf-8")
    built = []
    def build(config):
        built.append(copy.deepcopy(config))
        return make_runner(config.get("next_token_feature", "none")), {}
    monkeypatch.setattr(training, "build_runner", build)
    monkeypatch.setattr(training.readout, "preflight_targets", lambda *a, **k: {})
    monkeypatch.setattr(training, "source_fingerprints", lambda: {"test": "fixed"})
    original_save = training.save_checkpoint
    class InitialSaved(Exception):
        pass
    def save_and_stop(*args, **kwargs):
        original_save(*args, **kwargs)
        raise InitialSaved
    monkeypatch.setattr(training, "save_checkpoint", save_and_stop)
    out = tmp_path / "saved"
    options = argv(paths, out) + ["--protocol", str(protocol), "--model", "tiny",
                                "--write-mode", "fixed_bias_corrected_ema"]
    for name, path in manifests.items():
        options += ["--" + name.replace("_", "-"), str(path)]
    if feature is not None:
        options += ["--next-token-feature", feature]
    with pytest.raises(InitialSaved):
        training.main(options)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    contract = json.loads((out / "method_contract.json").read_text(encoding="utf-8"))
    saved = torch.load(out / "initial.pt", map_location="cpu", weights_only=False)
    assert config == built[0]
    assert saved["method_contract"] == contract
    if feature == FEATURE:
        assert config["next_token_feature"] == FEATURE
        assert contract["v7_runtime"]["schema"] == runtime.V75_RUNTIME_SCHEMA
        assert "zero-initialized target-only" in contract["initialization"]
        assert "next_token_projection is trainable" in contract["trainable"]
        assert "next_token_projection.weight" in saved["writer"]
    else:
        assert "next_token_feature" not in config
        assert "next_token_feature" not in contract["v7_runtime"]
        assert "V7.5" not in contract["initialization"]
        assert "next_token_projection.weight" not in saved["writer"]

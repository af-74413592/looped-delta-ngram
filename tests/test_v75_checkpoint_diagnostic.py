"""CPU checkpoint reconstruction through actual tiny Qwen/V7 writer objects.

Only the model/calibration file loader is replaced. Runtime contracts, source
hash checks, initialization verification, torch serialization and strict writer
loading remain the real diagnostic implementation. No GPU is accessed.
"""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_v7_slot_retention as diagnostic
import train_v7_curriculum as training
import v7_runtime as runtime
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v6_runtime import question, tiny_runner


MODES = {
    "learned": {},
    "fixed_ema": {"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": .99},
    "v75": {"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": .99,
            "next_token_feature": "first_input_then_output"},
}


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner(config):
    runner = tiny_runner(config["arm"])
    runner.memory.frequencies = KeyFrequency(1, {})
    try:
        runtime.attach_v7(
            runner, code_dim=4, write_mode=config.get("write_mode", "learned_simplex"),
            fixed_ema_alpha=config.get("fixed_ema_alpha", .99),
            next_token_feature=config.get("next_token_feature", "none"))
        return runner
    except BaseException:
        runner.close()
        raise


class SavedDiagnostic:
    def __init__(self, folder, mode, arm):
        self.config_path = folder / "config.json"
        self.checkpoint_path = folder / "checkpoint.pt"
        # Reconstruct must explicitly replace this recorded device with CPU.
        self.config = {"arm": arm, "readout_arm": arm, "seed": 17,
                       "device": "cuda:7", **MODES[mode]}
        self.config_path.write_text(json.dumps(self.config, sort_keys=True), encoding="utf-8")
        runner = make_runner(self.config)
        try:
            self.pool_contract = {"schema": "tiny_cpu_bidirectional_pool_fixture",
                "baseline_tensor_sha256": training.tensor_hash([
                    ("baseline", runner.writer.excess_pool.baseline)])}
            self.checkpoint = {
                "schema": training.SCHEMA, "readout_arm": arm,
                "step": 13, "curriculum_cursor": 13,
                "method_contract": {
                    "config_sha256": training.file_sha(self.config_path), "readout_arm": arm,
                    "v7_runtime": training.v7_protocol_contract(self.config),
                    "pooling": copy.deepcopy(self.pool_contract),
                    "writer_initialization": training.initialization_receipt(runner),
                    "sources": {name: training.file_sha(ROOT / name) for name in (
                        "scripts/v7_runtime.py", "src/looped_delta_ngram/memory/next_token.py")},
                },
            }
            # A non-initial checkpoint proves reconstruction checks initial
            # tensors before loading, then loads the saved writer strictly.
            with torch.no_grad():
                runner.writer.target_head[-1].bias.add_(.07)
                if hasattr(runner.writer, "next_token_projection"):
                    runner.writer.next_token_projection.weight.fill_(.01)
            self.checkpoint["writer"] = copy.deepcopy(runner.writer.state_dict())
            self.save()
        finally:
            runner.close()
        self.constructed, self.configs, self.closed = [], [], []
        self.corrupt_initial_projection = False

    def save(self):
        torch.save(self.checkpoint, self.checkpoint_path)

    def save_config(self, *, rebind=True):
        self.config_path.write_text(json.dumps(self.config, sort_keys=True), encoding="utf-8")
        if rebind:
            self.checkpoint["method_contract"]["config_sha256"] = training.file_sha(self.config_path)
        self.save()

    def build(self, config):
        assert config["device"] == "cpu"
        self.configs.append(copy.deepcopy(config))
        runner = make_runner(config)
        self.constructed.append(runner)
        close = runner.close
        def tracked_close():
            self.closed.append(runner)
            close()
        runner.close = tracked_close
        if self.corrupt_initial_projection:
            with torch.no_grad():
                runner.writer.next_token_projection.weight.fill_(.02)
        return runner, copy.deepcopy(self.pool_contract)

    def reconstruct(self):
        return diagnostic.reconstruct_checkpoint(
            self.config_path, self.checkpoint_path, device="cpu")


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    made = []
    def create(mode="v75", arm="R"):
        folder = tmp_path / str(len(made))
        folder.mkdir()
        saved = SavedDiagnostic(folder, mode, arm)
        monkeypatch.setattr(training, "build_runner", saved.build)
        made.append(saved)
        return saved
    yield create
    for saved in made:
        for runner in saved.constructed:
            if runner not in saved.closed:
                runner.close()


@pytest.mark.parametrize("mode", tuple(MODES))
@pytest.mark.parametrize("arm", ["R", "X"])
def test_each_runtime_contract_reconstructs_its_actual_tiny_checkpoint(bundle, mode, arm):
    saved = bundle(mode, arm)
    runner, receipt = saved.reconstruct()
    try:
        assert runner.readout_arm == arm and runner.readout_condition == "normal"
        assert not runner.writer.readout_gate.force_open
        assert not runner.writer.readout_gate.force_mixed
        assert saved.configs == [{**saved.config, "device": "cpu"}]
        assert receipt["checkpoint_step"] == 13
        assert receipt["completed_curriculum_required"] is False
        assert receipt["device"] == "cpu"
        assert receipt["method_contract_sha256"] == training.canonical(saved.checkpoint["method_contract"])
        expected = training.tensor_hash(saved.checkpoint["writer"].items())
        assert training.tensor_hash(runner.writer.state_dict().items()) == expected
        if mode == "v75":
            assert torch.count_nonzero(runner.writer.next_token_projection.weight) > 0
        else:
            assert not hasattr(runner.writer, "next_token_projection")
        # Exercise the loaded native tiny Qwen read, not just state-dict keys.
        with torch.no_grad():
            state = runner.write_blocks([runner.pilot.ids("A red key.")])
            loss = runner.question_loss(state, question())
        assert torch.isfinite(loss.loss_sum) and loss.target_tokens > 0
        assert training.tensor_hash(runner.writer.state_dict().items()) == expected
        assert all(value.grad is None for value in runner.pilot.base.parameters())
    finally:
        runner.close()


@pytest.mark.parametrize("original,replacement", [
    ("learned", "fixed_ema"), ("fixed_ema", "v75"), ("v75", "fixed_ema")])
def test_rebound_config_still_cannot_claim_a_different_runtime(bundle, original, replacement):
    saved = bundle(original)
    for key in ("write_mode", "fixed_ema_alpha", "next_token_feature"):
        saved.config.pop(key, None)
    saved.config.update(MODES[replacement])
    saved.save_config()  # Avoid merely testing the config file hash mismatch.
    with pytest.raises(ValueError, match="runtime binding differs"):
        saved.reconstruct()
    assert saved.constructed == []


def test_unbound_config_edit_is_rejected_before_constructing_a_model(bundle):
    saved = bundle()
    saved.config["seed"] = 18
    saved.save_config(rebind=False)
    with pytest.raises(ValueError, match="runtime binding differs"):
        saved.reconstruct()
    assert saved.constructed == []


@pytest.mark.parametrize("invalid_source", ["digest", "escape"])
def test_source_binding_failures_are_rejected_before_model_loading(bundle, invalid_source):
    saved = bundle()
    sources = saved.checkpoint["method_contract"]["sources"]
    if invalid_source == "digest":
        sources["scripts/v7_runtime.py"] = "0" * 64
    else:
        sources["../outside.py"] = "0" * 64
    saved.save()
    with pytest.raises(ValueError, match="source binding differs"):
        saved.reconstruct()
    assert saved.constructed == []


@pytest.mark.parametrize("mode", tuple(MODES))
def test_declared_writer_initialization_mismatch_rejects_and_closes_runner(bundle, mode):
    saved = bundle(mode)
    saved.checkpoint["method_contract"]["writer_initialization"]["v7_full_sha256"] = "0" * 64
    saved.save()
    with pytest.raises(ValueError, match="initialization or pooling contract differs"):
        saved.reconstruct()
    assert len(saved.constructed) == 1 and saved.closed == saved.constructed


def test_runtime_cannot_bypass_v75_zero_initialized_projection_verification(bundle):
    saved = bundle()
    saved.corrupt_initial_projection = True
    with pytest.raises(ValueError, match="zero-initialized target-only projection"):
        saved.reconstruct()
    assert len(saved.constructed) == 1 and saved.closed == saved.constructed


def test_pool_binding_and_strict_writer_loading_remain_enforced(bundle):
    saved = bundle()
    saved.checkpoint["method_contract"]["pooling"]["schema"] = "different_pool"
    saved.save()
    with pytest.raises(ValueError, match="initialization or pooling contract differs"):
        saved.reconstruct()
    assert saved.closed == saved.constructed
    saved.checkpoint["method_contract"]["pooling"] = copy.deepcopy(saved.pool_contract)
    del saved.checkpoint["writer"]["next_token_projection.weight"]
    saved.save()
    with pytest.raises(RuntimeError, match="next_token_projection.weight"):
        saved.reconstruct()
    assert len(saved.constructed) == 2 and saved.closed == saved.constructed

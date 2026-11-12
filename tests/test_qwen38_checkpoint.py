from __future__ import annotations

import copy
import os
import random

import numpy as np
import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.checkpoint import (
    CheckpointBoundary, restore_checkpoint, save_checkpoint,
)


MANIFEST = {"model": "toy", "data": {"sha256": "a" * 64, "order": [2, 0, 1]},
            "recipe": {"microbatches": 4, "precision": "fp32"}}


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _model():
    return nn.Sequential(nn.Linear(4, 5), nn.Dropout(0.3), nn.Tanh(), nn.Linear(5, 2))


def _optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=0.01)


def _update(module, optimizer):
    optimizer.zero_grad(set_to_none=True)
    inputs = torch.randn(3, 4) + random.random() + float(np.random.uniform())
    target = torch.randn(3, 2)
    loss = (module(inputs) - target).square().mean()
    loss.backward()
    optimizer.step()
    return loss.detach().clone()


def _equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for one, two in zip(left, right):
            _equal(one, two)
    else:
        assert left == right


def _snapshot(module, optimizer):
    return copy.deepcopy({"module": module.state_dict(), "optimizer": optimizer.state_dict(),
                          "modes": {name: child.training for name, child in module.named_modules()},
                          "gradients": [parameter.grad for parameter in module.parameters()],
                          "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state())})


def _save(path, module, optimizer, **kwargs):
    return save_checkpoint(path, module, optimizer,
                           boundary=kwargs.pop("boundary", CheckpointBoundary(1)),
                           manifest=kwargs.pop("manifest", MANIFEST),
                           data_cursor=kwargs.pop("data_cursor", {"completed_updates": 1, "offset": 4}),
                           **kwargs)


def _fixture_checkpoint(tmp_path):
    _seed(123)
    module = _model()
    optimizer = _optimizer(module)
    _update(module, optimizer)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    return path, module, optimizer


def test_continuation_restores_module_adam_and_all_cpu_rng(tmp_path):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["completed_updates"] == 1
    assert all(value.grad_fn is None for value in checkpoint["module"].values())
    assert checkpoint["rng"]["torch_cuda"] is None
    assert set(checkpoint) == {"schema", "completed_updates", "manifest", "data_cursor",
                               "module", "module_signature", "parameters", "optimizer",
                               "optimizer_contract", "rng", "module_modes", "payload_sha256"}
    expected_losses = [_update(module, optimizer) for _ in range(3)]
    expected_state = _snapshot(module, optimizer)
    _seed(798)
    restored = _model()
    restored_optimizer = _optimizer(restored)
    _update(restored, restored_optimizer)
    restored.eval()
    checked = []

    def check_cursor(cursor):
        checked.append(copy.deepcopy(cursor))
        cursor["offset"] = 999

    receipt = restore_checkpoint(path, restored, restored_optimizer,
                                 expected_manifest=MANIFEST, validate_cursor=check_cursor)
    assert receipt == {"completed_updates": 1, "manifest": MANIFEST,
                       "data_cursor": {"completed_updates": 1, "offset": 4}}
    assert checked == [{"completed_updates": 1, "offset": 4}]
    assert all(parameter.grad is None for parameter in restored.parameters())
    actual_losses = [_update(restored, restored_optimizer) for _ in range(3)]
    _equal(expected_losses, actual_losses)
    _equal(expected_state, _snapshot(restored, restored_optimizer))


def test_scheduler_adjusted_optimizer_option_values_restore(tmp_path):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    optimizer.param_groups[0]["lr"] = 0.0001
    restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    assert optimizer.param_groups[0]["lr"] == 0.01


@pytest.mark.parametrize("boundary", [CheckpointBoundary(1, busy=True),
                                      CheckpointBoundary(1, failed=True),
                                      CheckpointBoundary(1, busy=True, failed=True), None])
def test_busy_or_failed_boundary_refused_before_publication(tmp_path, boundary):
    module = _model()
    optimizer = _optimizer(module)
    with pytest.raises(ValueError, match="boundary"):
        _save(tmp_path / "boundary.pt", module, optimizer, boundary=boundary)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [(-1,), (True,), (1.0,), (0, 1), (0, False, 0)])
def test_boundary_types_and_counts_are_strict(args):
    with pytest.raises(ValueError):
        CheckpointBoundary(*args)


@pytest.mark.parametrize("cursor", [{}, {"completed_updates": 0}, {"completed_updates": True},
                                    {"completed_updates": 1, "memory": torch.ones(1)}])
def test_cursor_cross_count_and_json_only_contract(tmp_path, cursor):
    module = _model()
    with pytest.raises(ValueError):
        _save(tmp_path / "boundary.pt", module, _optimizer(module), data_cursor=cursor)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("manifest", [{"bad": torch.ones(1)}, {"bad": float("nan")},
                                      {"bad": (1, 2)}, {1: "bad"}])
def test_manifest_rejects_non_json_payloads(tmp_path, manifest):
    module = _model()
    with pytest.raises(ValueError, match="manifest"):
        _save(tmp_path / "boundary.pt", module, _optimizer(module), manifest=manifest)


def test_overwrite_always_conflicts_and_leaves_original_bytes(tmp_path):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    before = path.read_bytes()
    _update(module, optimizer)
    with pytest.raises(FileExistsError):
        _save(path, module, optimizer)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".checkpoint-*"))


def test_atomic_publication_race_never_overwrites_winner(tmp_path, monkeypatch):
    import looped_delta_ngram.train.qwen38.checkpoint as checkpoint_module

    module = _model()
    path = tmp_path / "boundary.pt"
    link = os.link

    def race(source, destination):
        destination.write_bytes(b"other-writer")
        return link(source, destination)

    monkeypatch.setattr(checkpoint_module.os, "link", race)
    with pytest.raises(FileExistsError):
        _save(path, module, _optimizer(module))
    assert path.read_bytes() == b"other-writer"
    assert not list(tmp_path.glob(".checkpoint-*"))


def test_serialization_failure_removes_temporary_file(tmp_path, monkeypatch):
    module = _model()

    def fail_save(*args, **kwargs):
        raise OSError("disk failed")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk failed"):
        _save(tmp_path / "boundary.pt", module, _optimizer(module))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["manifest", "count", "tensor_shape", "tensor_dtype",
                                    "tensor_name", "optimizer_group", "optimizer_option",
                                    "optimizer_unknown_state", "optimizer_ids", "rng", "extra_schema_field"])
def test_invalid_bundle_does_not_mutate_any_training_state(tmp_path, change):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    bundle = torch.load(path, weights_only=True)
    if change == "manifest":
        bundle["manifest"]["model"] = "other"
    elif change == "count":
        bundle["data_cursor"]["completed_updates"] = 2
    elif change == "tensor_shape":
        bundle["module"]["0.weight"] = torch.zeros(1)
    elif change == "tensor_dtype":
        bundle["module"]["0.weight"] = bundle["module"]["0.weight"].double()
    elif change == "tensor_name":
        bundle["module"]["renamed"] = bundle["module"].pop("0.weight")
    elif change == "optimizer_group":
        bundle["optimizer_contract"]["groups"][0]["parameter_names"].reverse()
    elif change == "optimizer_option":
        bundle["optimizer"]["param_groups"][0]["lr"] = "invalid"
    elif change == "optimizer_unknown_state":
        bundle["optimizer"]["state"][999] = {}
    elif change == "optimizer_ids":
        bundle["optimizer"]["param_groups"][0]["params"].reverse()
    elif change == "rng":
        bundle["rng"]["torch_cpu"] = torch.zeros(2, dtype=torch.uint8)
    else:
        bundle["memory"] = {"rows": torch.zeros(3)}
    torch.save(bundle, path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))


def test_parameter_dtype_mismatch_on_destination_is_read_only(tmp_path):
    path, _, _ = _fixture_checkpoint(tmp_path)
    module = _model().double()
    optimizer = _optimizer(module)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="dtypes"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))


def test_reordered_destination_optimizer_rejected_before_loading(tmp_path):
    path, module, _ = _fixture_checkpoint(tmp_path)
    optimizer = torch.optim.AdamW(list(module.parameters())[::-1], lr=0.01)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="groups"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))


@pytest.mark.parametrize("raises", [True, False])
def test_cursor_validator_rejection_preserves_state_and_rng(tmp_path, raises):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)

    def reject(cursor):
        random.random()
        np.random.random()
        torch.rand(1)
        if raises:
            raise ValueError("cursor incompatible")
        return False

    with pytest.raises(ValueError):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST,
                           validate_cursor=reject)
    _equal(before, _snapshot(module, optimizer))


def test_optimizer_failure_rolls_back_model_optimizer_gradients_and_rng(tmp_path, monkeypatch):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)
    original_parameters = list(module.parameters())
    original_gradients = [parameter.grad for parameter in original_parameters]
    load = optimizer.load_state_dict

    def load_then_fail(state):
        load(state)
        module.eval()
        optimizer.param_groups[0]["lr"] = 80.0
        optimizer.defaults["lr"] = 50.0
        random.random()
        np.random.random()
        torch.rand(1)
        raise RuntimeError("failed after loading")

    monkeypatch.setattr(optimizer, "load_state_dict", load_then_fail)
    with pytest.raises(RuntimeError, match="failed after loading"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))
    assert optimizer.defaults["lr"] == 0.01
    assert all(left is right for left, right in zip(module.parameters(), original_parameters))
    assert all(parameter.grad is gradient for parameter, gradient in zip(module.parameters(), original_gradients))


def test_module_loading_hook_failure_rolls_back_partial_copy(tmp_path):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)

    def reject(*args):
        random.random()
        torch.rand(1)
        raise RuntimeError("module load rejected")

    handle = module.register_load_state_dict_post_hook(reject)
    try:
        with pytest.raises(RuntimeError, match="module load rejected"):
            restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    finally:
        handle.remove()
    _equal(before, _snapshot(module, optimizer))


def test_default_path_does_not_touch_cuda_rng(tmp_path, monkeypatch):
    module = _model()
    optimizer = _optimizer(module)

    def no_cuda(*args, **kwargs):
        raise AssertionError("CUDA should not be touched")

    for name in ("is_available", "device_count", "get_rng_state_all", "set_rng_state_all"):
        monkeypatch.setattr(torch.cuda, name, no_cuda)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)


def test_explicit_cuda_rng_requires_available_compatible_state(tmp_path, monkeypatch):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="CUDA"):
        _save(tmp_path / "cuda.pt", module, optimizer, include_cuda_rng=True)
    with pytest.raises(ValueError, match="CUDA"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST, restore_cuda_rng=True)
    _equal(before, _snapshot(module, optimizer))


def test_parameter_ownership_rejects_external_optimizer_parameter(tmp_path):
    module = _model()
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1)
    with pytest.raises(ValueError, match="module parameters"):
        _save(tmp_path / "boundary.pt", module, optimizer)


def test_tied_parameter_topology_must_match_before_loading(tmp_path):
    module = nn.Module()
    module.first = nn.Parameter(torch.ones(3))
    module.second = module.first
    path = _save(tmp_path / "boundary.pt", module, torch.optim.SGD([module.first], lr=0.1))
    destination = nn.Module()
    destination.first = nn.Parameter(torch.zeros(3))
    destination.second = nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.SGD([destination.first], lr=0.1)
    before = _snapshot(destination, optimizer)
    with pytest.raises(ValueError, match="parameter"):
        restore_checkpoint(path, destination, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(destination, optimizer))


def test_persistent_buffers_and_multiple_optimizer_groups_resume(tmp_path):
    module = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    optimizer = torch.optim.SGD([{"params": list(module[0].parameters()), "lr": 0.1},
                                 {"params": list(module[1:].parameters()), "lr": 0.01}], momentum=0.9)
    _update(module, optimizer)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    saved = _snapshot(module, optimizer)
    _update(module, optimizer)
    restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    actual = _snapshot(module, optimizer)
    _equal(saved["module"], actual["module"])
    _equal(saved["optimizer"], actual["optimizer"])
    _equal(saved["rng"], actual["rng"])


def test_manifest_identity_distinguishes_json_boolean_and_integer(tmp_path):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    changed = copy.deepcopy(MANIFEST)
    changed["data"]["order"][2] = True
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="manifest"):
        restore_checkpoint(path, module, optimizer, expected_manifest=changed)
    _equal(before, _snapshot(module, optimizer))


@pytest.mark.parametrize("change", ["parameter", "moment", "cursor", "manifest", "mode", "hash"])
def test_payload_digest_rejects_same_structure_content_changes(tmp_path, change):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    bundle = torch.load(path, weights_only=True)
    expected_manifest = copy.deepcopy(MANIFEST)
    if change == "parameter":
        bundle["module"]["0.weight"][0, 0] += 1
    elif change == "moment":
        bundle["optimizer"]["state"][0]["exp_avg"][0, 0] += 1
    elif change == "cursor":
        bundle["data_cursor"]["offset"] += 1
    elif change == "manifest":
        bundle["manifest"]["model"] = "modified"
        expected_manifest = bundle["manifest"]
    elif change == "mode":
        bundle["module_modes"]["1"] = False
    else:
        bundle["payload_sha256"] = "0" * 64
    torch.save(bundle, path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="integrity"):
        restore_checkpoint(path, module, optimizer, expected_manifest=expected_manifest)
    _equal(before, _snapshot(module, optimizer))


@pytest.mark.parametrize("change", ["shape", "dtype", "nan", "step_shape", "step_value", "missing"])
@pytest.mark.parametrize("optimizer_class", [torch.optim.Adam, torch.optim.AdamW])
def test_adam_slot_layout_rejected_before_mutation(tmp_path, change, optimizer_class):
    _seed(45)
    module = _model()
    optimizer = optimizer_class(module.parameters(), lr=0.01)
    _update(module, optimizer)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    bundle = torch.load(path, weights_only=True)
    slots = bundle["optimizer"]["state"][0]
    if change == "shape":
        slots["exp_avg"] = torch.zeros(1)
    elif change == "dtype":
        slots["exp_avg_sq"] = slots["exp_avg_sq"].double()
    elif change == "nan":
        slots["exp_avg"][0, 0] = float("nan")
    elif change == "step_shape":
        slots["step"] = torch.zeros(2)
    elif change == "step_value":
        slots["step"] = torch.tensor(-1.0)
    else:
        del slots["exp_avg_sq"]
    torch.save(bundle, path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="optimizer"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))


def test_save_rejects_existing_corrupt_adam_slots(tmp_path):
    module = _model()
    optimizer = _optimizer(module)
    _update(module, optimizer)
    optimizer.state[next(module.parameters())]["exp_avg"] = torch.zeros(1)
    with pytest.raises(ValueError, match="slot shape"):
        _save(tmp_path / "boundary.pt", module, optimizer)
    assert not list(tmp_path.iterdir())


def test_sgd_momentum_shape_is_validated_before_loading(tmp_path):
    module = _model()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1, momentum=0.9)
    _update(module, optimizer)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    bundle = torch.load(path, weights_only=True)
    bundle["optimizer"]["state"][0]["momentum_buffer"] = torch.zeros(1)
    torch.save(bundle, path)
    _update(module, optimizer)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="momentum_buffer"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))


def test_mixed_child_training_modes_are_restored_without_cascading(tmp_path):
    module = _model()
    module.eval()
    module[1].train()
    optimizer = _optimizer(module)
    path = _save(tmp_path / "boundary.pt", module, optimizer)
    module.train()
    module[1].eval()
    restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    assert module.training is False
    assert module[0].training is False
    assert module[1].training is True
    assert module[2].training is False


@pytest.mark.parametrize("change", ["name", "non_boolean"])
def test_invalid_module_training_flag_structure_is_read_only(tmp_path, change):
    path, module, optimizer = _fixture_checkpoint(tmp_path)
    bundle = torch.load(path, weights_only=True)
    if change == "name":
        bundle["module_modes"]["extra"] = True
    else:
        bundle["module_modes"]["1"] = 1
    torch.save(bundle, path)
    before = _snapshot(module, optimizer)
    with pytest.raises(ValueError, match="training flag"):
        restore_checkpoint(path, module, optimizer, expected_manifest=MANIFEST)
    _equal(before, _snapshot(module, optimizer))

"""Independent refusal of old native-target semantics, including raw loads."""
import copy

import pytest
import torch

from looped_delta_ngram.train.qwen38.checkpoint import (
    CheckpointBoundary, restore_checkpoint, save_checkpoint,
)
from looped_delta_ngram.train.qwen38.writer import BankWriterConfig, TwoBankWriter
from test_qwen38_v75_integration import new_addons


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def writer(mode="base_plus_residual"):
    native = BankWriterConfig(5, 4, 0., .001, -3., "none",
                              target_parameterization=mode)
    unigram = BankWriterConfig(5, 4, .001, .001, -3., "none")
    return TwoBankWriter(feature_dim=8, native_head_dim=3, vocab_size=4,
                         native=native, unigram=unigram)


def snapshot(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def exact_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            exact_tree(a, b)
    else:
        assert left == right


def corrupt_semantics(state, change, prefix=""):
    marker = prefix + "native._target_semantics"
    if change == "legacy_missing":
        for key in list(state):
            if key.endswith("._target_semantics"):
                del state[key]
    elif change == "complete_target":
        state[marker] = torch.tensor([2, 0], dtype=torch.int64)
    elif change == "future_version":
        state[marker] = torch.tensor([3, 1], dtype=torch.int64)
    elif change == "float_marker":
        state[marker] = state[marker].float()
    else:
        raise AssertionError(change)
    # Ensure copying the candidate's parameters before rejecting is detectable.
    for value in state.values():
        if value.is_floating_point():
            value.fill_(.271828)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("assign", [True, False])
@pytest.mark.parametrize("change", ["legacy_missing", "complete_target", "future_version", "float_marker"])
def test_raw_writer_rejects_semantics_before_copying(strict, assign, change):
    module = writer()
    before = snapshot(module)
    candidate = copy.deepcopy(module.state_dict())
    corrupt_semantics(candidate, change)
    with pytest.raises(RuntimeError, match="(?i)(target|semantic|parameterization)"):
        module.load_state_dict(candidate, strict=strict, assign=assign)
    exact_tree(module.state_dict(), before)


@pytest.mark.parametrize("strict", [True, False])
def test_direct_bank_load_cannot_bypass_semantic_guard(strict):
    module = writer().native
    before = snapshot(module)
    candidate = copy.deepcopy(module.state_dict())
    del candidate["_target_semantics"]
    candidate["target.2.bias"].fill_(2.)
    with pytest.raises(RuntimeError, match="(?i)(target|semantic|parameterization)"):
        module.load_state_dict(candidate, strict=strict)
    exact_tree(module.state_dict(), before)


@pytest.mark.parametrize("strict", [True, False])
def test_v75_raw_load_checks_writer_before_earlier_feature_children(strict):
    module = new_addons()
    before = snapshot(module)
    candidate = copy.deepcopy(module.state_dict())
    corrupt_semantics(candidate, "legacy_missing", prefix="writer.")
    assert any(key.startswith("features.") for key in before)
    with pytest.raises(RuntimeError, match="(?i)(target|semantic|parameterization)"):
        module.load_state_dict(candidate, strict=strict)
    exact_tree(module.state_dict(), before)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("bank", ["native", "unigram"])
@pytest.mark.parametrize("legacy", ["missing_null", "gamma_parameters"])
def test_v6_raw_load_rejects_legacy_gamma_before_copying_features(strict, bank, legacy):
    module = new_addons()
    before = snapshot(module)
    candidate = copy.deepcopy(module.state_dict())
    prefix = bank + "_readout."
    if legacy == "missing_null":
        del candidate[prefix + "b_null"]
    else:
        candidate[prefix + "rho_a"] = torch.tensor(.5)
        candidate[prefix + "tau"] = torch.tensor(-3.)
    for key, value in candidate.items():
        if key.startswith("features.") and value.is_floating_point():
            value.fill_(.271828)
    with pytest.raises(ValueError, match="gamma-free null routing"):
        module.load_state_dict(candidate, strict=strict)
    exact_tree(module.state_dict(), before)


def test_writer_and_main_method_identify_residual_targets():
    complete, residual = writer("complete_target"), writer()
    assert complete.contract_sha256 != residual.contract_sha256
    assert residual.contract()["schema"] == "qwen38_two_bank_target_writer_v2"
    assert residual.contract()["native"]["target_parameterization"] == "base_plus_residual"
    addons = new_addons()
    method = addons.contract()
    assert method["schema"] == "qwen38_v75_corresponding_method_v6"
    assert method["writer"]["native"]["target_parameterization"] == "base_plus_residual"
    assert method["writer"]["native"]["target_output_std"] == 0.
    assert method["writer"]["unigram"]["target_parameterization"] == "complete_target"
    assert method["writer"]["unigram"]["target_output_std"] == 0.


@pytest.mark.parametrize("strict", [True, False])
def test_matching_raw_writer_roundtrip_preserves_trained_residual(strict):
    source, target = writer(), writer()
    with torch.no_grad():
        source.native.target[-1].weight.fill_(.0123)
        source.native.target[-1].bias.fill_(.0045)
    target.load_state_dict(source.state_dict(), strict=strict)
    exact_tree(target.state_dict(), source.state_dict())


def save_writer(path, module, manifest):
    optimizer = torch.optim.AdamW(module.parameters(), lr=.002)
    loss = (module.native.target[-1].bias - .25).square().sum()
    loss.backward()
    optimizer.step()
    save_checkpoint(path, module, optimizer, boundary=CheckpointBoundary(1),
                    manifest=manifest, data_cursor={"completed_updates": 1})
    return optimizer


@pytest.mark.parametrize("same_manifest", [False, True])
def test_boundary_checkpoint_rejects_other_target_semantics_transactionally(tmp_path, same_manifest):
    complete, residual = writer("complete_target"), writer()
    old_manifest = {"writer": complete.contract()}
    expected = old_manifest if same_manifest else {"writer": residual.contract()}
    path = tmp_path / "old-target.pt"
    save_writer(path, complete, old_manifest)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=.002)
    before_module, before_optimizer = snapshot(residual), copy.deepcopy(optimizer.state_dict())
    before_rng = torch.get_rng_state().clone()
    with pytest.raises((ValueError, RuntimeError), match="(?i)(manifest|target|semantic|parameterization)"):
        restore_checkpoint(path, residual, optimizer, expected_manifest=expected)
    exact_tree(residual.state_dict(), before_module)
    exact_tree(optimizer.state_dict(), before_optimizer)
    assert torch.equal(torch.get_rng_state(), before_rng)


def test_matching_boundary_checkpoint_restores_residual_and_optimizer(tmp_path):
    source, target = writer(), writer()
    manifest = {"writer": source.contract()}
    path = tmp_path / "residual.pt"
    source_optimizer = save_writer(path, source, manifest)
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=.002)
    restore_checkpoint(path, target, target_optimizer, expected_manifest=manifest)
    exact_tree(target.state_dict(), source.state_dict())
    exact_tree(target_optimizer.state_dict(), source_optimizer.state_dict())


def long_session(mode="base_plus_residual", *, manifest=None):
    # Real persistent-state/checkpoint path with the existing tiny reader. The
    # writer under audit is registered beside it; no native GPU model is run.
    from test_qwen38_long_stream import ToyModel, session
    model = ToyModel()
    model.writer = writer(mode)
    return session(model=model, manifest=manifest or {"writer": model.writer.contract()})


@pytest.mark.parametrize("same_manifest", [False, True])
def test_long_stream_rejects_old_writer_without_changing_live_state(tmp_path, same_manifest):
    from looped_delta_ngram.train.qwen38.long_stream import trajectory_state_dict
    source = long_session("complete_target")
    source.step()
    path = source.save(tmp_path / "old-stream.pt")
    manifest = {"writer": source.module.writer.contract()} if same_manifest else None
    target = long_session(manifest=manifest)
    target.step()
    before_module = snapshot(target.module)
    before_optimizer = copy.deepcopy(target.optimizer.state_dict())
    before_states = {key: trajectory_state_dict(value) for key, value in target.states.items()}
    before_rng, before_count = torch.get_rng_state().clone(), target.completed_updates
    with pytest.raises((ValueError, RuntimeError), match="(?i)(manifest|target|semantic|parameterization)"):
        target.restore(path)
    exact_tree(target.module.state_dict(), before_module)
    exact_tree(target.optimizer.state_dict(), before_optimizer)
    exact_tree({key: trajectory_state_dict(value) for key, value in target.states.items()}, before_states)
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert target.completed_updates == before_count


def test_matching_long_stream_roundtrip_keeps_persistent_state(tmp_path):
    from looped_delta_ngram.train.qwen38.long_stream import trajectory_state_dict
    source = long_session()
    source.step()
    path = source.save(tmp_path / "new-stream.pt")
    target = long_session()
    target.restore(path)
    exact_tree(target.module.state_dict(), source.module.state_dict())
    exact_tree(target.optimizer.state_dict(), source.optimizer.state_dict())
    exact_tree({key: trajectory_state_dict(value) for key, value in target.states.items()},
               {key: trajectory_state_dict(value) for key, value in source.states.items()})
    assert target.completed_updates == source.completed_updates == 1

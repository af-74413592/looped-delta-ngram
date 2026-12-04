"""Compact E/U-next bypass behavior and fresh-method checkpoint isolation."""
import copy
from dataclasses import replace
import json

import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.checkpoint import (
    CheckpointBoundary, restore_checkpoint, save_checkpoint,
)
from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.runner import writer_parameter_diagnostics
from looped_delta_ngram.train.qwen38.state import ActiveRowBank
from looped_delta_ngram.train.qwen38.successor import SourceSuccessorObservation, SuccessorConfig
from looped_delta_ngram.train.qwen38.writer import TwoBankWriter, WriterFeatures
from test_qwen38_successor_writer import call, config, fixture
from test_qwen38_v75_integration import assert_tree_exact, new_addons


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def writer(*, bypass=True, cap="none", hidden=5):
    cfg = config(cap=cap, shape="tanh", hidden=hidden)
    return TwoBankWriter(feature_dim=8, native_head_dim=3, vocab_size=8,
        native=cfg, unigram=cfg, unigram_head_dim=3,
        successor=SuccessorConfig("v75_hidden", unigram_direct_bypass=bypass))


def test_parameter_diagnostics_are_separate_norms_and_signed_g_without_side_effects():
    module = writer()
    with torch.no_grad():
        module.native.successor_projection.weight.reshape(-1)[:2] = torch.tensor([3., 4.])
        module.unigram.successor_projection.weight.reshape(-1)[:2] = torch.tensor([5., 12.])
        module.unigram.direct_coefficient.fill_(-.25)
    module.unigram.direct_coefficient.grad = torch.tensor(.75)
    before = copy.deepcopy(module.state_dict())
    versions = {name: parameter._version for name, parameter in module.named_parameters()}
    rng = torch.get_rng_state()
    expected = {"native_successor_projection_weight_norm": 5.,
                "unigram_successor_projection_weight_norm": 13., "unigram_direct_g": -.25}
    observed = writer_parameter_diagnostics(module)
    assert observed == expected and all(type(value) is float for value in observed.values())
    assert json.loads(json.dumps(observed, allow_nan=False)) == expected
    assert_tree_exact(module.state_dict(), before)
    assert versions == {name: parameter._version for name, parameter in module.named_parameters()}
    assert module.unigram.direct_coefficient.grad.item() == .75
    assert torch.equal(torch.get_rng_state(), rng)
    with torch.no_grad():
        module.unigram.direct_coefficient.fill_(.5)
    assert observed["unigram_direct_g"] == -.25
    assert writer_parameter_diagnostics(module)["unigram_direct_g"] == .5
    assert "unigram_direct_g" not in writer_parameter_diagnostics(writer(bypass=False))
    assert writer_parameter_diagnostics(torch.nn.Linear(2, 2)) == {}


def test_zero_scalar_preserves_compact_function_rng_and_all_other_parameters():
    torch.manual_seed(741)
    control = writer(bypass=False)
    control_rng = torch.get_rng_state()
    torch.manual_seed(741)
    candidate = writer()
    assert torch.equal(torch.get_rng_state(), control_rng)
    assert candidate.unigram.direct_coefficient.shape == ()
    assert candidate.unigram.direct_coefficient.dtype == torch.float32
    assert candidate.unigram.direct_coefficient.item() == 0.
    assert candidate.native.direct_coefficient is None
    assert control.unigram.direct_coefficient is None
    assert set(candidate.state_dict()) - set(control.state_dict()) == {"unigram.direct_coefficient"}
    for name, parameter in control.state_dict().items():
        assert torch.equal(candidate.state_dict()[name], parameter), name
    item = fixture()
    before, after = call(control, item), call(candidate, item)
    for bank in ("native", "unigram"):
        assert torch.equal(getattr(before, bank).targets, getattr(after, bank).targets)
        assert torch.equal(getattr(before, bank).scores, getattr(after, bank).scores)
    assert control.contract_sha256 != candidate.contract_sha256


def test_native_zero_output_preserves_rng_and_other_writer_initialization():
    cfg = config()
    def build(native):
        return TwoBankWriter(feature_dim=8, native_head_dim=3, vocab_size=8,
            native=native, unigram=cfg, unigram_head_dim=3,
            successor=SuccessorConfig("v75_hidden", unigram_direct_bypass=True))
    torch.manual_seed(17)
    complete = build(cfg)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(17)
    residual = build(replace(cfg, target_output_std=0.,
                             target_parameterization="base_plus_residual"))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert residual.native.target[-1].weight.count_nonzero() == 0
    assert residual.native.target[-1].bias.count_nonzero() == 0
    for name, parameter in complete.state_dict().items():
        if name not in ("native.target.2.weight", "native._target_semantics"):
            assert torch.equal(residual.state_dict()[name], parameter), name


def test_scalar_learns_at_zero_with_hidden_projection_and_original_writer_gradients():
    torch.manual_seed(19)
    module = writer(cap="complete_target")
    item = fixture()
    source_inputs = item[3].input_embeddings.clone().requires_grad_()
    source_outputs = item[3].output_embeddings.clone().requires_grad_()
    source = SourceSuccessorObservation(source_inputs, source_outputs, item[1].write_mask)
    events = call(module, (*item[:3], source, item[-1]),
                  native_caps=torch.full((64,), 2.), unigram_caps=torch.full((4,), 2.))
    loss = sum(getattr(events, bank).targets.sum() + getattr(events, bank).scores.sum()
               for bank in ("native", "unigram"))
    loss.backward()
    for name in ("unigram.direct_coefficient", "unigram.target.0.weight", "unigram.target.2.weight",
                 "unigram.score.0.weight", "unigram.score.2.weight", "unigram.successor_projection.weight",
                 "native.target.0.weight", "native.target.2.weight", "native.successor_projection.weight"):
        gradient = dict(module.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0, name
    assert source_inputs.grad is None and source_outputs.grad is None
    assert item[-1].grad.abs().sum() > 0
    optimizer = torch.optim.SGD(module.parameters(), lr=.01)
    optimizer.step()
    assert module.unigram.direct_coefficient.item() != 0.


def test_direct_path_uses_bank_preblock_first_repeat_selection_and_source_boundaries():
    module = writer()
    item = fixture(tokens=((0, 1, 0, 3, 4), (0, 1, 2, 3, 4)),
        writes=((True, True, True, False, True), (False, True, True, True, True)))
    ids, observation, _, source, _ = item
    # Token 1 in owner 0 is repeated, but the same token in owner 1 is new.
    unigram = ActiveRowBank(torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 2560),
        torch.tensor([2]), torch.zeros(1, 2560))
    memory = Qwen38TrainingMemory(ActiveRowBank.empty(160), unigram)
    with torch.no_grad():
        module.unigram.target[-1].weight.zero_()
        module.unigram.target[-1].bias.zero_()
        module.unigram.direct_coefficient.fill_(.7)
    events = call(module, item, memory=memory)
    expected = []
    for owner, position in observation.write_mask.nonzero().tolist():
        if position + 1 == ids.shape[1] or not observation.write_mask[owner, position + 1]:
            expected.append(torch.zeros(2560))
        else:
            table = source.output_embeddings if owner == 0 and ids[owner, position] == 1 else source.input_embeddings
            expected.append(.7 * table[owner, position + 1])
    assert torch.equal(events.unigram.targets, torch.stack(expected))
    assert events.unigram.targets[2].count_nonzero() == 0  # source mask gap
    assert events.unigram.targets[3].count_nonzero() == 0  # lane end
    assert events.unigram.base_rows.count_nonzero() == 0
    assert memory.unigram.counts.tolist() == [2]
    # Neither direct gain nor unigram active count can change native events.
    with torch.no_grad():
        module.unigram.direct_coefficient.zero_()
    control = call(module, item, memory=memory)
    assert torch.equal(events.native.targets, control.native.targets)
    assert torch.equal(events.native.scores, control.native.scores)


def test_scalar_is_added_before_cap_and_score_consumes_that_same_capped_target():
    module = writer(cap="complete_target", hidden=2)
    item = fixture(tokens=((0, 1),))
    inputs, outputs = torch.zeros(1, 2, 2560), torch.zeros(1, 2, 2560)
    inputs[0, 1, 0] = 4.
    source = SourceSuccessorObservation(inputs, outputs, item[1].write_mask)
    with torch.no_grad():
        module.unigram.target[-1].weight.zero_()
        module.unigram.target[-1].bias.zero_()
        module.unigram.target[-1].bias[0] = .5
        module.unigram.direct_coefficient.fill_(.5)
        module.unigram.score[0].weight.zero_()
        module.unigram.score[0].bias.zero_()
        offset = module.feature_dim + module.unigram.head_dim + 2560
        module.unigram.score[0].weight[0, offset] = 1.
        module.unigram.score[-1].weight.zero_()
        module.unigram.score[-1].weight[0, 0] = 1.
        module.unigram.score[-1].bias.zero_()
    events = call(module, (*item[:3], source, item[-1]), native_caps=torch.ones(32), unigram_caps=torch.ones(2))
    expected = torch.tanh(torch.tensor([2.5, .5]))
    torch.testing.assert_close(events.unigram.targets[:, 0], expected)
    assert events.unigram.targets[:, 1:].count_nonzero() == 0
    torch.testing.assert_close(events.unigram.scores, F.silu(expected))
    assert not torch.isclose(events.unigram.targets[0, 0], torch.tanh(torch.tensor(.5)) + 2.)
    events.unigram.scores.sum().backward()
    assert module.unigram.direct_coefficient.grad.abs() > 0


def test_bypass_handles_empty_source_without_spurious_targets_or_scalar_gradient():
    module = writer()
    events = call(module, fixture(writes=((False, False, False, False),)))
    assert events.unigram.targets.shape == (0, 2560)
    assert events.unigram.scores.shape == (0,)
    events.unigram.targets.sum().backward()
    assert module.unigram.direct_coefficient.grad.item() == 0.


@pytest.mark.parametrize("mode,flag", [("none", True), ("v75_hidden", 1), ("v75_hidden", "yes")])
def test_direct_path_requires_explicit_boolean_and_enabled_source_observations(mode, flag):
    with pytest.raises(ValueError):
        SuccessorConfig(mode, unigram_direct_bypass=flag)


def test_main_builder_fresh_variants_are_repeatable_and_preserve_shared_initialization():
    state = torch.get_rng_state()
    main = new_addons()
    assert torch.equal(state, torch.get_rng_state())
    control = new_addons(writer_variant="compact")
    assert torch.equal(state, torch.get_rng_state())
    assert main.contract()["schema"] == "qwen38_v75_corresponding_method_v6"
    assert main.contract()["initialization"]["mode"] == "fresh_addons"
    assert main.contract()["initialization"]["paper2_d1_warm_start"] is False
    assert main.contract()["target_hidden_widths"] == {"native": 256, "unigram": 128}
    assert sum(p.numel() for p in main.parameters()) == 10_269_387
    assert not any(name.endswith((".rho_a", ".tau")) for name, _ in main.named_parameters())
    assert main.native_readout.b_null.item() == main.unigram_readout.b_null.item() == -1.
    for name, parameter in control.state_dict().items():
        assert torch.equal(main.state_dict()[name], parameter), name
    del control
    wide = new_addons(writer_variant="wide")
    assert wide.contract()["target_hidden_widths"] == {"native": 256, "unigram": 2560}
    assert wide.writer.unigram.direct_coefficient is None
    assert not wide.contract()["direct_target_bypass"]
    for name, parameter in main.writer.native.state_dict().items():
        assert torch.equal(wide.writer.native.state_dict()[name], parameter), name
    assert torch.equal(state, torch.get_rng_state())
    with pytest.raises(ValueError, match="writer_variant"):
        new_addons(writer_variant="implicit")


def test_scalar_adam_checkpoint_continuation_and_variant_rejection_are_exact(tmp_path):
    torch.manual_seed(123)
    module = writer()
    item = fixture()
    item = (*item[:2], WriterFeatures(item[2].values.detach(), item[2].context_mask), *item[3:])
    optimizer = torch.optim.AdamW(module.parameters(), lr=.001, foreach=False)
    def update(current, opt):
        opt.zero_grad(set_to_none=True)
        events = call(current, item)
        loss = sum((getattr(events, bank).targets - .1).square().mean() +
                   getattr(events, bank).scores.square().mean() for bank in ("native", "unigram"))
        loss.backward()
        opt.step()
        return loss.detach().clone()
    update(module, optimizer)
    assert module.unigram.direct_coefficient.item() != 0.
    assert optimizer.state[module.unigram.direct_coefficient]["step"].item() == 1
    manifest = {"fixture": "compact-bypass", "writer": module.contract()}
    path = save_checkpoint(tmp_path / "bypass.pt", module, optimizer,
        boundary=CheckpointBoundary(1), manifest=manifest, data_cursor={"completed_updates": 1})
    expected_loss = update(module, optimizer)
    expected_module, expected_optimizer = copy.deepcopy(module.state_dict()), copy.deepcopy(optimizer.state_dict())
    restored = writer()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.001, foreach=False)
    restore_checkpoint(path, restored, restored_optimizer, expected_manifest=manifest, restore_cuda_rng=False)
    assert torch.equal(update(restored, restored_optimizer), expected_loss)
    assert_tree_exact(restored.state_dict(), expected_module)
    assert_tree_exact(restored_optimizer.state_dict(), expected_optimizer)
    control = writer(bypass=False)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=.001, foreach=False)
    before = copy.deepcopy(control.state_dict())
    with pytest.raises(ValueError, match="manifest"):
        restore_checkpoint(path, control, control_optimizer,
            expected_manifest={"fixture": "compact-bypass", "writer": control.contract()}, restore_cuda_rng=False)
    assert_tree_exact(control.state_dict(), before)
    assert control_optimizer.state == {}

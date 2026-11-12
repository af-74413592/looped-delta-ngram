"""Independent numerical and gradient checks of the fixed V7 write rule."""
import copy
import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from looped_delta_ngram.memory.v4 import KeyFrequency, smooth_target_cap
from v7_runtime import (FIXED_EMA_INITIALIZATION_SCHEMA, FIXED_EMA_RUNTIME_SCHEMA,
    FIXED_EMA_WRITE_SEMANTICS, RUNTIME_SCHEMA, attach_v7, build_runner,
    fixed_ema_write_weight, state_fingerprint, v7_protocol_contract)
from test_v6_runtime import question, tiny_runner
from test_v7_runtime import add_row, direct_write


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def runner():
    value = tiny_runner()
    value.memory.frequencies = KeyFrequency(1, {})
    attach_v7(value, code_dim=4, write_mode="fixed_bias_corrected_ema")
    try:
        yield value
    finally:
        value.close()


class FeatureTarget(nn.Module):
    def forward(self, features):
        return features[:, :16]


def feature_write(runner, state, values, *, text=None):
    """Use true per-token targets while avoiding dependence on MLP weights."""
    runner.writer.target_head = FeatureTarget()
    values = torch.as_tensor(values, dtype=torch.float32)
    text = text or "a" * len(values)
    ids = runner.pilot.ids(text)
    hidden = torch.zeros(len(ids), 16)
    features = torch.zeros(len(ids), 64)
    features[:, 0] = values
    features[:, 1] = .25
    return runner.memory.write_block(state, ids, hidden, hidden, feature_quadruples=features)


def capped(values):
    targets = torch.zeros(len(values), 16)
    targets[:, 0] = torch.as_tensor(values)
    targets[:, 1] = .25
    return smooth_target_cap(targets, torch.full((len(values),), 3.))


def test_fixed_attachment_retains_one_original_score_output_and_isolates_contract(runner):
    reference = tiny_runner()
    try:
        for name, value in reference.writer.state_dict().items():
            torch.testing.assert_close(runner.writer.state_dict()[name], value, atol=0, rtol=0)
        assert runner.writer.gate_head[-1].out_features == 1
        receipt = runner.memory.initialization_receipt
        assert receipt["schema"] == FIXED_EMA_INITIALIZATION_SCHEMA
        assert receipt["gate_output_order"] == ["score"]
        assert receipt["write_mode"] == "fixed_bias_corrected_ema"
        assert receipt["fixed_ema_alpha"] == .99
        assert receipt["learned_retention_outputs"] is False
        assert receipt["all_v6_tensors_preserved"] is True
        assert receipt["v6_common_sha256"] == receipt["v7_common_sha256"]
        assert receipt["legacy_gate_output_preserved_as"] == "independent_score"
        assert receipt["old_v7_checkpoint_compatible"] is False
        assert not any(name.startswith("threeway") for name in receipt)
        contract = v7_protocol_contract(write_mode="fixed_bias_corrected_ema", fixed_ema_alpha=.99)
        assert contract["schema"] == FIXED_EMA_RUNTIME_SCHEMA != RUNTIME_SCHEMA
        assert contract["gate_output_order"] == ["score"]
        for name, value in FIXED_EMA_WRITE_SEMANTICS.items():
            assert receipt[name] == contract[name] == value
        assert contract["budget"] == 10. and contract["slots"] == 2
        assert runner.writer.readout_gate.slots == 2
        assert not runner.writer.readout_gate.force_open
    finally:
        reference.close()


def test_legacy_four_output_weights_cannot_load_into_fixed_model(runner):
    reference = tiny_runner()
    reference.memory.frequencies = KeyFrequency(1, {})
    try:
        attach_v7(reference, code_dim=4)
        with pytest.raises(RuntimeError, match="size mismatch"):
            runner.writer.load_state_dict(reference.writer.state_dict(), strict=True)
        with pytest.raises(RuntimeError, match="size mismatch"):
            reference.writer.load_state_dict(runner.writer.state_dict(), strict=True)
    finally:
        reference.close()


def test_weight_matches_independent_geometric_normalizer_and_first_identity():
    counts = torch.tensor([1, 2, 3, 10, 100, 600, 10000])
    actual = fixed_ema_write_weight(counts)
    expected = torch.tensor([1. / math.fsum(.99 ** j for j in range(n))
                             for n in counts.tolist()], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-14)
    assert actual[0].item() == 1.
    assert bool((actual[1:] < actual[:-1]).all())
    torch.testing.assert_close(fixed_ema_write_weight(counts, alpha=0), torch.ones_like(actual))


@pytest.mark.parametrize("alpha", [-.1, 1., float("nan"), float("inf"), True, ".99"])
def test_invalid_fixed_alpha_fails_before_model_load(alpha):
    with pytest.raises(ValueError, match="fixed_ema_alpha"):
        build_runner({"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": alpha})


def test_invalid_mode_and_counts_rejected():
    with pytest.raises(ValueError, match="write_mode"):
        build_runner({"write_mode": "unknown"})
    for counts in (torch.tensor([0]), torch.tensor([-1]), torch.tensor([1.]), torch.tensor([True])):
        with pytest.raises(ValueError, match="counts"):
            fixed_ema_write_weight(counts)


def test_same_block_repeated_events_average_capped_targets_once(runner):
    state = feature_write(runner, runner.empty(), [.2, 8., -.9])
    row = (0, runner.memory.hash_key(("a",)))
    expected = capped([.2, 8., -.9]).mean(0)
    torch.testing.assert_close(state.delta[row], expected, atol=1e-7, rtol=1e-7)
    assert state.counts[row] == 1
    assert state.weight_sums[row].item() == 1.
    assert row not in state.appearance_slots
    torch.testing.assert_close(state.pending_appearance_slots[row].value, expected)
    # Event multiplicity changes within-block averaging, never n or w_n.
    next_state = feature_write(runner, state, [.4] * 5)
    w2 = 1. / 1.99
    torch.testing.assert_close(next_state.delta[row], (1-w2)*expected + w2*capped([.4])[0])
    assert next_state.counts[row] == 2
    assert next_state.weight_sums[row].item() == pytest.approx(1., abs=1e-7)
    assert len(next_state.appearance_slots[row]) == 2


def test_closed_form_across_blocks_ignores_absent_blocks(runner):
    values = [.2, .7, -.3, 1.2, .1, -.8]
    state = runner.empty()
    row = (0, runner.memory.hash_key(("a",)))
    for index, value in enumerate(values):
        state = feature_write(runner, state, [value])
        state = feature_write(runner, state, [2.], text="b")
        powers = torch.tensor([.99 ** (index-j) for j in range(index+1)])
        expected = (capped(values[:index+1]) * powers[:, None]).sum(0) / powers.sum()
        torch.testing.assert_close(state.delta[row], expected, atol=2e-7, rtol=2e-6)
        assert state.counts[row] == index + 1
        assert state.delta[row].norm() <= state.row_caps[row] + 1e-6
    assert state.commits["D1"] == 2*len(values)


def test_earliest_value_and_code_have_exact_full_chain_gradient(runner):
    state = feature_write(runner, runner.empty(), [.2])
    row = (0, runner.memory.hash_key(("a",)))
    earliest_value = state.delta[row].detach().requires_grad_()
    earliest_code = state.codes[row].detach().requires_grad_()
    state.delta[row] = earliest_value
    state.codes[row] = earliest_code
    for n in range(2, 7):
        state = feature_write(runner, state, [.1*n])
    gradients = torch.autograd.grad(state.delta[row].sum()+state.codes[row].sum(),
                                    (earliest_value, earliest_code))
    expected = .99**5 / math.fsum(.99**j for j in range(6))
    for gradient in gradients:
        torch.testing.assert_close(gradient, torch.full_like(gradient, expected), atol=1e-7, rtol=1e-6)
        assert bool((gradient > 0).all())


def test_code_and_weight_sum_use_identical_ema_coefficient(runner):
    state = feature_write(runner, runner.empty(), [.2])
    row = (0, runner.memory.hash_key(("a",)))
    original = state.codes[row]
    # A non-unit sentinel exposes accidental alternative sum weighting.
    state.weight_sums[row] = torch.tensor(.3)
    updated = feature_write(runner, state, [-.5, .7])
    current_code = updated.appearance_slots[row][-1].code
    w2 = 1./1.99
    torch.testing.assert_close(updated.codes[row], (1-w2)*original + w2*current_code)
    torch.testing.assert_close(updated.weight_sums[row], torch.tensor((1-w2)*.3+w2))


def test_score_is_learnable_and_cannot_change_raw_ema_values(runner):
    state = feature_write(runner, runner.empty(), [.3])
    row = (0, runner.memory.hash_key(("a",)))
    bias = runner.writer.gate_head[-1].bias
    gradient = torch.autograd.grad(state.scores[row], bias)[0]
    torch.testing.assert_close(gradient, torch.ones_like(bias))
    with torch.no_grad():
        bias.add_(100.)
    shifted = feature_write(runner, runner.empty(), [.3])
    torch.testing.assert_close(state.delta[row], shifted.delta[row], atol=0, rtol=0)
    torch.testing.assert_close(shifted.scores[row]-state.scores[row], torch.tensor(100.))
    diagnostics = runner.memory.diagnostics(shifted)
    assert diagnostics["write_mode"] == "fixed_bias_corrected_ema"
    assert diagnostics["alpha_logit"]["count"] == 0
    assert diagnostics["beta_logit"]["count"] == 0
    assert diagnostics["drop_logit"]["count"] == 0
    assert diagnostics["score_logit"]["count"] == 1
    assert diagnostics["beta"]["mean"] == 1.
    assert diagnostics["drop"]["mean"] == 0.


def test_collision_restarts_count_and_first_write_identity(runner, monkeypatch):
    monkeypatch.setattr(runner.memory, "hash_key", lambda key: 0)
    state = runner.empty()
    for _ in range(3):
        state = feature_write(runner, state, [.1])
    before = state_fingerprint(state)
    replacement = feature_write(runner, state, [1.5], text="b")
    row = (0, 0)
    assert state_fingerprint(state) == before
    assert replacement.counts[row] == 1
    assert replacement.row_keys[row] == ("b",)
    assert row not in replacement.appearance_slots
    torch.testing.assert_close(replacement.delta[row], capped([1.5])[0])
    assert replacement.weight_sums[row].item() == 1.


def test_budget_pruning_removes_counter_and_rebirth_uses_weight_one(runner):
    memory, state = runner.memory, runner.empty()
    keys = [("a",), ("b",), ("c",)]
    memory.frequencies = KeyFrequency(1, {key: 1 for key in keys})
    memory.budget = 1.5
    scores = torch.tensor([-10., 10., 9.], requires_grad=True)
    rows = [add_row(runner, state, key, score=scores[i], count=40) for i, key in enumerate(keys)]
    projected = memory._apply_budget(state.fork())
    assert rows[0] not in projected.counts and rows[0] not in projected.delta
    memory.read(projected, runner.pilot.ids("b")).sum().backward()
    assert scores.grad[1].abs() > 0 and scores.grad[2].abs() > 0
    memory.budget = 100.
    reborn = feature_write(runner, projected, [1.3])
    assert reborn.counts[rows[0]] == 1
    torch.testing.assert_close(reborn.delta[rows[0]], capped([1.3])[0])


@pytest.mark.parametrize("arm", ["R", "X"])
def test_fixed_writer_qa_backward_keeps_backbone_frozen_and_pool_trainable(arm):
    runner = tiny_runner(arm, recompute=True)
    runner.memory.frequencies = KeyFrequency(1, {})
    attach_v7(runner, code_dim=4, write_mode="fixed_bias_corrected_ema")
    try:
        state = runner.write_blocks([runner.pilot.ids("A red key."), runner.pilot.ids("A tall tree.")])
        loss = runner.question_loss(state, question())
        loss.loss_sum.backward()
        assert torch.isfinite(loss.loss_sum)
        assert runner.writer.target_head[-1].weight.grad.abs().sum() > 0
        pool = runner.writer.excess_pool
        assert pool.rho_forward.grad.abs() > 0 and pool.rho_backward.grad.abs() > 0
        assert all(parameter.grad is None and not parameter.requires_grad
                   for parameter in runner.pilot.base.parameters())
    finally:
        runner.close()

"""Independent CPU checks of V7 state, read semantics and write gradients."""
import copy
import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from looped_delta_ngram.memory.v4 import KeyFrequency
from v6_rolling_gate_runtime import AppearanceSlot, RollingResidual
from v7_runtime import (GATE_INITIAL_PROBABILITIES, GATE_OUTPUTS, INITIALIZATION_SCHEMA,
                        RUNTIME_SCHEMA, V7State, attach_v7, row_norm_diagnostics,
                        state_fingerprint, summarize_norm_diagnostics, v7_protocol_contract,
                        gate_key_type_summary)
from test_v6_runtime import tiny_runner, question


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_runner(arm="R", *, recompute=False):
    runner = tiny_runner(arm, recompute=recompute)
    runner.memory.frequencies = KeyFrequency(1, {})
    attach_v7(runner, code_dim=4)
    return runner


def direct_write(runner, state, text, first_features=None):
    ids = runner.pilot.ids(text)
    hidden = torch.zeros(len(ids), runner.memory.config.hidden_size)
    features = torch.zeros(len(ids), 4 * runner.memory.config.hidden_size)
    if first_features is not None:
        features[:, 0] = torch.tensor(first_features)
    return runner.memory.write_block(state, ids, hidden, hidden,
                                    feature_quadruples=features)


def set_constant_writer(runner, *, beta=.5, alpha=None, target=.4, score=math.log(.05 / .95)):
    alpha = .95 - beta if alpha is None else alpha
    probabilities = [alpha, beta, 1. - alpha - beta]
    assert min(probabilities) > 0
    with torch.no_grad():
        for value in runner.writer.target_head.parameters():
            value.zero_()
        runner.writer.target_head[-1].bias[0] = target
        for value in runner.writer.gate_head.parameters():
            value.zero_()
        runner.writer.gate_head[-1].bias.copy_(torch.tensor([
            *(math.log(p) for p in probabilities), score]))


def add_row(runner, state, key, *, score, value=1., count=2, slots=True):
    row = (len(key) - 1, runner.memory.hash_key(key))
    vector = torch.zeros(runner.memory.config.row_dim)
    vector[0] = value
    code = torch.zeros(runner.writer.readout_gate.code_dim)
    state.delta[row] = vector
    state.row_keys[row] = key
    state.row_caps[row] = runner.memory.config.c_max
    state.counts[row] = count
    state.codes[row] = code
    state.weight_sums[row] = torch.tensor(.5)
    state.last_block_ids[row] = 1
    state.scores[row] = score
    state.masks[row] = torch.tensor(1.)
    if slots:
        state.appearance_slots[row] = (
            AppearanceSlot(0, vector.clone(), code.clone()),
            AppearanceSlot(1, vector.clone() * 2, code.clone()))
    elif count == 1:
        state.pending_appearance_slots[row] = AppearanceSlot(1, vector.clone(), code.clone())
    return row


def test_attachment_preserves_v6_tensors_as_score_and_initializes_threeway_gate():
    runner = tiny_runner()
    runner.memory.frequencies = KeyFrequency(1, {})
    before = {name: value.clone() for name, value in runner.writer.state_dict().items()}
    random_state = torch.get_rng_state().clone()
    try:
        attach_v7(runner, code_dim=4)
        assert torch.equal(random_state, torch.get_rng_state())
        after = runner.writer.state_dict()
        for name, value in before.items():
            actual = after[name]
            if name in ("gate_head.2.weight", "gate_head.2.bias"):
                actual = actual[3:4]
            assert torch.equal(actual, value), name
        last = runner.writer.gate_head[-1]
        assert last.out_features == 4
        assert torch.count_nonzero(last.weight[:3]) == 0
        torch.testing.assert_close(last.bias[:3].softmax(-1), torch.tensor(GATE_INITIAL_PROBABILITIES),
                                   atol=1e-7, rtol=1e-7)
        gate = runner.writer.readout_gate
        assert gate.slots == 2
        assert (gate.bias_mixed - gate.bias_occurrence).item() == 1.
        assert not gate.force_open and not gate.force_mixed
        receipt = runner.memory.initialization_receipt
        assert receipt["v6_common_sha256"] == receipt["v7_common_sha256"]
        assert receipt["schema"] == INITIALIZATION_SCHEMA
        assert receipt["gate_output_order"] == list(GATE_OUTPUTS)
        assert receipt["threeway_weights_zero"]
        assert receipt["legacy_gate_output_preserved_as"] == "independent_score"
        assert receipt["simplex_gate_replaces_legacy_beta_behavior"]
        assert receipt["old_v7_checkpoint_compatible"] is False
        contract = v7_protocol_contract()
        assert contract["schema"] == RUNTIME_SCHEMA == "v7_convex_gate_independent_score_runtime_v5"
        assert GATE_INITIAL_PROBABILITIES == (.45, .45, .10)
        assert receipt["temperature_floor"] == contract["temperature_floor"] == 1.
        assert receipt["write_budget_schema"] == contract["write_budget_schema"]
        for key in ("gate_old_input", "gate_state_gradient", "mixed_code", "code_weight_sum",
                    "occurrence_value", "occurrence_code", "first_occurrence_cache"):
            assert receipt[key] == contract[key]
    finally:
        runner.close()


def test_old_two_output_v7_checkpoint_is_not_compatible():
    runner = make_runner()
    try:
        legacy = copy.deepcopy(runner.writer.state_dict())
        legacy["gate_head.2.weight"] = legacy["gate_head.2.weight"][:2]
        legacy["gate_head.2.bias"] = legacy["gate_head.2.bias"][:2]
        with pytest.raises(RuntimeError, match="size mismatch"):
            runner.writer.load_state_dict(legacy, strict=True)
    finally:
        runner.close()


def test_gate_key_histograms_count_events_and_do_not_change_write_gradients():
    world = {"id": "key-groups", "family": "controlled_relation_time", "difficulty": 0,
             "blocks": ["A red key.", "A tall tree."],
             "metadata": {"focal_entity": "A", "present_relations": ["home"],
                          "source_events": [{"year": 2020, "home": "red"}]}}
    runner = make_runner()
    try:
        runner.cache_sources = 0
        runner.sources.clear()
        plain = runner.write_world(world)
        plain_sum = sum(value.sum() for value in plain.delta.values())
        parameters = tuple(p for p in runner.writer.parameters() if p.requires_grad)
        plain_grads = torch.autograd.grad(plain_sum, parameters, allow_unused=True)
        runner.collect_key_gate_diagnostics = True
        recorded = runner.write_world(world)
        recorded_sum = sum(value.sum() for value in recorded.delta.values())
        recorded_grads = torch.autograd.grad(recorded_sum, parameters, allow_unused=True)
        assert state_fingerprint(plain) == state_fingerprint(recorded)
        for left, right in zip(plain_grads, recorded_grads):
            assert (left is None) == (right is None)
            if left is not None:
                torch.testing.assert_close(left, right, atol=0, rtol=0)
        groups = runner.last_write_diagnostics["gate_by_key_type"]
        assert sum(group["alpha"]["count"] for group in groups.values()) == recorded.events["D1"]
        for group in groups.values():
            for gate in ("alpha", "beta", "drop"):
                item = group[gate]
                assert len(item["histogram_counts"]) == 20
                assert sum(item["histogram_counts"]) == item["count"]
        assert runner.memory._gate_event_buffer is None
    finally:
        runner.close()


def test_state_fork_and_detach_keep_type_metadata_and_all_value_paths():
    runner = make_runner()
    try:
        state = runner.write_blocks([runner.pilot.ids("A red key."),
                                     runner.pilot.ids("A tall tree.")])
        original_fingerprint = state_fingerprint(state)
        forked, detached = state.fork(), state.detach()
        assert isinstance(forked, V7State) and isinstance(detached, V7State)
        assert state.pending_appearance_slots
        for name in ("delta", "row_keys", "row_caps", "counts", "codes",
                     "weight_sums", "appearance_slots", "pending_appearance_slots",
                     "last_block_ids", "scores", "masks"):
            assert getattr(forked, name) is not getattr(state, name)
            assert getattr(forked, name).keys() == getattr(state, name).keys()
        for name in ("delta", "codes", "weight_sums", "scores", "masks"):
            assert all(not item.requires_grad for item in getattr(detached, name).values())
        assert all(not slot.value.requires_grad and not slot.code.requires_grad
                   for slots in detached.appearance_slots.values() for slot in slots)
        assert all(not slot.value.requires_grad and not slot.code.requires_grad
                   for slot in detached.pending_appearance_slots.values())
        assert detached.last_block_ids == state.last_block_ids
        assert detached.budget_history == state.budget_history
        assert detached.norm_history == state.norm_history
        assert detached.norm_history is not state.norm_history
        for name in ("alpha_values", "drop_values", "alpha_logits", "beta_logits", "drop_logits", "score_logits"):
            assert getattr(forked, name) is not getattr(state, name)
            assert all(not value.requires_grad for value in getattr(detached, name))
        forked.delta.clear()
        forked.scores.clear()
        forked.pending_appearance_slots.clear()
        forked.budget_history.append({"independent": True})
        assert state_fingerprint(state) == original_fingerprint
    finally:
        runner.close()


@pytest.mark.parametrize("first_only", [False, True])
def test_zero_mask_deletes_all_row_state_then_falls_back_and_rebirth_is_fresh(first_only):
    runner = make_runner()
    try:
        memory, state = runner.memory, runner.empty()
        keys = [("a", "b"), ("b",), ("c",)]
        memory.frequencies = KeyFrequency(1, {key: 1 for key in keys})
        memory.budget = 1.5
        scores = torch.tensor([-10., 10., 9.], requires_grad=True)
        rows = [add_row(runner, state, key, score=scores[index],
                        count=1 if first_only else 2, slots=not first_only)
                for index, key in enumerate(keys)]
        state.commits["D1"] = 2
        projected = memory._apply_budget(state.fork())
        removed, fallback = rows[:2]
        for name in ("delta", "row_keys", "row_caps", "counts", "codes",
                     "weight_sums", "appearance_slots", "pending_appearance_slots",
                     "last_block_ids", "scores", "masks"):
            assert removed not in getattr(projected, name), name
        assert removed in state.delta
        trace = memory.read_trace(projected, runner.pilot.ids("ab"))[-1]
        assert trace["row"] == fallback and trace["order"] == 1
        assert projected.budget_history[-1]["rows_before"] == 3
        assert projected.budget_history[-1]["rows_after"] == 2
        assert projected.budget_history[-1]["weighted_sum"] == pytest.approx(1.5, abs=1e-6)

        memory.budget = 100.
        set_constant_writer(runner)
        born = direct_write(runner, projected, "ab")
        assert born.counts[removed] == 1
        assert removed not in born.appearance_slots
        assert born.last_block_ids[removed] == 2
        assert born.collision_replacements == projected.collision_replacements
        first_value = born.pending_appearance_slots[removed].value.detach().clone()
        repeated = direct_write(runner, born, "ab")
        assert repeated.counts[removed] == 2
        assert [slot.block_id for slot in repeated.appearance_slots[removed]] == [2, 3]
        assert torch.equal(repeated.appearance_slots[removed][0].value, first_value)
        assert removed not in repeated.pending_appearance_slots
    finally:
        runner.close()


def test_budget_cross_row_gradient_reaches_stored_logits_and_raw_values_do_not_shrink():
    runner = make_runner()
    try:
        memory, state = runner.memory, runner.empty()
        keys = [("a",), ("b",), ("c",)]
        memory.frequencies = KeyFrequency(1, {key: 1 for key in keys})
        memory.budget = 1.5
        scores = torch.tensor([-10., 10., 9.], requires_grad=True)
        rows = [add_row(runner, state, key, score=scores[index])
                for index, key in enumerate(keys)]
        originals = {row: value.clone() for row, value in state.delta.items()}
        projected = memory._apply_budget(state.fork())
        assert projected.masks[rows[1]].grad_fn is not None
        memory.read(projected, runner.pilot.ids("b")).sum().backward()
        temperature = scores.detach().double().std(correction=0).item()
        expected = torch.tensor([0., .5 / temperature, -.5 / temperature])
        torch.testing.assert_close(scores.grad, expected, atol=1e-7, rtol=1e-6)
        assert scores.grad.sum().abs() < 1e-7
        assert all(torch.equal(projected.delta[row], originals[row]) for row in projected.delta)
        twice = memory._apply_budget(projected.fork())
        assert all(torch.equal(twice.delta[row], originals[row]) for row in twice.delta)
    finally:
        runner.close()


def test_score_shift_is_only_for_budget_and_diagnostics_preserve_raw_beta_addition():
    runner = make_runner()
    try:
        set_constant_writer(runner, beta=.05, target=.4)
        expected_logit = math.log(.05 / .95)
        expected_addition = .05 * 3. * math.tanh(.4 / 3.)
        row = (0, runner.memory.hash_key(("a",)))
        for budget, expected_mask in ((10., 1.), (.25, .5)):
            runner.memory.budget = budget
            state = direct_write(runner, runner.empty(), "a")
            diagnostic = state.budget_history[-1]
            assert state.scores[row].item() == pytest.approx(expected_logit)
            assert state.delta[row][0].item() == pytest.approx(expected_addition)
            assert state.masks[row].item() == pytest.approx(expected_mask)
            assert diagnostic["score_min"] == pytest.approx(expected_logit)
            assert diagnostic["score_distribution_before"]["mean"] == pytest.approx(expected_logit)
            assert diagnostic["shifted_score_distribution_before"]["mean"] == pytest.approx(1.)
            assert diagnostic["q"] >= 0 and diagnostic["T"] == pytest.approx(1.)
            assert diagnostic["budget_slack"] >= 0
            assert diagnostic["complementarity_residual_after_rounding"] == 0
            assert diagnostic["weighted_sum"] == pytest.approx(.5 * expected_mask)
    finally:
        runner.close()


def test_alpha_averages_transformed_events_and_has_retention_gradient():
    class EventGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.))

        def forward(self, features):
            zeros = torch.zeros_like(features[:, 0])
            return torch.stack((self.scale * features[:, 0], zeros, zeros, zeros), -1)

    runner = make_runner()
    try:
        set_constant_writer(runner)
        runner.writer.gate_head = EventGate()
        state = runner.empty()
        row = add_row(runner, state, ("a",), score=torch.tensor(0.),
                      value=.1, count=1, slots=False)
        state.commits["D1"] = 1
        actual = direct_write(runner, state, "aa", [-8., 4.])
        transformed = torch.tensor([[-8., 0., 0.], [4., 0., 0.]]).softmax(-1)
        expected_alpha, expected_beta = transformed[:, 0].mean(), transformed[:, 1].mean()
        wrong_order = torch.tensor([-2., 0., 0.]).softmax(-1)[0]
        assert abs(float(expected_alpha - wrong_order)) > .1
        target = 3. * math.tanh(.4 / 3.)
        expected = .1 * expected_alpha + expected_beta * target
        torch.testing.assert_close(actual.delta[row][0], expected)
        actual.delta[row][0].backward()
        assert runner.writer.gate_head.scale.grad is not None
        assert abs(runner.writer.gate_head.scale.grad.item()) > 1e-5
    finally:
        runner.close()


def test_gate_feedback_stops_at_old_row_but_retention_target_and_gate_still_train():
    class FeedbackGate(nn.Module):
        def __init__(self, feature_width, row_width):
            super().__init__()
            self.feature_width, self.row_width = feature_width, row_width
            self.scale = nn.Parameter(torch.tensor(.7))

        def forward(self, features):
            old = features[:, self.feature_width]
            difference = features[:, self.feature_width + self.row_width]
            zeros = torch.zeros_like(old)
            self.logits = torch.stack((self.scale * (2 * old + 3 * difference) + features[:, 0],
                                       -.4 * features[:, 0], zeros, difference), -1)
            return self.logits

    runner = make_runner()
    try:
        set_constant_writer(runner, target=.4)
        state = direct_write(runner, runner.empty(), "a")
        row = (0, runner.memory.hash_key(("a",)))
        old = torch.linspace(-.2, .2, runner.memory.config.row_dim, requires_grad=True)
        state.delta[row] = old
        gate = FeedbackGate(4 * runner.memory.config.hidden_size + runner.memory.config.head_dim,
                            runner.memory.config.row_dim)
        runner.writer.gate_head = gate
        written = direct_write(runner, state, "aa", [-1., 2.])

        assert torch.autograd.grad(gate.logits[:, 0].sum(), old, allow_unused=True,
                                   retain_graph=True)[0] is None
        # The two unigram events have different gates. Only their mean
        # retention coefficient carries a gradient to this historical row.
        alpha = gate.logits[:2, :3].softmax(-1)[:, 0].mean().detach()
        jacobian = torch.stack([torch.autograd.grad(value, old, retain_graph=True)[0]
                                for value in written.delta[row]])
        torch.testing.assert_close(jacobian, alpha * torch.eye(len(old)), atol=1e-7, rtol=1e-7)
        target_bias = runner.writer.target_head[-1].bias
        target_through_gate = torch.autograd.grad(gate.logits[:, 0].sum(), target_bias,
                                                  retain_graph=True)[0]
        assert target_through_gate[0].abs() > .1
        target_gradient, gate_gradient = torch.autograd.grad(written.delta[row].sum(),
                                                            (target_bias, gate.scale))
        assert torch.isfinite(target_gradient).all() and target_gradient.abs().sum() > 0
        assert torch.isfinite(gate_gradient) and gate_gradient.abs() > 0
    finally:
        runner.close()


def test_mixed_code_forgets_drop_mass_without_routing_gradient_into_write_gates():
    runner = make_runner()
    try:
        set_constant_writer(runner, alpha=.1, beta=.2)
        state = direct_write(runner, runner.empty(), "a", [1.])
        row = (0, runner.memory.hash_key(("a",)))
        old_code = state.codes[row].detach().requires_grad_()
        state.codes[row] = old_code
        previous_sum = state.weight_sums[row].item()
        written = direct_write(runner, state, "a", [-2.])
        current_code = written.appearance_slots[row][-1].code
        torch.testing.assert_close(written.codes[row], .1 * old_code + .2 * current_code)
        assert written.weight_sums[row].item() == pytest.approx(.1 * previous_sum + .2)
        assert written.codes[row].norm() <= written.weight_sums[row] + 1e-7
        old_gradient, gate_gradient, projection_gradient = torch.autograd.grad(
            written.codes[row].sum(), (old_code, runner.writer.gate_head[-1].bias,
                                      runner.writer.readout_gate.code_projection.weight), allow_unused=True)
        torch.testing.assert_close(old_gradient, torch.full_like(old_code, .1))
        assert gate_gradient is None
        assert torch.isfinite(projection_gradient).all() and projection_gradient.abs().sum() > 0
    finally:
        runner.close()


def test_score_and_threeway_output_gradients_are_independent():
    runner = make_runner()
    try:
        set_constant_writer(runner, alpha=.3, beta=.2, score=-7.)
        row = (0, runner.memory.hash_key(("a",)))
        state = direct_write(runner, runner.empty(), "a")
        bias = runner.writer.gate_head[-1].bias
        value_gradient = torch.autograd.grad(state.delta[row][0], bias, retain_graph=True)[0]
        score_gradient = torch.autograd.grad(state.scores[row], bias)[0]
        assert torch.count_nonzero(value_gradient[:3]) == 3 and value_gradient[3] == 0
        torch.testing.assert_close(score_gradient, torch.tensor([0., 0., 0., 1.]), atol=0, rtol=0)
        initial_value = state.delta[row].detach().clone()
        with torch.no_grad():
            bias[3].add_(30.)
        changed_score = direct_write(runner, runner.empty(), "a")
        assert changed_score.scores[row].item() == pytest.approx(23.)
        torch.testing.assert_close(changed_score.delta[row], initial_value, atol=0, rtol=0)
        with torch.no_grad():
            bias[1].add_(2.)
        changed_beta = direct_write(runner, runner.empty(), "a")
        assert changed_beta.scores[row].item() == pytest.approx(23.)
        assert changed_beta.delta[row][0] > initial_value[0]
    finally:
        runner.close()


def test_convex_multi_event_recurrence_is_bounded_without_post_mix_projection():
    runner = make_runner()
    try:
        set_constant_writer(runner, alpha=.45, beta=.5, target=100.)
        state = runner.empty()
        for _ in range(32):
            state = direct_write(runner, state, "aaaa")
            for row, value in state.delta.items():
                assert value.norm() <= state.row_caps[row] * (1 + 8 * torch.finfo(value.dtype).eps)
            state = state.detach()
        probabilities = torch.stack((torch.cat(state.alpha_values), torch.cat(state.beta_values["D1"]),
                                     torch.cat(state.drop_values)), dim=-1)
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(len(probabilities)), atol=1e-7, rtol=0)
        diagnostic = runner.memory.diagnostics(state)
        assert diagnostic["drop"]["mean"] == pytest.approx(.05, abs=1e-7)
        assert diagnostic["score_logit"]["mean"] == pytest.approx(math.log(.05 / .95))
        assert diagnostic["threeway_saturation"]["event_fraction_exact_one"] == 0
        assert diagnostic["T_at_floor_fraction"] == 1.
        assert all(block["T_at_floor"] for block in diagnostic["budget_blocks"])
        assert len(diagnostic["norm_blocks"]) == 32
        assert diagnostic["norm_summary"]["target"]["all_finite"]
        assert diagnostic["norm_summary"]["mixed"]["all_finite"]
        assert diagnostic["norm_summary"]["mixed"]["stable_norm_over_cap_max"] <= 1 + 1e-6
    finally:
        runner.close()


@pytest.mark.parametrize("gate_bias", [
    [-60., -60., 0., -3.],
    [-1000., -1000., 0., -3.],
    [1000., -1000., -1000., -3.],
    [-1000., 1000., -1000., -3.],
])
def test_tiny_and_saturated_threeway_writes_have_finite_gradients(gate_bias):
    runner = make_runner()
    try:
        set_constant_writer(runner, target=100.)
        with torch.no_grad():
            runner.writer.gate_head[-1].bias.copy_(torch.tensor(gate_bias))
        with torch.autograd.set_detect_anomaly(True, check_nan=True):
            state = direct_write(runner, runner.empty(), "aa")
            loss = sum(value.sum() for value in state.delta.values())
            gradients = torch.autograd.grad(loss, [p for p in runner.writer.parameters() if p.requires_grad],
                                            allow_unused=True)
        assert all(torch.isfinite(value).all() for value in state.delta.values())
        assert all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients)
        assert all(value.norm() <= state.row_caps[row] * (1 + 8 * torch.finfo(value.dtype).eps)
                   for row, value in state.delta.items())
    finally:
        runner.close()


@pytest.mark.parametrize("magnitude", [0., 1e-40, 1e-30, 1e-23, 1e-21, 1e-10, .1, 100.])
def test_inherited_smooth_target_cap_is_finite_at_zero_and_tiny_norms(magnitude):
    # Its numerator C*tanh(r/C) shrinks with r; unlike C/r in the removed
    # hard cap, its denominator derivative does not form C/r**2 at tiny r.
    from looped_delta_ngram.memory.v4 import smooth_target_cap
    targets = torch.full((4, 4096), magnitude, requires_grad=True)
    caps = torch.tensor([.01, .1, 3., 32.])
    with torch.autograd.set_detect_anomaly(True, check_nan=True):
        values = smooth_target_cap(targets, caps)
        gradient = torch.autograd.grad(values.sum(), targets)[0]
    assert torch.isfinite(values).all() and torch.isfinite(gradient).all()
    if magnitude == 0.:
        torch.testing.assert_close(gradient, torch.ones_like(gradient), atol=0, rtol=0)


def test_detached_scaled_norm_diagnostics_distinguish_underflow_and_exact_zero():
    values = torch.tensor([[0., 0.], [1e-30, 1e-30], [3., 4.]], requires_grad=True)
    summary = row_norm_diagnostics(values, torch.ones(3))
    assert summary["rows"] == 3 and summary["all_finite"]
    assert summary["exact_zero_component_rows"] == 1
    assert summary["native_zero_norm_rows"] == 2
    assert summary["native_zero_with_nonzero_components_rows"] == 1
    assert summary["nearzero_rows"] == 2
    assert summary["nearzero_nonzero_rows"] == 1
    assert summary["nearzero_norm_cap_ratio_threshold"] == 1e-12
    assert summary["stable_norm_min"] == 0 and summary["stable_norm_max"] == 5
    tiny = row_norm_diagnostics(values[1:2], torch.ones(1))
    assert tiny["stable_norm_min"] == pytest.approx(math.sqrt(2.) * 1e-30, rel=1e-6)
    world = summarize_norm_diagnostics([{"block": 1, "target": summary, "mixed": tiny}])
    assert world["target"]["native_zero_with_nonzero_components_rows"] == 1
    assert world["mixed"]["stable_norm_min"] > 0
    assert values.grad is None
    values.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values), atol=0, rtol=0)


def test_norm_diagnostics_record_nonfinite_without_nonfinite_json_scalars():
    values = torch.tensor([[float("nan"), 0.], [float("inf"), 0.], [1., 0.]])
    summary = row_norm_diagnostics(values, torch.ones(3))
    assert not summary["all_finite"] and not summary["all_components_finite"]
    assert summary["nonfinite_component_rows"] == 2
    assert summary["stable_nonfinite_norm_rows"] == 2
    assert summary["stable_norm_min"] == summary["stable_norm_max"] == 1.
    import json
    json.dumps(summary, allow_nan=False)


def test_first_appearance_keeps_raw_pending_slot_and_later_slots_exclude_beta_old_and_mask():
    runner = make_runner()
    try:
        set_constant_writer(runner, beta=.5, target=4.)
        state = direct_write(runner, runner.empty(), "a", [1.])
        row = (0, runner.memory.hash_key(("a",)))
        addition = .5 * 3. * math.tanh(4. / 3.)
        occurrence = 3. * math.tanh(4. / 3.)
        assert state.delta[row][0].item() == pytest.approx(addition)
        assert not state.appearance_slots
        assert state.pending_appearance_slots[row].value[0].item() == pytest.approx(occurrence)
        assert runner.memory.gated_read(state, runner.pilot.ids("a")).available.tolist() == [[True, False, False]]
        first_code = state.pending_appearance_slots[row].code.clone()
        torch.testing.assert_close(first_code, 2. * state.codes[row])
        storage = state.storage_stats()
        assert storage["pending_occurrence_slots"] == 1
        assert storage["logical_bytes_by_component"]["pending_occurrence_values"] == 16 * 4
        assert storage["logical_bytes_by_component"]["pending_occurrence_codes"] == 4 * 4
        assert storage["logical_table_tensor_bytes"] == sum(storage["logical_bytes_by_component"].values())
        assert storage["unique_table_tensor_storage_bytes"] == storage["logical_table_tensor_bytes"]
        state.masks[row] = torch.tensor(.1)
        prior = state_fingerprint(state)
        second = direct_write(runner, state, "a", [2.])
        slots = second.appearance_slots[row]
        assert state_fingerprint(state) == prior
        assert row not in second.pending_appearance_slots
        assert slots[0].value[0].item() == pytest.approx(occurrence)
        assert slots[1].value[0].item() == pytest.approx(occurrence)
        assert torch.equal(slots[0].code, first_code)
        assert runner.memory.gated_read(second, runner.pilot.ids("a")).available.tolist() == [[True, True, True]]
        assert second.delta[row][0].item() == pytest.approx(1.45 * addition)
        third = direct_write(runner, second, "a", [3.])
        assert third.delta[row][0].item() == pytest.approx((1. + .45 + .45 ** 2) * addition)
        assert third.delta[row].norm().item() < 3.
        assert [slot.block_id for slot in third.appearance_slots[row]] == [1, 2]
        assert all(slot.value[0].item() == pytest.approx(occurrence)
                   for slot in third.appearance_slots[row])
    finally:
        runner.close()


def test_multi_event_occurrence_keeps_unweighted_capped_values_and_matching_codes():
    class FeatureTarget(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.))
            self.register_buffer("axis", torch.nn.functional.one_hot(torch.tensor(0), width).float())

        def forward(self, features):
            return self.scale * features[:, :1] * self.axis[None, :]

    class FeatureGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.))

        def forward(self, features):
            beta = self.scale * features[:, 0]
            zeros = torch.zeros_like(beta)
            return torch.stack((zeros, beta, zeros, zeros), -1)

    runner = make_runner()
    try:
        runner.writer.target_head = FeatureTarget(runner.memory.config.row_dim)
        runner.writer.gate_head = FeatureGate()
        with torch.no_grad():
            runner.writer.head_embedding.weight.zero_()
            runner.writer.head_embedding.weight[:, 0] = 1.
            projection = runner.writer.readout_gate.code_projection.weight
            projection.zero_()
            projection[0, 0] = 1.
            projection[1, 4 * runner.memory.config.hidden_size] = 1.
        first = direct_write(runner, runner.empty(), "a", [1.])
        state = direct_write(runner, first, "aa", [4., -1.])
        row = (0, runner.memory.hash_key(("a",)))
        current = state.appearance_slots[row][-1]
        capped = torch.tensor([3. * math.tanh(4. / 3.), 3. * math.tanh(-1. / 3.)])
        expected_code = torch.tensor([(4. / math.sqrt(17.) - 1. / math.sqrt(2.)) / 2.,
                                      (1. / math.sqrt(17.) + 1. / math.sqrt(2.)) / 2., 0., 0.])
        assert current.value[0].item() == pytest.approx(capped.mean().item())
        beta = torch.tensor([[0., 4., 0.], [0., -1., 0.]]).softmax(-1)[:, 1]
        assert abs(current.value[0].item() - (beta * capped).mean().item()) > .1
        torch.testing.assert_close(current.code, expected_code)
        assert all(slot.value.norm() <= 3. and slot.code.norm() <= 1. + 1e-7
                   for slot in state.appearance_slots[row])
        gate_gradient, target_gradient, code_gradient = torch.autograd.grad(
            current.value.sum() + current.code.sum(), (runner.writer.gate_head.scale,
                runner.writer.target_head.scale, projection), allow_unused=True)
        assert gate_gradient is None
        assert torch.isfinite(target_gradient) and target_gradient.abs() > 0
        assert torch.isfinite(code_gradient).all() and code_gradient.abs().sum() > 0
    finally:
        runner.close()


@pytest.mark.parametrize("old_writes", [1, 2])
def test_collision_replaces_pending_or_public_slots_without_resurrecting_old_key(monkeypatch, old_writes):
    runner = make_runner()
    try:
        monkeypatch.setattr(runner.memory, "hash_key", lambda key: 0)
        set_constant_writer(runner, alpha=.3, beta=.2, target=.4)
        state = runner.empty()
        for _ in range(old_writes):
            state = direct_write(runner, state, "a")
        before = state_fingerprint(state)
        set_constant_writer(runner, alpha=.3, beta=.2, target=1.2)
        replacement = direct_write(runner, state, "b")
        row = (0, 0)
        assert state_fingerprint(state) == before
        assert replacement.collision_replacements == state.collision_replacements + 1
        assert replacement.row_keys[row] == ("b",) and replacement.counts[row] == 1
        assert row not in replacement.appearance_slots
        expected = 3. * math.tanh(1.2 / 3.)
        assert replacement.pending_appearance_slots[row].value[0].item() == pytest.approx(expected)
        repeated = direct_write(runner, replacement, "b")
        assert row not in repeated.pending_appearance_slots
        assert [slot.block_id for slot in repeated.appearance_slots[row]] == [old_writes, old_writes + 1]
        assert all(slot.value[0].item() == pytest.approx(expected)
                   for slot in repeated.appearance_slots[row])
    finally:
        runner.close()


def test_source_encoding_reads_masked_mixed_and_never_calls_readout_gate(monkeypatch):
    runner = make_runner()
    try:
        state = runner.empty()
        row = add_row(runner, state, ("a",), score=torch.tensor(0.), slots=True)
        state.delta[row] = torch.arange(16, dtype=torch.float32) * .1
        state.masks[row] = torch.tensor(.25)
        equivalent = state.fork()
        equivalent.delta[row] = state.delta[row] * .25
        equivalent.masks[row] = torch.tensor(1.)
        empty = runner.empty()

        def forbidden(*args, **kwargs):
            raise AssertionError("source encoding called slot routing/opening")

        monkeypatch.setattr(runner.writer.readout_gate, "forward", forbidden)
        with torch.no_grad():
            masked, _ = runner.encode(runner.pilot.ids("a"), state)
            scaled, _ = runner.encode(runner.pilot.ids("a"), equivalent)
            plain, _ = runner.encode(runner.pilot.ids("a"), empty)
        torch.testing.assert_close(masked, scaled, atol=0, rtol=0)
        assert not torch.equal(masked, plain)
        assert runner._gate_encoding_depth == 0
    finally:
        runner.close()


def test_qa_injection_applies_gamma_and_mask_once_force_mixed_keeps_gamma():
    runner = make_runner()
    try:
        state = runner.empty()
        row = add_row(runner, state, ("a",), score=torch.tensor(0.), value=2.)
        mask = torch.tensor(.3, requires_grad=True)
        state.masks[row] = mask
        gate = runner.writer.readout_gate
        with torch.no_grad():
            gate.tau.zero_()
            gate.bias_mixed.zero_()
            gate.bias_occurrence.fill_(2.)
        # All codes are zero, so gamma is exactly 0.5. Occurrence tie picks
        # its oldest slot; make its value different from the mixed row.
        old, new = state.appearance_slots[row]
        state.appearance_slots[row] = (AppearanceSlot(old.block_id, old.value * 3, old.code), new)
        runner.set_readout_condition("normal")
        residual = runner.native(state, runner.pilot.ids("a"))
        assert isinstance(residual, RollingResidual)
        actual = residual(torch.zeros(1, 16))
        assert actual[0, 0].item() == pytest.approx(.5 * .3 * 6.)
        actual.sum().backward()
        assert mask.grad.item() == pytest.approx(.5 * 6.)
        runner.set_readout_condition("force_mixed")
        mixed = runner.native(state, runner.pilot.ids("a"))(torch.zeros(1, 16))
        assert mixed[0, 0].item() == pytest.approx(.5 * .3 * 2.)
        assert not gate.force_open
    finally:
        runner.close()


@pytest.mark.parametrize("arm", ["R", "X"])
def test_real_tiny_backbone_loss_reaches_beta_and_alpha_with_frozen_base(arm):
    runner = make_runner(arm)
    try:
        runner.set_readout_condition("force_mixed")
        state = runner.write_blocks([runner.pilot.ids("A red key."),
                                     runner.pilot.ids("A tall tree.")])
        assert state.budget_history and any(item["bound"] for item in state.budget_history)
        runner.question_loss(state, question()).loss_sum.backward()
        gradients = runner.writer.gate_head[-1].bias.grad
        assert gradients is not None and torch.isfinite(gradients).all()
        assert gradients[0].abs() > 0 and gradients[1].abs() > 0
        assert all(not parameter.requires_grad and parameter.grad is None
                   for parameter in runner.pilot.base.parameters())
    finally:
        runner.close()


def test_activation_recomputation_preserves_budget_loss_and_writer_gradients():
    direct, recompute = make_runner(), make_runner(recompute=True)
    try:
        for runner in (direct, recompute):
            runner.set_readout_condition("force_mixed")
        states = [runner.write_blocks([runner.pilot.ids("A red key."),
                                       runner.pilot.ids("A tall tree.")])
                  for runner in (direct, recompute)]
        losses = [runner.question_loss(state, question()).loss_sum
                  for runner, state in zip((direct, recompute), states)]
        torch.testing.assert_close(losses[0], losses[1], atol=1e-7, rtol=1e-6)
        for loss in losses:
            loss.backward()
        for (left_name, left), (right_name, right) in zip(
                direct.writer.named_parameters(), recompute.writer.named_parameters()):
            assert left_name == right_name
            if left.grad is None or right.grad is None:
                assert left.grad is None and right.grad is None
            else:
                torch.testing.assert_close(left.grad, right.grad, atol=1e-7, rtol=1e-5,
                                           msg=left_name)
    finally:
        direct.close()
        recompute.close()

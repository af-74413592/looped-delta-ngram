"""CPU oracle checks for the shared Qwen3.8 training/inference mask solve."""
from dataclasses import fields
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v7_budget import (
    _solve_fixed_temperature as oracle_fixed_temperature,
    solve_write_budget,
)
from looped_delta_ngram.train.qwen38.budget import (
    COLD_BISECTION_STEPS,
    TEMPERATURE_FLOOR,
    WARM_ACTIVE_SET_STEPS,
    _locate,
    _solve_fixed_temperature,
    solve_budget,
)


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def assert_oracle_fields(result, oracle):
    """Compare every frozen V7 field, including the disclosed rounding."""
    for field in fields(oracle):
        actual, expected = getattr(result, field.name), getattr(oracle, field.name)
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0,
                                       msg=lambda msg: f"{field.name}: {msg}")
            assert actual.requires_grad == expected.requires_grad, field.name
        else:
            assert actual == expected, field.name


def differentiable_outputs(result):
    return torch.cat((result.m.double(), result.q.reshape(1), result.shifted_scores,
                      result.weighted_sum.reshape(1), result.rounding_deficit.reshape(1),
                      result.native_weighted_sum.double().reshape(1)))


def random_case(seed, dtype=torch.float64, size=None):
    generator = torch.Generator().manual_seed(seed)
    size = 3 + seed % 30 if size is None else size
    scores = torch.randn(size, generator=generator, dtype=dtype) * (1 + seed % 6)
    frequencies = torch.rand(size, generator=generator, dtype=dtype) * .95 + .05
    budget = float(frequencies.double().sum()) * (.1 + .8 * (seed % 13) / 13)
    return scores, frequencies, budget


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [3, 128, 4096])
def test_cold_and_warm_match_all_oracle_fields_and_score_gradients(dtype, size):
    scores, p, budget = random_case(19, dtype, size)
    scores.requires_grad_()
    oracle = solve_write_budget(scores, p, budget)
    cold = solve_budget(scores, p, budget=budget)
    warm = solve_budget(scores, p, budget=budget, warm_start_q=cold.q)
    assert_oracle_fields(cold, oracle)
    assert_oracle_fields(warm, oracle)
    assert cold.diagnostics.path == "cold_bisection"
    assert not cold.diagnostics.warm_start_provided
    assert cold.diagnostics.cold_iterations == COLD_BISECTION_STEPS
    assert warm.diagnostics.path == "warm_active_set"
    assert warm.diagnostics.warm_iterations == 1
    assert warm.diagnostics.cold_iterations == 0
    assert warm.diagnostics.fallback_reason is None
    outputs = [differentiable_outputs(result) for result in (oracle, cold, warm)]
    weights = torch.linspace(-.7, 1.3, outputs[0].numel(), dtype=torch.float64)
    gradients = [torch.autograd.grad(values @ weights, scores)[0] for values in outputs]
    torch.testing.assert_close(gradients[1], gradients[0], atol=0, rtol=0)
    torch.testing.assert_close(gradients[2], gradients[0], atol=0, rtol=0)
    assert torch.isfinite(gradients[2]).all()
    assert warm.q >= 0 and ((warm.m >= 0) & (warm.m <= 1)).all()
    assert warm.weighted_sum <= budget and warm.native_weighted_sum <= budget
    assert 0 <= warm.rounding_deficit <= 32 * torch.finfo(dtype).eps * max(1., budget)


@pytest.mark.parametrize("factor", [.01, .3, .8, 1.2, 2., 10.])
@pytest.mark.parametrize("seed", [0, 4, 10, 17, 18])
def test_stale_hints_recompute_solution_or_fall_back_without_changing_fields(seed, factor):
    scores, p, budget = random_case(seed)
    oracle = solve_write_budget(scores, p, budget)
    result = solve_budget(scores, p, budget=budget, warm_start_q=oracle.q * factor)
    assert_oracle_fields(result, oracle)
    assert result.diagnostics.warm_start_provided
    assert 1 <= result.diagnostics.warm_iterations <= WARM_ACTIVE_SET_STEPS
    if result.diagnostics.path == "cold_bisection":
        assert result.diagnostics.fallback_reason is not None
        assert result.diagnostics.cold_iterations == COLD_BISECTION_STEPS


def test_active_set_iterations_reach_a_new_q_and_limit_exhaustion_uses_cold_oracle():
    scores, p, budget = random_case(4)
    oracle = solve_write_budget(scores, p, budget)
    hint = oracle.q * .3
    result = solve_budget(scores, p, budget=budget, warm_start_q=hint)
    assert result.diagnostics.path == "warm_active_set"
    assert result.diagnostics.warm_iterations == 3
    assert result.q != hint
    assert_oracle_fields(result, oracle)
    scores, p, budget = random_case(10)
    scores.requires_grad_()
    oracle = solve_write_budget(scores, p, budget)
    result = solve_budget(scores, p, budget=budget, warm_start_q=oracle.q * .01)
    assert result.diagnostics.path == "cold_bisection"
    assert result.diagnostics.warm_iterations == WARM_ACTIVE_SET_STEPS
    assert result.diagnostics.fallback_reason == "unstable_active_set"
    assert_oracle_fields(result, oracle)
    weights = torch.linspace(-1., 2., scores.numel(), dtype=torch.float64)
    expected_gradient = torch.autograd.grad(oracle.m @ weights + oracle.q, scores)[0]
    actual_gradient = torch.autograd.grad(result.m @ weights + result.q, scores)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)


def test_changing_frequencies_temperature_minimum_budget_and_row_count_recomputes_all():
    scores = torch.tensor([-2., -1.8, -1.4, -.9], dtype=torch.float64)
    p = torch.tensor([.9, .5, .2, .7], dtype=torch.float64)
    previous = solve_budget(scores, p, budget=.8)
    cases = [
        (scores, p.flip(0), .8),
        (scores * 9, p, .8),
        (scores + 128, p, .8),
        (torch.tensor([-10., -1.8, -1.4, -.9], dtype=torch.float64), p, .8),
        (scores[:2], p[:2], .4),
        (torch.cat((scores, scores + 2)), torch.cat((p, p * .2)), 1.1),
        (scores, p, .2),
    ]
    for next_scores, next_p, next_budget in cases:
        next_scores = next_scores.detach().requires_grad_()
        oracle = solve_write_budget(next_scores, next_p, next_budget)
        warm = solve_budget(next_scores, next_p, budget=next_budget, warm_start_q=previous.q)
        assert_oracle_fields(warm, oracle)
        weights = torch.arange(next_scores.numel(), dtype=torch.float64) + .3
        expected_gradient = torch.autograd.grad((oracle.m * weights).sum() + oracle.q, next_scores)[0]
        actual_gradient = torch.autograd.grad((warm.m * weights).sum() + warm.q, next_scores)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)
        previous = warm


def test_previous_block_q_is_only_a_detached_hint_and_never_a_history_gradient():
    old_scores = torch.tensor([.1, .2, .3], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.5, .6, .8], dtype=torch.float64)
    previous = solve_budget(old_scores, p, budget=.8)
    new_scores = torch.tensor([.12, .24, .31], dtype=torch.float64, requires_grad=True)
    result = solve_budget(new_scores, p, budget=.7, warm_start_q=previous.q)
    assert result.diagnostics.path == "warm_active_set"
    assert result.q != previous.q
    new_gradient, old_gradient, hint_gradient = torch.autograd.grad(
        result.q + result.m[0], (new_scores, old_scores, previous.q), allow_unused=True)
    assert new_gradient is not None and new_gradient.abs().sum() > 0
    assert old_gradient is None and hint_gradient is None


@pytest.mark.parametrize("warm", [False, True])
def test_fixed_min_temperature_jacobian_preserves_cross_row_projection(warm):
    scores = torch.tensor([.6, .62, .64], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.9, .5, .2], dtype=torch.float64)
    T, minimum = torch.tensor(1., dtype=torch.float64), scores.detach().min()
    hint = solve_write_budget(scores, p, .8).q if warm else None
    def values(value):
        result = _solve_fixed_temperature(value, p, .8, T, minimum, warm_start_q=hint)
        return torch.cat((result.m, result.q.reshape(1)))
    def oracle_values(value):
        result = oracle_fixed_temperature(value, p, .8, T, minimum)
        return torch.cat((result.m, result.q.reshape(1)))
    jacobian = torch.autograd.functional.jacobian(values, scores)
    oracle_jacobian = torch.autograd.functional.jacobian(oracle_values, scores)
    torch.testing.assert_close(jacobian, oracle_jacobian, atol=0, rtol=0)
    numerical = torch.stack([
        (values(scores.detach() + 1e-5 * direction) - values(scores.detach() - 1e-5 * direction)) / 2e-5
        for direction in torch.eye(3, dtype=torch.float64)
    ], dim=1)
    torch.testing.assert_close(jacobian, numerical, atol=2e-9, rtol=2e-8)
    projection = torch.eye(3, dtype=torch.float64) - torch.outer(p, p) / p.square().sum()
    torch.testing.assert_close(jacobian[:3], projection, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(jacobian[3], p / p.square().sum(), atol=1e-14, rtol=1e-14)
    assert jacobian[0, 1] < 0 and jacobian[1, 0] < 0


@pytest.mark.parametrize("scores,p,budget,degenerate", [
    ([], [], 0., "empty"),
    ([-10.], [.8], 0., "zero_budget"),
    ([-10., 3.], [.2, .7], 0., "zero_budget"),
    ([-10.], [.8], .3, None),
    ([-100., -4., 7.], [.3, .5, .2], 1., "unbound"),
    ([-100., -4., 7.], [.3, .5, .2], 10., "unbound"),
    ([-3.] * 8, [.5] * 8, 1., None),
    ([1e30, 1e30], [1., 1.], .5, None),
    ([0., 1e-300], [1., 1.], .5, None),
    ([5., -5.], [1., 1.], 1., "saturated_plateau"),
    ([1., 0.], [1., 1.], 1., "saturated_plateau"),
])
def test_degenerate_and_boundary_cases_match_frozen_oracle(scores, p, budget, degenerate):
    scores = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(p, dtype=torch.float64)
    oracle = solve_write_budget(scores, p, budget)
    result = solve_budget(scores, p, budget=budget, warm_start_q=oracle.q)
    assert_oracle_fields(result, oracle)
    assert result.degenerate == degenerate
    assert result.T >= TEMPERATURE_FLOOR and not result.T.requires_grad
    assert not result.score_min.requires_grad
    if degenerate in ("empty", "unbound", "zero_budget"):
        assert result.diagnostics.path == "direct"
        assert result.diagnostics.warm_iterations == result.diagnostics.cold_iterations == 0
    oracle_gradient = torch.autograd.grad(oracle.m.sum() + oracle.q, scores)[0]
    gradient = torch.autograd.grad(result.m.sum() + result.q, scores)[0]
    torch.testing.assert_close(gradient, oracle_gradient, atol=0, rtol=0)
    if degenerate == "saturated_plateau":
        assert result.diagnostics.path == "cold_bisection"
        assert result.diagnostics.fallback_reason == "saturated_plateau_requires_cold"
        assert not result.active.any() and not gradient.any()


@pytest.mark.parametrize("scores,p,budget,full", [
    ([10., 10., 0.], [.1, .2, .7], .3, [True, True, False]),
    ([0., 100.], [.7, .3], .1 + .2, [False, True]),
])
def test_cold_plateau_accepts_fp64_mass_roundoff_and_retains_conservative_masks(
        scores, p, budget, full):
    scores = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(p, dtype=torch.float64)
    full = torch.tensor(full)
    # The same mathematical .3 is rounded differently by .1 + .2. Both
    # signs of this residual formerly failed the exact-equality cold guard.
    assert float(p[full].sum()) != budget
    result = solve_budget(scores, p, budget=budget)
    tolerance = 32 * torch.finfo(torch.float64).eps * max(1., budget)
    assert result.degenerate == "saturated_plateau"
    assert result.diagnostics.path == "cold_bisection"
    assert not result.active.any() and torch.equal(result.upper, full)
    assert result.weighted_sum <= budget and result.native_weighted_sum <= budget
    assert 0 <= result.rounding_deficit <= tolerance
    assert torch.isfinite(result.q) and result.q >= 0
    gradient = torch.autograd.grad(result.m.sum() + result.q, scores)[0]
    assert not gradient.any()


@pytest.mark.parametrize("full_rows", [1, 10])
def test_cold_plateau_accepts_the_declared_scaled_tolerance_boundary(full_rows):
    # Large finite scores make the candidate collapse onto a clipping
    # boundary; no tensor operation or active-set decision is mocked.
    scores = torch.tensor([1.] + [1e20] * full_rows, dtype=torch.float64)
    p = torch.tensor([1.] + [.3] * full_rows, dtype=torch.float64)
    mass = float(p[1:].sum())
    budget = mass + 32 * torch.finfo(torch.float64).eps * max(1., mass)
    active, full, q, degenerate = _locate(scores, p, scores.new_tensor(1.), budget)
    assert degenerate == "saturated_plateau" and not active.any()
    assert torch.equal(full, torch.tensor([False] + [True] * full_rows))
    assert torch.isfinite(q) and q >= 0
    assert abs(float(p[full].sum()) - budget) <= (
        32 * torch.finfo(torch.float64).eps * max(1., budget))


@pytest.mark.parametrize("full_rows", [1, 10])
@pytest.mark.parametrize("residual", [64 * torch.finfo(torch.float64).eps, 1e-8])
def test_cold_plateau_still_rejects_residuals_outside_scaled_tolerance(full_rows, residual):
    scores = torch.tensor([1.] + [1e20] * full_rows, dtype=torch.float64)
    p = torch.tensor([1.] + [.3] * full_rows, dtype=torch.float64)
    mass = float(p[1:].sum())
    budget = mass + residual * max(1., mass)
    assert abs(mass - budget) > 32 * torch.finfo(torch.float64).eps * max(1., budget)
    with pytest.raises(FloatingPointError, match="empty active set.*rounding tolerance"):
        _locate(scores, p, scores.new_tensor(1.), budget)


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("budget", [1e-20, 1e-16])
def test_tiny_positive_budget_accepts_one_sided_zero_plateau_without_empty_reduction(rows, budget):
    scores = torch.zeros(rows, dtype=torch.float64, requires_grad=True)
    p = torch.full((rows,), 1. / rows, dtype=torch.float64)
    result = solve_budget(scores, p, budget=budget)
    assert result.bound and result.degenerate == "saturated_plateau"
    assert not result.active.any() and not result.upper.any()
    assert torch.isfinite(result.q) and result.q >= 0
    assert not result.m.any() and result.weighted_sum == 0
    assert result.native_weighted_sum == 0 and result.rounding_deficit == budget
    assert result.rounding_deficit <= 32 * torch.finfo(torch.float64).eps
    gradient = torch.autograd.grad(result.m.sum() + result.q, scores)[0]
    assert not gradient.any()


def test_cold_locator_all_full_endpoint_keeps_its_certified_q():
    scores = torch.ones(2, dtype=torch.float64)
    p = scores.clone()
    active, full, q, degenerate = _locate(scores, p, scores.new_tensor(1.), 2.)
    assert degenerate == "saturated_plateau" and not active.any() and full.all()
    assert torch.isfinite(q) and q >= 0
    assert torch.equal(((scores - q * p) / 1.).clamp(0., 1.), torch.ones_like(p))


@pytest.mark.parametrize("scores,p,budget,hint,reason", [
    ([8., 2., 12., 3.], [.125, .5, .625, .25], .125, "half_cold",
     "near_clipping_boundary"),
    ([4., 3., 8.], [.625, .75, .25], .6434854478455889, "nextdown_cold",
     "near_clipping_boundary"),
    ([19., 6., 20., 20.], [.5, .625, .125, .375], 1., 17.74552420708187,
     "saturated_plateau_requires_cold"),
    ([-17., -19., 10., -6.], [.625, .875, .625, .375], 1., 28.1420248799104,
     "saturated_plateau_requires_cold"),
])
def test_numerical_boundaries_and_interior_plateaus_preserve_cold_branch_and_gradients(
        scores, p, budget, hint, reason):
    scores = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(p, dtype=torch.float64)
    oracle = solve_write_budget(scores, p, budget)
    if hint == "half_cold":
        hint = oracle.q * .5
    elif hint == "nextdown_cold":
        hint = torch.nextafter(oracle.q.detach(), torch.zeros_like(oracle.q))
    result = solve_budget(scores, p, budget=budget, warm_start_q=hint)
    assert result.diagnostics.path == "cold_bisection"
    assert result.diagnostics.fallback_reason == reason
    assert_oracle_fields(result, oracle)
    # The pre-fix masks can look identical while q or the score Jacobian
    # differs. Check both q and a nonuniform weighted-mask derivative.
    weights = torch.arange(1, scores.numel() + 1, dtype=torch.float64)
    for field in ("q", "m"):
        actual = result.q if field == "q" else result.m @ weights
        expected = oracle.q if field == "q" else oracle.m @ weights
        actual_gradient = torch.autograd.grad(actual, scores, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(expected, scores, retain_graph=True)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)


@pytest.mark.parametrize("hint,reason", [
    (0., "empty_active_set"),
    (1e100, "empty_active_set"),
    (-1., "negative_warm_start"),
    (float("nan"), "nonfinite_warm_start"),
    (float("inf"), "nonfinite_warm_start"),
    (torch.tensor(float("nan")), "nonfinite_warm_start"),
])
def test_unusable_numeric_hints_have_explicit_cold_fallback(hint, reason):
    scores, p = torch.tensor([.1, .2, .3]), torch.tensor([.5, .6, .7])
    result = solve_budget(scores, p, budget=.8, warm_start_q=hint)
    assert_oracle_fields(result, solve_write_budget(scores, p, .8))
    assert result.diagnostics.path == "cold_bisection"
    assert result.diagnostics.fallback_reason == reason


@pytest.mark.parametrize("hint", [True, "0.5", [], torch.ones(1), torch.ones(()).half(), torch.tensor(1)])
def test_malformed_hint_type_or_shape_is_rejected(hint):
    with pytest.raises((ValueError, TypeError), match="warm_start_q"):
        solve_budget(torch.tensor([1.]), torch.tensor([.5]), budget=.2, warm_start_q=hint)


@pytest.mark.parametrize("case", ["shape", "nan", "frequency_zero", "frequency_high", "frequency_grad", "dtype",
                                  "budget_negative", "budget_nan", "budget_bool"])
def test_invalid_inputs_preserve_frozen_validation(case):
    scores, p, budget = torch.tensor([1., 2.]), torch.tensor([.3, .4]), .2
    if case == "shape": p = p[:1]
    elif case == "nan": scores[0] = float("nan")
    elif case == "frequency_zero": p[0] = 0
    elif case == "frequency_high": p[0] = 1.1
    elif case == "frequency_grad": p.requires_grad_()
    elif case == "dtype": scores = scores.half()
    elif case == "budget_negative": budget = -1.
    elif case == "budget_nan": budget = float("nan")
    else: budget = True
    with pytest.raises((ValueError, TypeError)):
        solve_budget(scores, p, budget=budget)


def test_budget_is_required_keyword_and_mixed_fp32_fp64_inputs_match_oracle():
    scores = torch.tensor([-1., 0., 1.], requires_grad=True)
    p = torch.tensor([.3, .5, .7], dtype=torch.float64)
    with pytest.raises(TypeError):
        solve_budget(scores, p)
    with pytest.raises(TypeError):
        solve_budget(scores, p, .8)
    oracle = solve_write_budget(scores, p, .8)
    result = solve_budget(scores, p, budget=.8, warm_start_q=oracle.q.float())
    assert_oracle_fields(result, oracle)


def test_unrepresentable_temperature_raises_instead_of_returning_a_bad_mask():
    scores = torch.tensor([-1e308, 1e308], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="represent"):
        solve_budget(scores, torch.ones_like(scores), budget=.5, warm_start_q=1.)

"""CPU checks of shifted V7 constraints and the fixed-T/fixed-min derivative."""
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v7_budget import TEMPERATURE_FLOOR, _solve_fixed_temperature, solve_write_budget


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("budget", [1., 10.])
def test_nonbinding_table_is_exactly_open_even_for_negative_logits(budget):
    z = torch.tensor([-100., -4., 7.], requires_grad=True)
    p = torch.tensor([.3, .5, .2], dtype=torch.float64)
    result = solve_write_budget(z, p, budget)
    assert not result.bound and result.degenerate == "unbound"
    assert torch.equal(result.m, torch.ones_like(z))
    assert result.upper.all() and not result.active.any()
    assert result.q.item() == 0 and result.weighted_sum.dtype == torch.float64
    assert result.score_min.item() == -100 and not result.score_min.requires_grad
    assert result.shifted_scores.min().item() == result.T.item()
    result.m.sum().backward()
    # No m=ones shortcut: the minimum row is exactly at clamp's upper
    # boundary and retains its ordinary local derivative with min/T frozen.
    torch.testing.assert_close(z.grad, torch.tensor([1 / result.T.item(), 0., 0.]))
    assert result.rounding_deficit.item() == 0
    assert result.weighted_sum.item() <= budget


def test_population_std_is_detached_and_equal_scores_use_floor():
    z = torch.tensor([-2., 0., 2.], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.7, .8, .9], dtype=torch.float64)
    result = solve_write_budget(z, p, 1.2)
    assert result.T.item() == pytest.approx(math.sqrt(8 / 3))
    assert result.T.grad_fn is None and not result.T.requires_grad
    equal = solve_write_budget(torch.full((8,), -3., requires_grad=True), torch.full((8,), .5), 1.)
    assert equal.T.item() == 1. and equal.q.item() == pytest.approx(1.5)
    assert equal.score_min.item() == -3 and not equal.score_min.requires_grad
    assert torch.equal(equal.shifted_scores, torch.full_like(equal.shifted_scores, TEMPERATURE_FLOOR))
    # The new floor preserves a fractional mask under an equal-score budget;
    # any directed-rounding adjustment remains explicitly accounted for.
    assert torch.all(equal.m <= .25)
    allowed = equal.rounding_deficit.item() / .5 + 1e-15
    torch.testing.assert_close(equal.m, torch.full((8,), .25), atol=allowed, rtol=0)
    assert equal.active.all() and equal.q.requires_grad


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("scores", [[-3., -3., -3.], [-3., -3. + 1e-10, -3. + 2e-10],
                                    [-1., 0., 1.], [-4., 0., 4.]])
def test_mask_jacobian_operator_norm_is_bounded_by_one(bound, scores):
    z = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.9, .5, .2], dtype=torch.float64)
    budget = .8 if bound else 10.
    result = solve_write_budget(z, p, budget)
    jacobian = torch.autograd.functional.jacobian(lambda value: solve_write_budget(value, p, budget).m, z)
    assert result.T.item() >= TEMPERATURE_FLOOR
    assert not result.T.requires_grad and not result.score_min.requires_grad
    assert torch.isfinite(jacobian).all()
    assert torch.linalg.matrix_norm(jacobian, ord=2).item() <= 1. + 1e-12
    assert torch.linalg.matrix_norm(jacobian, ord=2).item() <= 1 / result.T.item() + 1e-12
    if max(scores) - min(scores) < TEMPERATURE_FLOOR:
        assert result.T.item() == TEMPERATURE_FLOOR
    if bound:
        torch.testing.assert_close(p @ jacobian, torch.zeros_like(z), atol=1e-14, rtol=0)


def test_low_spread_scores_keep_both_rows_active_and_cap_cross_row_gradient():
    z = torch.tensor([-.1, .1], dtype=torch.float64, requires_grad=True)
    result = solve_write_budget(z, torch.ones_like(z), .5)
    assert result.T.item() == 1. and result.active.all()
    assert not result.T.requires_grad and not result.score_min.requires_grad
    torch.testing.assert_close(result.m, torch.tensor([.15, .35], dtype=torch.float64), atol=1e-14, rtol=0)
    gradient = torch.autograd.grad(result.m[0], z)[0]
    torch.testing.assert_close(gradient, torch.tensor([.5, -.5], dtype=torch.float64), atol=1e-14, rtol=0)
    assert result.weighted_sum.item() <= .5


def test_nonconstant_subnormal_score_spread_uses_floor_instead_of_failure():
    z = torch.tensor([0., 1e-300], dtype=torch.float64, requires_grad=True)
    result = solve_write_budget(z, torch.ones_like(z), .5)
    assert result.T.item() == TEMPERATURE_FLOOR
    result.m[0].backward()
    torch.testing.assert_close(z.grad, torch.tensor([.5, -.5], dtype=torch.float64), atol=1e-14, rtol=0)


def test_shifted_uniform_negative_counterexample_keeps_low_frequency_rows_open():
    z = torch.full((100,), -2.94, dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.8] * 20 + [.001] * 80, dtype=torch.float64)
    result = solve_write_budget(z, p, 10.)
    assert result.bound and result.q.item() == pytest.approx(TEMPERATURE_FLOOR * 6.08 / 12.80008, abs=1e-14)
    assert result.q.item() >= 0 and result.active.all()
    torch.testing.assert_close(result.m[:20], torch.full_like(z[:20], .6200023749851563))
    torch.testing.assert_close(result.m[20:], torch.full_like(z[20:], .9995250029687314))
    assert result.weighted_sum.item() <= 10
    assert result.weighted_sum.item() == pytest.approx(10., abs=32 * torch.finfo(z.dtype).eps * 10)
    assert result.score_min.item() == -2.94 and result.T.item() == TEMPERATURE_FLOOR


def test_fixed_temperature_full_jacobian_matches_finite_difference():
    # Both observed min and std must remain fixed in finite differences.
    z = torch.tensor([.6, .62, .64], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.9, .5, .2], dtype=torch.float64)
    temperature = torch.tensor(1., dtype=torch.float64)
    minimum = z.detach().min()
    def values(value):
        result = _solve_fixed_temperature(value, p, .8, temperature, minimum)
        return torch.cat((result.m, result.q.reshape(1)))
    jacobian = torch.autograd.functional.jacobian(values, z)
    epsilon = 1e-5
    numerical = []
    for direction in torch.eye(3, dtype=torch.float64):
        numerical.append((values(z.detach() + epsilon * direction) - values(z.detach() - epsilon * direction)) / (2 * epsilon))
    numerical = torch.stack(numerical, dim=1)
    assert torch.allclose(jacobian, numerical, atol=2e-9, rtol=2e-8)
    expected = torch.eye(3, dtype=torch.float64) - torch.outer(p, p) / p.square().sum()
    assert torch.allclose(jacobian[:3], expected, atol=1e-14, rtol=1e-14)
    assert torch.allclose(jacobian[3], p / p.square().sum(), atol=1e-14, rtol=1e-14)
    assert jacobian[0, 1] < 0 and jacobian[1, 0] < 0
    assert torch.allclose(p @ jacobian[:3], torch.zeros(3, dtype=torch.float64), atol=1e-14, rtol=0)


def test_fixed_temperature_saturated_rows_have_zero_gradient():
    z = torch.tensor([-.4, -.2, .8, 1.], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.5, .3, .8, .6], dtype=torch.float64)
    temperature = torch.tensor(.8, dtype=torch.float64)
    minimum = z.detach().min()
    def value(scores):
        return _solve_fixed_temperature(scores, p, 1.15, temperature, minimum).m
    result = _solve_fixed_temperature(z, p, 1.15, temperature, minimum)
    assert result.active.tolist() == [False, True, True, False]
    assert result.upper.tolist() == [False, False, False, True]
    jacobian = torch.autograd.functional.jacobian(value, z)
    assert not jacobian[0].any() and not jacobian[3].any()
    assert not jacobian[:, 0].any() and not jacobian[:, 3].any()
    for index in (1, 2):
        direction = torch.eye(4, dtype=torch.float64)[index]
        numerical = (value(z.detach() + 1e-5 * direction) - value(z.detach() - 1e-5 * direction)) / 2e-5
        assert torch.allclose(jacobian[:, index], numerical, atol=2e-9, rtol=2e-8)


def test_public_forward_shift_invariance_is_not_the_detached_min_derivative():
    z = torch.tensor([-2., -1., 0., 1.], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.2, .35, .5, .8], dtype=torch.float64)
    weights = torch.tensor([1., -2., 3., -4.], dtype=torch.float64)
    loss = (solve_write_budget(z, p, .9).m * weights).sum()
    derivative = torch.autograd.grad(loss, z)[0].sum()
    original = solve_write_budget(z.detach(), p, .9)
    shifted = solve_write_budget(z.detach() + 128., p, .9)
    torch.testing.assert_close(original.m, shifted.m, atol=0, rtol=0)
    torch.testing.assert_close(original.q, shifted.q, atol=0, rtol=0)
    # min is a stopped path. Autograd intentionally does not differentiate
    # the recomputed forward invariance; that would restore a forbidden path.
    assert abs(derivative.item()) > 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [3, 128, 4096, 49152])
def test_full_table_constraints_and_disclosed_rounding(dtype, size):
    generator = torch.Generator().manual_seed(17 + size)
    z = torch.randn(size, generator=generator, dtype=dtype) - 3.
    p = torch.rand(size, generator=generator, dtype=dtype) * .999 + .001
    budget = min(10., float(p.double().sum()) * .41)
    result = solve_write_budget(z.requires_grad_(), p, budget)
    assert result.bound and result.m.dtype == dtype
    assert torch.isfinite(result.m).all() and torch.isfinite(result.q)
    assert result.q.item() >= 0 and not result.score_min.requires_grad
    assert ((result.m >= 0) & (result.m <= 1)).all()
    assert (p.double() * result.m.double()).sum().item() <= budget
    assert result.native_weighted_sum.item() <= budget
    assert result.rounding_deficit.item() >= 0
    assert result.rounding_deficit.item() <= 32 * torch.finfo(dtype).eps * max(1., budget)
    assert torch.equal(result.weighted_sum, (p.double() * result.m.double()).sum())
    result.m.square().sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_all_saturated_plateau_and_boundary_choose_declared_zero_subgradient():
    p = torch.ones(2, dtype=torch.float64)
    for z, temperature in (([5., -5.], 5.), ([1., 0.], 1.)):
        scores = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        result = _solve_fixed_temperature(scores, p, 1., torch.tensor(temperature, dtype=torch.float64))
        assert result.degenerate == "saturated_plateau" and not result.active.any()
        assert torch.equal(result.m, torch.tensor([1., 0.], dtype=torch.float64))
        assert torch.equal(((result.shifted_scores - result.q * p) / result.T).clamp(0, 1), result.m)
        assert result.q.item() >= 0
        (result.m.sum() + result.q).backward()
        assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_zero_budget_empty_table_and_singleton():
    empty = solve_write_budget(torch.empty(0, requires_grad=True), torch.empty(0))
    assert not empty.bound and empty.T.item() == 1. and empty.m.numel() == 0
    assert not empty.T.requires_grad
    z = torch.tensor([-10.], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.8], dtype=torch.float64)
    closed = solve_write_budget(z, p, 0.)
    assert closed.degenerate == "zero_budget" and closed.m.item() == closed.weighted_sum.item() == 0
    assert closed.T.item() == 1. and not closed.T.requires_grad
    result = solve_write_budget(z, p, .3)
    assert result.T.item() == 1. and result.m.item() == pytest.approx(.375, abs=1e-14)
    assert not result.T.requires_grad
    result.m.sum().backward()
    assert z.grad.item() == pytest.approx(0., abs=1e-14)


def test_symmetric_scores_preserve_equal_masks_with_disclosed_rounding_and_coupled_gradient():
    z = torch.full((20,), -3., dtype=torch.float64, requires_grad=True)
    p = torch.full((20,), .5, dtype=torch.float64)
    result = solve_write_budget(z, p, 3.)
    # A directed scalar reduction repair can break exact tie symmetry by the
    # explicitly disclosed rounding loss, never by an undisclosed allocator.
    allowed = result.rounding_deficit.item() / p.min().item() + 8 * torch.finfo(z.dtype).eps
    assert torch.allclose(result.m, torch.full_like(z, .3), atol=allowed, rtol=0)
    gradient = torch.autograd.grad(result.m[0], z)[0]
    assert gradient[0] == pytest.approx(.95) and torch.allclose(gradient[1:], torch.full_like(z[1:], -.05))
    assert result.q.requires_grad and result.T.item() == TEMPERATURE_FLOOR


@pytest.mark.parametrize("case", ["shape", "nan", "frequency_zero", "frequency_high", "frequency_grad", "budget", "dtype"])
def test_invalid_inputs_fail_explicitly(case):
    z, p, budget = torch.tensor([1., 2.]), torch.tensor([.3, .4]), .2
    if case == "shape": p = p[:1]
    elif case == "nan": z[0] = float("nan")
    elif case == "frequency_zero": p[0] = 0
    elif case == "frequency_high": p[0] = 1.1
    elif case == "frequency_grad": p.requires_grad_()
    elif case == "budget": budget = -1.
    else: z = z.half()
    with pytest.raises((ValueError, TypeError)):
        solve_write_budget(z, p, budget)


def test_large_constant_scores_are_stably_cancelled_before_the_budget_solve():
    z = torch.full((2,), 1e30, dtype=torch.float64)
    result = solve_write_budget(z, torch.ones_like(z), .5)
    assert torch.equal(result.shifted_scores, torch.full_like(z, TEMPERATURE_FLOOR))
    assert result.q.item() == pytest.approx(.75)
    torch.testing.assert_close(result.m, torch.full_like(z, .25), atol=1e-15, rtol=0)


def test_unrepresentable_temperature_is_an_explicit_failure_not_a_budget_violation():
    z = torch.tensor([-1e308, 1e308], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="represent"):
        solve_write_budget(z, torch.ones_like(z), .5)

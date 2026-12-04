import pytest
import torch

from bucket_delta.budget import _solve_fixed_temperature, solve_write_budget


def test_unbound_retains_detached_min_boundary_gradient():
    z = torch.tensor([1., 2., 3.], dtype=torch.float64, requires_grad=True)
    r = solve_write_budget(z, torch.tensor([.2, .3, .4], dtype=torch.float64), 1.)
    torch.testing.assert_close(r.m, torch.ones_like(z))
    r.m.sum().backward()
    torch.testing.assert_close(z.grad, torch.tensor([1., 0., 0.], dtype=torch.float64))
    assert not r.bound and r.q == 0 and r.rounding_deficit == 0


def test_active_projection_analytical_cross_row_jacobian():
    z = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    p = torch.tensor([.2, .3, .4], dtype=torch.float64)
    result = solve_write_budget(z, p, .45)
    q = (.9 - .45) / float(p.square().sum())
    torch.testing.assert_close(result.m, 1 - q * p, atol=8e-15, rtol=0)
    jac = torch.autograd.functional.jacobian(lambda x: solve_write_budget(x, p, .45).m, z)
    expected = torch.eye(3, dtype=torch.float64) - p[:, None] * p[None, :] / p.square().sum()
    torch.testing.assert_close(jac, expected, atol=2e-14, rtol=0)
    # Numerical derivatives must freeze the detached min and temperature.
    assert torch.autograd.gradcheck(lambda x: _solve_fixed_temperature(x, p, .45, 1., 0.).m,
                                    (z,), eps=1e-5, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_random_budgets_feasible_and_only_rounding_slack(dtype):
    g = torch.Generator().manual_seed(71)
    for n in (1, 3, 16, 100):
        for _ in range(8):
            z = torch.randn(n, generator=g, dtype=dtype) * 4
            p = torch.rand(n, generator=g, dtype=dtype) * .9 + .1
            B = float(p.double().sum()) * .37
            r = solve_write_budget(z, p, B)
            assert r.weighted_sum <= B and r.native_weighted_sum <= B
            assert torch.all((r.m >= 0) & (r.m <= 1))
            assert 0 <= float(r.rounding_deficit) <= 32 * torch.finfo(dtype).eps * max(1., B)
            shifted = solve_write_budget(z + 13, p, B)
            rounding = float(r.rounding_deficit + shifted.rounding_deficit) / float(p.min())
            torch.testing.assert_close(r.m, shifted.m, atol=rounding + 2e-6, rtol=2e-6)


def test_empty_zero_budget_and_saturated_plateau():
    empty = solve_write_budget(torch.empty(0), torch.empty(0), 0)
    assert empty.degenerate == "empty" and len(empty.m) == 0
    z = torch.tensor([20., 0.], requires_grad=True)
    p = torch.tensor([.5, .5])
    zero = solve_write_budget(z, p, 0)
    assert torch.count_nonzero(zero.m) == 0
    plateau = solve_write_budget(z, p, .5)
    torch.testing.assert_close(plateau.m, torch.tensor([1., 0.]))
    assert plateau.degenerate == "saturated_plateau"
    plateau.m.sum().backward()
    torch.testing.assert_close(z.grad, torch.zeros(2))


def test_large_equal_scores_do_not_overflow_temperature():
    r = solve_write_budget(torch.full((3,), 1e308, dtype=torch.float64),
                           torch.full((3,), .5, dtype=torch.float64), 1.)
    assert r.T == 1 and torch.isfinite(r.m).all() and r.weighted_sum <= 1


@pytest.mark.parametrize("p", [[0.], [-.1], [1.1], [float("nan")]])
def test_bad_frequencies_fail(p):
    with pytest.raises(ValueError):
        solve_write_budget(torch.tensor([0.]), torch.tensor(p))

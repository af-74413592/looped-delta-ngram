"""Qwen3.8 shifted-score budget with a verified active-set warm start.

Only the budget uses z_prime = z - stopgrad(min(z)) + stopgrad(T). Every
nonempty table uses the same clipped mask formula, including q=0 when F<=B.
Binding masks are located without autograd; q is then rebuilt from the
shifted-score active-set formula. All reductions and root search use FP64.
The detached population standard deviation has a fixed lower bound of 1.
The cold solve and conservative rounding preserve the frozen shared rules. A
previous block's q only initializes active-set search; it is never reused
as a fixed multiplier and never carries gradients across blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


SCHEMA = "qwen38_shifted_score_warm_active_set_budget"
TEMPERATURE_FLOOR = 1.
COLD_BISECTION_STEPS = 80
WARM_ACTIVE_SET_STEPS = 8


@dataclass(frozen=True)
class BudgetDiagnostics:
    """Search work only; counts are not timing or performance claims."""

    path: str
    warm_start_provided: bool
    warm_iterations: int
    cold_iterations: int
    fallback_reason: str | None


@dataclass(frozen=True)
class WriteBudgetResult:
    m: Tensor
    q: Tensor
    T: Tensor
    active: Tensor
    upper: Tensor
    weighted_sum: Tensor
    bound: bool
    frequency_sum: Tensor
    rounding_deficit: Tensor
    degenerate: str | None
    precision_corrected: bool
    native_weighted_sum: Tensor
    score_min: Tensor
    shifted_scores: Tensor
    diagnostics: BudgetDiagnostics


def _temperature(scores: Tensor) -> Tensor:
    with torch.no_grad():
        z = scores.double()
        if z.numel() < 2 or bool(torch.all(z == z[0])):
            return z.new_tensor(TEMPERATURE_FLOOR)
        value = z.std(unbiased=False)
        if not bool(torch.isfinite(value)):
            raise FloatingPointError("nonconstant scores have an unrepresentable population std")
        return value.clamp_min(TEMPERATURE_FLOOR)


def _locate(scores: Tensor, p: Tensor, T: Tensor, budget: float):
    """Return a locally valid active set, or an explicit saturated plateau."""
    with torch.no_grad():
        z = scores.detach()
        lower, upper = z.new_zeros(()), (z / p).max()
        if not bool(torch.isfinite(lower) & torch.isfinite(upper)) or not bool(lower < upper):
            raise FloatingPointError("write-budget root cannot be represented in FP64")
        # No per-iteration host synchronization; search only q >= 0.
        for _ in range(COLD_BISECTION_STEPS):
            middle = lower + (upper - lower) * .5
            mass = (p * ((z - middle * p) / T).clamp(0., 1.)).sum()
            too_large = mass > budget
            lower = torch.where(too_large, middle, lower)
            upper = torch.where(too_large, upper, middle)
        q = upper
        for _ in range(8):
            raw = (z - q * p) / T
            active, full = (raw > 0) & (raw < 1), raw >= 1
            if not bool(active.any()):
                mass = p[full].sum()
                tolerance = 32 * torch.finfo(torch.float64).eps * max(1., budget)
                if abs(float(mass) - budget) > tolerance:
                    raise FloatingPointError("empty active set exceeds the budget rounding tolerance")
                if not bool(full.any()) or bool(full.all()):
                    # A one-sided plateau has no finite two-sided midpoint;
                    # keep the q that already certified this classification.
                    return active, full, q, "saturated_plateau"
                low = (z[~full] / p[~full]).max().clamp_min(0.)
                high = ((z[full] - T) / p[full]).min()
                if not bool(low <= high):
                    raise FloatingPointError("invalid saturated root interval")
                return active, full, low + (high - low) * .5, "saturated_plateau"
            denominator = p[active].square().sum()
            if not bool(torch.isfinite(denominator) & (denominator > 0)):
                raise FloatingPointError("active-set denominator cannot be represented")
            next_q = ((p[active] * z[active]).sum() + T * (p[full].sum() - budget)) / denominator
            if not bool(torch.isfinite(next_q)) or bool(next_q < 0):
                raise FloatingPointError("nonnegative write-budget multiplier cannot be represented")
            next_raw = (z - next_q * p) / T
            if torch.equal(active, (next_raw > 0) & (next_raw < 1)) and torch.equal(full, next_raw >= 1):
                return active, full, next_q, None
            q = next_q
        raise FloatingPointError("active-set classification did not stabilize at a numerical boundary")


def _try_warm_start(scores: Tensor, p: Tensor, T: Tensor, budget: float,
                    warm_start_q: float | Tensor):
    """Accept only a root whose freshly classified active/upper sets agree.

    Near a clipping boundary, equal masks do not imply equal q gradients:
    roundoff can select a tiny active row instead of a saturated plateau.
    Boundary candidates and all empty active sets therefore use the cold
    locator's canonical branch. Invalid/stale hints also request cold solve.
    """
    with torch.no_grad():
        z = scores.detach()
        q = (warm_start_q.detach().to(device=z.device, dtype=torch.float64)
             if isinstance(warm_start_q, Tensor) else z.new_tensor(warm_start_q))
        if not bool(torch.isfinite(q)):
            return None, 0, "nonfinite_warm_start"
        if bool(q < 0):
            return None, 0, "negative_warm_start"
        for iteration in range(1, WARM_ACTIVE_SET_STEPS + 1):
            raw = (z - q * p) / T
            active, full = (raw > 0) & (raw < 1), raw >= 1
            if not bool(active.any()):
                # Even an interior plateau hint must defer to cold: its
                # bisection may canonically select an adjacent tiny active
                # row. Replacing that branch changes q and its gradient.
                reason = ("saturated_plateau_requires_cold" if float(p[full].sum()) == budget
                          else "empty_active_set")
                return None, iteration, reason
            denominator = p[active].square().sum()
            if not bool(torch.isfinite(denominator) & (denominator > 0)):
                return None, iteration, "invalid_denominator"
            next_q = ((p[active] * z[active]).sum()
                      + T * (p[full].sum() - budget)) / denominator
            if not bool(torch.isfinite(next_q)):
                return None, iteration, "nonfinite_candidate"
            if bool(next_q < 0):
                return None, iteration, "negative_candidate"
            next_raw = (z - next_q * p) / T
            if (torch.equal(active, (next_raw > 0) & (next_raw < 1))
                    and torch.equal(full, next_raw >= 1)):
                # All operations above are FP64. Include subtraction scale
                # and a conservative row-count allowance for reductions;
                # inspect inactive rows too, since either boundary can
                # change membership after one representable change in q.
                scale = ((z.abs() + (next_q * p).abs()) / T).clamp_min(1.)
                tolerance = 32 * torch.finfo(torch.float64).eps * max(1, z.numel()) * scale
                distance = torch.minimum(next_raw.abs(), (next_raw - 1.).abs())
                if bool((distance <= tolerance).any()):
                    return None, iteration, "near_clipping_boundary"
                return (active, full, next_q, None), iteration, None
            q = next_q
        return None, WARM_ACTIVE_SET_STEPS, "unstable_active_set"


def _locate_with_hint(scores: Tensor, p: Tensor, T: Tensor, budget: float,
                      warm_start_q: float | Tensor | None):
    iterations, fallback_reason = 0, None
    if warm_start_q is not None:
        located, iterations, fallback_reason = _try_warm_start(
            scores, p, T, budget, warm_start_q)
        if located is not None:
            return (*located, BudgetDiagnostics(
                "warm_active_set", True, iterations, 0, None))
    located = _locate(scores, p, T, budget)
    return (*located, BudgetDiagnostics(
        "cold_bisection", warm_start_q is not None, iterations,
        COLD_BISECTION_STEPS, fallback_reason))


def _conservative_round(ideal: Tensor, p: Tensor, original_p: Tensor, dtype, budget: float,
                        active: Tensor, *, target_mass: float | None = None):
    """Round only downward; preserve the smooth projection derivative elsewhere.

For FP32, a cast that rounded upward is moved one representable value toward
zero. A final scalar correction handles reduction error and checks both the
FP64 reference sum and the native input-dtype reduction. The amount removed
is returned explicitly, never silently counted as an exactly filled budget.
"""
    with torch.no_grad():
        value = ideal.detach().to(dtype)
        zero = torch.zeros_like(value)
        upward = value.double() > ideal.detach()
        value = torch.where(upward, torch.nextafter(value, zero), value)
        corrected = bool(upward.any())
        tolerance = 32 * torch.finfo(dtype).eps * max(1., abs(budget))
        for _ in range(8):
            reference_sum = (p * value.double()).sum()
            native_sum = (original_p * value).sum()
            excess = max(float(reference_sum) - budget, float(native_sum) - budget, 0.)
            if excess <= 0:
                break
            if excess > tolerance:
                raise FloatingPointError("write-budget residual exceeds the declared rounding tolerance")
            eligible = active & (value > 0)
            if not bool(eligible.any()):
                # An exactly saturated equality may have only upper rows.
                eligible = value > 0
            if not bool(eligible.any()):
                raise FloatingPointError("cannot repair a positive budget residual")
            index = torch.argmax(torch.where(eligible, p, torch.zeros_like(p)))
            margin = 8 * torch.finfo(native_sum.dtype).eps * max(1., abs(budget))
            target = (value[index].double() - (excess + margin) / p[index]).clamp_min(0.)
            value[index] = torch.nextafter(target.to(dtype), zero[index])
            corrected = True
        reference_sum = (p * value.double()).sum()
        native_sum = (original_p * value).sum()
        if bool(reference_sum > budget) or bool(native_sum > budget):
            raise FloatingPointError("conservative rounding failed to enforce the budget")
        deficit = ideal.new_tensor(budget if target_mass is None else target_mass) - reference_sum
        if float(deficit) > tolerance:
            raise FloatingPointError("write-budget rounding deficit exceeds the declared tolerance")
    # Numerical directed rounding has the cast's identity derivative. This
    # does not detach q or replace its cross-row projection derivative.
    rounded = ideal.to(dtype)
    m = rounded + (value - rounded).detach()
    return m, corrected


def _solve_fixed_temperature(scores: Tensor, frequencies: Tensor, budget: float, T: Tensor,
                             score_min: Tensor | None = None, *,
                             warm_start_q: float | Tensor | None = None) -> WriteBudgetResult:
    """Fixed detached T/min form for the prescribed local derivative checks.

Finite differences must hold both observed T and min fixed. Recomputing min
tests the forward shift invariance, not the specified stop-gradient path.
"""
    raw, p = scores.double(), frequencies.detach().double()
    T = T.detach().to(device=scores.device, dtype=torch.float64)
    if score_min is None:
        score_min = raw.detach().min() if raw.numel() else raw.new_zeros(())
    else:
        score_min = score_min.detach().to(device=scores.device, dtype=torch.float64)
    z = raw - score_min + T
    if not bool(torch.isfinite(z).all()):
        raise FloatingPointError("shifted write-budget scores cannot be represented in FP64")
    total = p.sum()
    zero_graph = (raw * 0.).sum()
    empty_mask = torch.zeros_like(scores, dtype=torch.bool)
    diagnostics = BudgetDiagnostics("direct", warm_start_q is not None, 0, 0, None)
    if not raw.numel():
        return WriteBudgetResult(scores * 0., zero_graph, T, empty_mask, empty_mask, total,
            False, total, total, "empty", False, (frequencies * scores).sum(), score_min, z, diagnostics)
    bound = bool(total > budget)
    if not bound:
        q, active, upper, degenerate = zero_graph, empty_mask, ~empty_mask, "unbound"
    elif budget == 0:
        q = (z.detach() / p).max().clamp_min(0.) + zero_graph
        active, upper, degenerate = empty_mask, empty_mask, "zero_budget"
    else:
        active, upper, q_value, degenerate, diagnostics = _locate_with_hint(
            z, p, T, budget, warm_start_q)
        if degenerate is not None:
            # Use the certified plateau q (midpoint for a finite two-sided
            # interval) with the existing zero subgradient convention.
            q = q_value + zero_graph
        else:
            # Algebraically sum_A(p*z_prime/T)+sum_U(p)-B divided by
            # sum_A(p^2/T). q remains differentiable through raw scores.
            q = ((p[active] * z[active]).sum() + T * (p[upper].sum() - budget)) / p[active].square().sum()
    if not bool(torch.isfinite(q.detach())) or bool(q.detach() < 0):
        raise FloatingPointError("nonnegative write-budget multiplier cannot be represented")
    # One forward formula, also for the nonbinding q=0 solution. In that case
    # the ordinary clamp boundary derivative is retained: there is no m=ones
    # shortcut. For binding saturated rows retain the active-set convention.
    ideal = ((z - q * p) / T).clamp(0., 1.)
    if bound:
        ideal = torch.where(active, ideal, ideal.detach() + zero_graph)
    target_mass = budget if bound else float(total)
    m, corrected = _conservative_round(ideal, p, frequencies, scores.dtype, budget, active,
                                       target_mass=target_mass)
    mass = (p * m.double()).sum()
    return WriteBudgetResult(m, q, T, active, upper, mass, bound, total,
        mass.new_tensor(target_mass) - mass, degenerate, corrected,
        (frequencies * m).sum(), score_min, z, diagnostics)


def solve_budget(scores: Tensor, frequencies: Tensor, *, budget: float,
                 warm_start_q: float | Tensor | None = None) -> WriteBudgetResult:
    """Solve the protocol's full-table mask, preserving score gradients.

    Inputs are one-dimensional finite FP32/FP64 tensors on one device. The
    frequency estimates are fixed data in (0, 1]. Budget is finite and >= 0.
    ``weighted_sum`` is the authoritative FP64 sum over the returned masks.
    ``bound`` means F>B. Nonbinding tables use q=0 in the same shifted-score
    clamp formula; its boundary derivative is not replaced by zero. min(z)
    and the population std are detached, while z and binding q retain their
    gradients. T=max(population_std(scores),1), including T=1 for equal,
    singleton and empty scores. Empty tables return empty masks
    and use zero as an inert score_min convention.

    Returned FP32 masks are conservatively rounded; the
    disclosed deficit is at most 32*eps(dtype)*max(1,B). A nonrepresentable
    root or an excessive residual raises rather than returning a bad budget.
    This is rounding loss from min(F,B), not unused budget when F<B. The
    ideal multiplier/masks satisfy q>=0, S<=B and q*(S-B)=0; directed rounding
    may leave the explicitly reported tiny slack on a binding solve.

    The reported active/upper masks are the active set used for the q
    derivative, before the disclosed numerical rounding correction. Exact
    saturation plateaus and B=0 use a zero score subgradient. Binding
    saturated rows retain the prior zero boundary-subgradient convention.

    Training and inference use this same function. The budget must be
    supplied explicitly; this primitive makes no policy choice about the
    3.8 total budget or its allocation across banks. ``warm_start_q`` may be
    a Python scalar or scalar tensor, including a previous differentiable
    result.q: it is detached before use. It initializes at most eight
    active-set iterations. Only a verified stable root is accepted;
    otherwise the frozen cold bisection runs. Negative/nonfinite numeric
    hints also fall back; malformed hint types or shapes are rejected.
    Candidates near a clipping boundary and empty active sets use the
    cold branch to preserve its multiplier and score-gradient convention.
    No temperature, minimum, frequency, or active set is cached across
    calls. ``diagnostics`` reports the actual path and fallback reason.
    """
    if not isinstance(scores, Tensor) or not isinstance(frequencies, Tensor):
        raise TypeError("scores and frequencies must be tensors")
    if scores.ndim != 1 or frequencies.shape != scores.shape or frequencies.device != scores.device:
        raise ValueError("scores and frequencies must have the same one-dimensional shape and device")
    if scores.dtype not in (torch.float32, torch.float64) or frequencies.dtype not in (torch.float32, torch.float64):
        raise TypeError("write-budget inputs must be FP32 or FP64")
    if frequencies.requires_grad:
        raise ValueError("frequencies are fixed data and must not require gradients")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget < 0:
        raise ValueError("budget must be a finite nonnegative scalar")
    if not bool(torch.isfinite(scores).all()) or not bool(torch.isfinite(frequencies).all()):
        raise ValueError("write-budget inputs must be finite")
    if not bool(((frequencies > 0) & (frequencies <= 1)).all()):
        raise ValueError("frequencies must lie in (0, 1]")
    if isinstance(warm_start_q, Tensor):
        if warm_start_q.ndim != 0 or warm_start_q.dtype not in (torch.float32, torch.float64):
            raise ValueError("warm_start_q must be a scalar FP32 or FP64 tensor")
    elif (warm_start_q is not None and
          (isinstance(warm_start_q, bool) or not isinstance(warm_start_q, (int, float)))):
        raise TypeError("warm_start_q must be a scalar number or tensor")
    return _solve_fixed_temperature(scores, frequencies, float(budget), _temperature(scores),
                                    warm_start_q=warm_start_q)

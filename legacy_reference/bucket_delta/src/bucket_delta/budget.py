"""Differentiable frequency budget with detached score centering and scale.

The projection is m=clip((z-min(z).detach()+T-q*p)/T,0,1), T=max(std(z),1)
detached, and q>=0 chosen to satisfy sum(p*m)<=B. A detached FP64 root search
locates the piecewise-linear region; q is reconstructed from its active-set
formula inside autograd. Returned masks round inward, retaining the ideal
projection derivative and reporting the resulting small budget deficit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class BudgetResult:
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


def _region(z: Tensor, p: Tensor, T: Tensor, budget: float):
    """Find an active region without differentiating discrete classifications."""
    with torch.no_grad():
        z = z.detach()
        lo = z.new_zeros(())
        hi = (z / p).max()
        if not bool(torch.isfinite(hi)) or not bool(hi > lo):
            raise FloatingPointError("budget multiplier is not representable")
        for _ in range(96):
            midpoint = lo + .5 * (hi - lo)
            mass = (p * ((z - midpoint * p) / T).clamp(0, 1)).sum()
            above = mass > budget
            lo, hi = torch.where(above, midpoint, lo), torch.where(above, hi, midpoint)
        q = hi
        for _ in range(12):
            scaled = (z - q * p) / T
            active = (scaled > 0) & (scaled < 1)
            upper = scaled >= 1
            if not bool(active.any()):
                if float(p[upper].sum()) != budget:
                    raise FloatingPointError("saturated budget region has incorrect mass")
                low_edge = (z[~upper] / p[~upper]).max().clamp_min(0)
                high_edge = ((z[upper] - T) / p[upper]).min()
                if not bool(low_edge <= high_edge):
                    raise FloatingPointError("invalid saturated budget interval")
                return active, upper, low_edge + .5 * (high_edge - low_edge), True
            denominator = p[active].square().sum()
            if not bool(torch.isfinite(denominator) & (denominator > 0)):
                raise FloatingPointError("active budget denominator is not representable")
            candidate = ((p[active] * z[active]).sum()
                         + T * (p[upper].sum() - budget)) / denominator
            if not bool(torch.isfinite(candidate) & (candidate >= 0)):
                raise FloatingPointError("invalid active budget multiplier")
            next_scaled = (z - candidate * p) / T
            if (torch.equal(active, (next_scaled > 0) & (next_scaled < 1))
                    and torch.equal(upper, next_scaled >= 1)):
                return active, upper, candidate, False
            q = candidate
    raise FloatingPointError("budget active region failed to stabilize")


def _inward_masks(ideal, frequencies, budget, target_mass, active, dtype):
    with torch.no_grad():
        p = frequencies.double()
        value = ideal.detach().to(dtype)
        zero = torch.zeros_like(value)
        overshoot = value.double() > ideal.detach()
        value = torch.where(overshoot, torch.nextafter(value, zero), value)
        corrected = bool(overshoot.any())
        tolerance = 32 * torch.finfo(dtype).eps * max(1., abs(budget))
        for _ in range(12):
            precise_mass = (p * value.double()).sum()
            native_mass = (frequencies * value).sum()
            excess = max(float(precise_mass) - budget, float(native_mass) - budget, 0.)
            if excess == 0:
                break
            if excess > tolerance:
                raise FloatingPointError("budget residual exceeds rounding allowance")
            candidates = active & (value > 0)
            if not bool(candidates.any()):
                candidates = value > 0
            if not bool(candidates.any()):
                raise FloatingPointError("positive budget residual has no positive mask")
            index = torch.where(candidates, p, torch.zeros_like(p)).argmax()
            margin = 8 * torch.finfo(native_mass.dtype).eps * max(1., abs(budget))
            lower = (value[index].double() - (excess + margin) / p[index]).clamp_min(0)
            value[index] = torch.nextafter(lower.to(dtype), zero[index])
            corrected = True
        precise_mass = (p * value.double()).sum()
        native_mass = (frequencies * value).sum()
        if bool(precise_mass > budget) or bool(native_mass > budget):
            raise FloatingPointError("failed to round budget masks inward")
        if target_mass - float(precise_mass) > tolerance:
            raise FloatingPointError("budget rounding deficit exceeds allowance")
    cast = ideal.to(dtype)
    return cast + (value - cast).detach(), corrected


def _solve_fixed_temperature(scores, frequencies, budget, T, score_min=None):
    """Internal local derivative reference: hold both T and min observation fixed."""
    raw = scores.double()
    p = frequencies.detach().double()
    T = torch.as_tensor(T, device=scores.device, dtype=torch.float64).detach()
    minimum = (raw.detach().min() if raw.numel() else raw.new_zeros(()))
    if score_min is not None:
        minimum = torch.as_tensor(score_min, device=scores.device, dtype=torch.float64).detach()
    shifted = raw - minimum + T
    if not bool(torch.isfinite(shifted).all()):
        raise FloatingPointError("shifted scores are not representable")
    total = p.sum()
    zero = (raw * 0).sum()
    active = torch.zeros_like(scores, dtype=torch.bool)
    upper = torch.zeros_like(active)
    bound = bool(total > budget)
    if not raw.numel():
        return BudgetResult(scores * 0, zero, T, active, upper, total, False,
                            total, total, "empty", False, (frequencies * scores).sum(), minimum, shifted)
    if not bound:
        q, upper, kind = zero, ~active, "unbound"
    elif budget == 0:
        q = (shifted.detach() / p).max() + zero
        kind = "zero_budget"
    else:
        active, upper, located, plateau = _region(shifted, p, T, budget)
        kind = "saturated_plateau" if plateau else None
        q = (located + zero if plateau else
             ((p[active] * shifted[active]).sum() + T * (p[upper].sum() - budget))
             / p[active].square().sum())
    if not bool(torch.isfinite(q.detach()) & (q.detach() >= 0)):
        raise FloatingPointError("budget multiplier must be finite and nonnegative")
    ideal = ((shifted - q * p) / T).clamp(0, 1)
    if bound:
        ideal = torch.where(active, ideal, ideal.detach() + zero)
    target_mass = budget if bound else float(total)
    masks, corrected = _inward_masks(ideal, frequencies, budget, target_mass, active, scores.dtype)
    mass = (p * masks.double()).sum()
    return BudgetResult(masks, q, T, active, upper, mass, bound, total,
                        mass.new_tensor(target_mass) - mass, kind, corrected,
                        (frequencies * masks).sum(), minimum, shifted)


def solve_write_budget(scores: Tensor, frequencies: Tensor, budget: float = 10.) -> BudgetResult:
    """Project fixed positive frequencies and finite FP32/FP64 raw row scores.

    Saturated binding rows have zero subgradients. An unbound projection uses
    the same clamp formula at q=0, including its boundary derivative; it does
    not substitute a constant all-ones mask. Frequencies never carry gradients.
    ``weighted_sum`` is authoritative FP64 mass of the returned masks.
    """
    if not isinstance(scores, Tensor) or not isinstance(frequencies, Tensor):
        raise TypeError("scores and frequencies must be tensors")
    if (scores.ndim != 1 or frequencies.shape != scores.shape
            or scores.device != frequencies.device):
        raise ValueError("budget tensors must share one-dimensional shape and device")
    if scores.dtype not in (torch.float32, torch.float64) or frequencies.dtype not in (torch.float32, torch.float64):
        raise TypeError("budget tensors must be FP32 or FP64")
    if frequencies.requires_grad:
        raise ValueError("frequencies must be fixed data")
    if (isinstance(budget, bool) or not isinstance(budget, (float, int))
            or not math.isfinite(budget) or budget < 0):
        raise ValueError("budget must be finite and nonnegative")
    if not bool(torch.isfinite(scores).all() & torch.isfinite(frequencies).all()):
        raise ValueError("budget tensors must be finite")
    if not bool(((frequencies > 0) & (frequencies <= 1)).all()):
        raise ValueError("frequencies must be in (0, 1]")
    observed = scores.detach().double()
    constant = len(observed) < 2 or bool(torch.all(observed == observed[0]))
    T = observed.new_tensor(1.) if constant else observed.std(unbiased=False).clamp_min(1.)
    if not bool(torch.isfinite(T)):
        raise FloatingPointError("score temperature is not representable")
    return _solve_fixed_temperature(scores, frequencies, float(budget), T)

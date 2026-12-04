"""Radial maps with their continuous limits, including at the origin.

Adding epsilon to the denominator of ``tanh(norm) / norm`` changes its
Jacobian at zero. The series here preserves the identity Jacobian needed by
the zero-initialized value head. Float32 saturation still has finite precision;
positive real-arithmetic derivatives are not a promise of nonzero gradients.
"""
from __future__ import annotations

import torch
from torch import Tensor


def unit_normalize(x: Tensor, epsilon: float = 1e-8, dim: int = -1) -> Tensor:
    """Normalize nonzero vectors; return zero for zero vectors, without NaNs."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min(epsilon)


def _tanhc_squared(radius_squared: Tensor) -> Tensor:
    """Evaluate tanh(sqrt(s))/sqrt(s), with a differentiable limit at s=0."""
    threshold = 1e-4
    # Clamp the inactive branch too: sqrt(0)'s infinite derivative can otherwise
    # contaminate backward through torch.where even when that branch is unused.
    radius = radius_squared.clamp_min(threshold).sqrt()
    regular = radius.tanh() / radius
    small = radius_squared.clamp_max(threshold)
    series = 1 + small * (-1 / 3 + small * (2 / 15 - small * 17 / 315))
    return torch.where(radius_squared < threshold, series, regular)


def smooth_ball(x: Tensor, dim: int = -1) -> Tensor:
    """Map vectors smoothly to the unit ball, with Jacobian I at zero."""
    return x * _tanhc_squared(x.square().sum(dim=dim, keepdim=True))


def smooth_cap(x: Tensor, cap: Tensor | float, dim: int = -1) -> Tensor:
    """Apply C*tanh(||x||/C) radially; C=0 explicitly gives the zero map.

    ``cap`` is scalar or has the shape of ``x`` with its vector axis removed
    (a singleton vector axis is also accepted). Positive caps have Jacobian I
    at x=0, independent of cap size.
    """
    cap_tensor = torch.as_tensor(cap, dtype=x.dtype, device=x.device)
    if torch.any(~torch.isfinite(cap_tensor)) or torch.any(cap_tensor < 0):
        raise ValueError("cap must be finite and nonnegative")
    if cap_tensor.ndim == x.ndim - 1:
        cap_tensor = cap_tensor.unsqueeze(dim)
    norm_shape = x.sum(dim=dim, keepdim=True).shape
    try:
        broadcast_shape = torch.broadcast_shapes(cap_tensor.shape, norm_shape)
    except RuntimeError as error:
        raise ValueError("cap must broadcast over vectors, not their coordinates") from error
    if broadcast_shape != norm_shape:
        raise ValueError("cap must broadcast over vectors, not their coordinates")
    positive = cap_tensor > 0
    safe_cap = torch.where(positive, cap_tensor, torch.ones_like(cap_tensor))
    scaled_square = (x / safe_cap).square().sum(dim=dim, keepdim=True)
    result = x * _tanhc_squared(scaled_square)
    return torch.where(positive, result, torch.zeros_like(result))

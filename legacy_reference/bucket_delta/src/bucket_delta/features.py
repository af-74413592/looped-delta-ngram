"""Detached source observations with trainable bidirectional excess pooling.

``SourceFeatures(B, kappa_forward, kappa_backward)(H, A, prefix_length=p)``
returns [H, right-window mean, excess-future pool, excess-past pool]. H covers
only the source body; A and calibration B include the fixed source prefix.
No gradients reach H, A or B. The two positive shrinkage parameters train.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def successor_embeddings(embeddings: Tensor) -> Tensor:
    """Return detached E[t+1] and a zero final row; never crosses a block."""
    if embeddings.ndim != 2 or not embeddings.is_floating_point():
        raise ValueError("embeddings must be a floating [tokens, hidden] tensor")
    body = embeddings.detach()
    return torch.cat((body[1:], torch.zeros_like(body[:1])), dim=0)


class SourceFeatures(nn.Module):
    def __init__(self, baseline: Tensor, kappa_forward: float,
                 kappa_backward: float | None = None, right_window: int = 4):
        super().__init__()
        if (baseline.ndim != 2 or baseline.shape[0] != baseline.shape[1]
                or not baseline.shape[0] or not torch.isfinite(baseline).all()
                or bool((baseline < 0).any())):
            raise ValueError("baseline must be a finite nonnegative nonempty square matrix")
        if type(right_window) is not int or right_window < 0:
            raise ValueError("right_window must be a nonnegative integer")
        self.right_window = right_window
        self.register_buffer("baseline", baseline.detach().float().clone())
        if kappa_backward is None:
            kappa_backward = kappa_forward
        for direction, value in (("forward", kappa_forward), ("backward", kappa_backward)):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError("pool shrinkage must be finite and strictly positive")
            inverse = value + math.log(-math.expm1(-value))
            self.register_parameter("rho_" + direction, nn.Parameter(
                torch.tensor(inverse, dtype=torch.float32, device=baseline.device)))

    @property
    def kappa_forward(self):
        return F.softplus(self.rho_forward)

    @property
    def kappa_backward(self):
        return F.softplus(self.rho_backward)

    def pools(self, hidden: Tensor, attention: Tensor, *, prefix_length: int = 0):
        """Return future/past pools [body_length, hidden], excluding self/prefix."""
        if (hidden.ndim != 2 or not hidden.is_floating_point()
                or type(prefix_length) is not int or prefix_length < 0):
            raise ValueError("hidden must be [body, width] and prefix_length nonnegative")
        if attention.ndim == 3 and attention.shape[0] == 1:
            attention = attention[0]
        length = len(hidden)
        total = prefix_length + length
        if attention.shape != (total, total) or total > len(self.baseline):
            raise ValueError("attention must cover prefix plus body within calibration positions")
        if hidden.device != attention.device or hidden.device != self.baseline.device:
            raise ValueError("source observations and baseline must share a device")
        if not torch.isfinite(hidden).all() or not torch.isfinite(attention).all():
            raise ValueError("source observations must be finite")
        if bool((attention < 0).any()):
            raise ValueError("attention sums must be nonnegative")
        kf, kb = self.kappa_forward, self.kappa_backward
        if not bool(torch.isfinite(kf) & torch.isfinite(kb) & (kf > 0) & (kb > 0)):
            raise FloatingPointError("pool shrinkage underflowed or became nonfinite")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            body = hidden.detach().float()
            observed = attention.detach().float()[prefix_length:, prefix_length:]
            baseline = self.baseline[prefix_length:total, prefix_length:total]
            weights = (observed - baseline).relu().tril(-1)
            past_count = torch.arange(length, dtype=torch.float32, device=hidden.device)
            future_count = (length - 1) - past_count
            df = weights.sum(0) + kf * future_count
            db = weights.sum(1) + kb * past_count
            df = torch.where(future_count > 0, df, torch.ones_like(df))
            db = torch.where(past_count > 0, db, torch.ones_like(db))
            return (weights.T @ body) / df[:, None], (weights @ body) / db[:, None]

    def forward(self, hidden: Tensor, attention: Tensor, *, prefix_length: int = 0) -> Tensor:
        future, past = self.pools(hidden, attention, prefix_length=prefix_length)
        body = hidden.detach().float()
        right = torch.zeros_like(body)
        count = body.new_zeros(len(body))
        for offset in range(1, min(self.right_window, len(body) - 1) + 1):
            right[:-offset] += body[offset:]
            count[:-offset] += 1
        right = right / count.clamp_min(1)[:, None]
        return torch.cat((body, right, future, past), dim=-1)

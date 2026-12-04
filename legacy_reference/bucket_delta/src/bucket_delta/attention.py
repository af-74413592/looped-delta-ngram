"""Strictly left-shifted, channel-wise six-tap convolution."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ShortConvState:
    """Most recent projected inputs in chronological order, local to one sequence."""

    history: Tensor

    def detach(self) -> "ShortConvState":
        return ShortConvState(self.history.detach())


class ShortConv(nn.Module):
    kernel_size = 6

    def __init__(self, width: int):
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.weight = nn.Parameter(torch.full((width, self.kernel_size), 1 / self.kernel_size,
                                              dtype=torch.float32))

    def forward(self, u: Tensor, state: ShortConvState | None = None):
        if u.ndim != 2 or u.shape[1] != self.weight.shape[0]:
            raise ValueError("projected inputs must have shape [T,width]")
        if state is None:
            state = ShortConvState(u.new_empty((0, u.shape[1])))
        if not isinstance(state, ShortConvState):
            raise ValueError("expected ShortConvState")
        history = state.history
        if (history.ndim != 2 or history.shape[1] != u.shape[1] or len(history) > self.kernel_size
                or history.dtype != u.dtype or history.device != u.device):
            raise ValueError("incompatible short convolution history")
        if not len(u):
            return u, state

        prior = len(history)
        samples = torch.cat((history, u))
        padded = torch.nn.functional.pad(samples, (0, 0, self.kernel_size - prior, 0))
        # Fixed addition order across kernels and sequence partitions. Column
        # zero is the most recent lag, independent of cache/prefill geometry.
        result = padded[5:5 + len(u)] * self.weight[:, 0]
        for lag in range(2, self.kernel_size + 1):
            start = self.kernel_size - lag
            result = result + padded[start:start + len(u)] * self.weight[:, lag - 1]
        if prior == 0:
            first = u[:1] * self.weight.sum(-1)
            result = torch.cat((first, result[1:]))
        # Clone to avoid a view pinning an arbitrarily long prefill allocation.
        return result, ShortConvState(samples[-self.kernel_size:].clone())

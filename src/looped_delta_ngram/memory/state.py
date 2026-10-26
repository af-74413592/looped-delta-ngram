"""Owner-local sparse memory state and unchanged numerical configuration."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


Row = tuple[int, int]
STAGES = ("D1", "D2", "D3")


@dataclass(frozen=True)
class MemoryConfig:
    hidden_size: int = 1024
    num_heads: int = 2
    row_dim: int = 1024
    buckets: int = 16384
    writer_width: int = 128
    key_dim: int = 64
    head_dim: int = 32
    right_window: int = 4
    delta_cap: float | None = None
    update_mode: str = "legacy_mean"
    score_mode: str = "scaled_dot"
    seed: int = 17
    retrieval_space: str = "full_table"

    def __post_init__(self) -> None:
        for name in ("hidden_size", "num_heads", "row_dim", "buckets",
                     "writer_width", "key_dim", "head_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.num_heads < 2 or self.num_heads % 2:
            raise ValueError("num_heads must be positive and even")
        if self.delta_cap is not None and self.delta_cap <= 0:
            raise ValueError("delta_cap must be positive")
        if self.right_window < 0:
            raise ValueError("right_window cannot be negative")
        if self.update_mode not in {"legacy_mean", "sequential"}:
            raise ValueError("update_mode must be legacy_mean or sequential")
        if self.score_mode not in {"scaled_dot", "cosine"}:
            raise ValueError("score_mode must be scaled_dot or cosine")
        if self.retrieval_space not in {"full_table", "registered"}:
            raise ValueError("retrieval_space must be full_table or registered")


def _stage_counts() -> dict[str, int]:
    return {stage: 0 for stage in STAGES}


def _stage_betas() -> dict[str, list[Tensor]]:
    return {stage: [] for stage in STAGES}


@dataclass
class MemoryState:
    """Owner-local sparse values and graphs, independent of the full candidate domain.

    A stored zero can retain a straight-through write graph. Full-table reads
    treat it numerically like an unstored zero, without using occupancy as a mask.
    Never share one state across different owners.
    """

    owner: str
    delta: dict[Row, Tensor] = field(default_factory=dict)
    counts: dict[Row, int] = field(default_factory=dict)
    commits: dict[str, int] = field(default_factory=_stage_counts)
    events: dict[str, int] = field(default_factory=_stage_counts)
    beta_values: dict[str, list[Tensor]] = field(default_factory=_stage_betas)

    def fork(self) -> MemoryState:
        """Copy containers, preserving the differentiable row tensors."""
        return MemoryState(
            owner=self.owner,
            delta=dict(self.delta),
            counts=dict(self.counts),
            commits=dict(self.commits),
            events=dict(self.events),
            beta_values={stage: list(values) for stage, values in self.beta_values.items()},
        )

    def detach(self) -> MemoryState:
        """Truncate only at an explicit episode/BPTT-window boundary."""
        result = self.fork()
        result.delta = {row: value.detach() for row, value in self.delta.items()}
        return result

    def metadata(self) -> dict:
        """Synchronize optional diagnostics only when the caller requests them."""
        beta_stats = {}
        for stage, tensors in self.beta_values.items():
            if tensors:
                values = torch.cat([value.reshape(-1) for value in tensors]).float().cpu()
                beta_stats[stage] = {
                    "count": values.numel(), "mean": values.mean().item(),
                    "min": values.min().item(), "max": values.max().item(),
                }
            else:
                beta_stats[stage] = {"count": 0, "mean": None, "min": None, "max": None}
        if self.delta:
            norms = torch.stack([value.detach().float().norm() for value in self.delta.values()])
            mean, p95, maximum = torch.stack((norms.mean(), norms.quantile(0.95), norms.max())).cpu().tolist()
            delta_norm = {"count": len(self.delta), "mean": mean, "p95": p95, "max": maximum}
        else:
            delta_norm = {"count": 0, "mean": None, "p95": None, "max": None}
        return {
            "owner": self.owner, "registered_rows": len(self.delta),
            "commits": dict(self.commits), "events": dict(self.events),
            "beta": beta_stats,
            "delta_norm": delta_norm,
        }

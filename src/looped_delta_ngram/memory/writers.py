"""Released M1 writer architecture and its unchanged feature computation."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .state import MemoryConfig


class RowWriter(nn.Module):
    """Released M1 feature/parameter architecture, with functional row updates.

    For the real configuration row_dim == hidden_size == 1024. Smaller unequal
    dimensions remain supported only for unit tests. M1's zero base makes its
    old residual target identical to a complete-row target.
    """

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__()
        self.config = config
        self.pool_score = nn.Linear(config.hidden_size, 1, bias=False)
        self.head_embedding = nn.Embedding(config.num_heads, config.head_dim)
        feature_size = 3 * config.hidden_size + config.head_dim
        self.target_head = nn.Sequential(
            nn.Linear(feature_size, config.writer_width), nn.SiLU(),
            nn.Linear(config.writer_width, config.row_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(feature_size + 2 * config.row_dim + 1, config.writer_width),
            nn.SiLU(), nn.Linear(config.writer_width, 1),
        )
        # Match historical initialization for tiny tests / pre-load construction.
        nn.init.zeros_(self.pool_score.weight)
        nn.init.normal_(self.head_embedding.weight, std=0.02)
        nn.init.normal_(self.target_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.target_head[-1].bias)
        nn.init.normal_(self.gate_head[-1].weight, std=1e-3)
        nn.init.constant_(self.gate_head[-1].bias, math.log(0.05 / 0.95))

    @property
    def target_net(self):
        return self.target_head

    @property
    def gate_net(self):
        return self.gate_head

    def block_features(self, hidden: Tensor) -> Tensor:
        """[H_t, rightmean_t, learned whole-arrived-block pool], exactly M1.

        Hidden is already body-only and all its positions are valid. Backbone
        features are detached, but pool_score remains trainable.
        """
        hidden = hidden.detach().to(dtype=self.pool_score.weight.dtype)
        if hidden.ndim != 2 or hidden.shape[-1] != self.config.hidden_size:
            raise ValueError("block hidden must have shape [L, hidden_size]")
        if not len(hidden):
            return hidden.new_empty((0, 3 * self.config.hidden_size))
        weights = self.pool_score(hidden).squeeze(-1).softmax(dim=0)
        # Historical code explicitly renormalizes after the validity mask.
        weights = weights / weights.sum().clamp_min(1e-12)
        pooled = (weights[:, None] * hidden).sum(dim=0)
        right_sum = torch.zeros_like(hidden)
        right_count = hidden.new_zeros(hidden.shape[0])
        for offset in range(1, min(self.config.right_window, len(hidden) - 1) + 1):
            right_sum[:-offset] = right_sum[:-offset] + hidden[offset:]
            right_count[:-offset] = right_count[:-offset] + 1
        right = right_sum / right_count.clamp_min(1.0)[:, None]
        return torch.cat((hidden, right, pooled.expand(len(hidden), -1)), dim=-1)

    def event_outputs(
        self, hidden: Tensor, observed: Tensor, heads: Tensor,
        base: Tensor, old_delta: Tensor, counts: Tensor,
        feature_triples: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # Backbone features stop here; old state and writer parameters do not.
        dtype = self.head_embedding.weight.dtype
        if feature_triples is None:
            # W2's new single-row event has no arrived text block: use H2,
            # detached projected recall, H2 in M1's three feature slots.
            # This reuses weights/shapes, not the old textual feature semantics.
            feature_triples = torch.cat((hidden.detach().to(dtype),
                                         observed.detach().to(dtype),
                                         hidden.detach().to(dtype)), dim=-1)
        features = torch.cat((feature_triples, self.head_embedding(heads)), dim=-1)
        total = base + old_delta
        target = self.target_head(features).float()
        beta = self.gate_head(torch.cat([
            features, total, target - total, counts.to(dtype).log1p().unsqueeze(-1),
        ], dim=-1)).sigmoid().float()
        return target, beta.squeeze(-1)

    def forward(
        self, hidden: Tensor, observed: Tensor, heads: Tensor,
        base: Tensor, old_delta: Tensor, counts: Tensor,
        feature_triples: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        target, beta = self.event_outputs(hidden, observed, heads, base, old_delta,
                                          counts, feature_triples)
        total = base + old_delta
        proposal = old_delta + beta[:, None] * (target - total)
        # The cap constrains Delta, not the complete T0 + Delta row.
        if self.config.delta_cap is not None:
            scale = (self.config.delta_cap / proposal.norm(dim=-1, keepdim=True)
                     .clamp_min(1e-12)).clamp(max=1.0)
            proposal = proposal * scale
        return proposal, beta

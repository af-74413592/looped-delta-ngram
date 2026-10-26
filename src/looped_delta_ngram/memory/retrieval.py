"""Retrieval result diagnostics and unchanged candidate/read operations."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .state import MemoryState, Row


@dataclass
class ReadResult:
    value: Tensor
    rows: list[Row]
    weights: Tensor
    scores: Tensor
    all_weights: Tensor
    candidates: list[Row]
    indices: Tensor
    null_weight: Tensor
    temperature: float = 1.0
    score_mode: str = "scaled_dot"
    retrieval_space: str = "registered"
    physical_slot_count: int | None = None
    stored_row_count: int | None = None

    def summary(self) -> dict:
        """Explicit, JSON-safe diagnostic synchronization; never called by read.

        Score statistics describe raw scores BEFORE temperature division.
        Entropy covers the actual read distribution across all real candidates,
        plus the optional null key. max_weight refers to a real candidate.
        """
        result = {"candidate_count": len(self.candidates), "selected_count": len(self.rows),
                  "temperature": float(self.temperature), "score_mode": self.score_mode}
        if self.retrieval_space == "full_table":
            result.update(retrieval_space=self.retrieval_space,
                          physical_slot_count=self.physical_slot_count,
                          stored_row_count=self.stored_row_count)
        if not self.scores.numel():
            return {**result, "max_weight": 0.0, "entropy_nats": 0.0,
                    "effective_rows": 0.0, "null_weight": 0.0,
                    "score_min": None, "score_max": None, "score_std": None,
                    "top1_top2_gap": None}
        scores = self.scores.detach().float()
        weights = self.all_weights.detach().float()
        null = self.null_weight.detach().float().reshape(())
        probabilities = torch.cat((weights, null.reshape(1)))
        entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum()
        top = scores.topk(min(2, len(scores))).values
        gap = top[0] - top[1] if len(top) > 1 else scores.new_zeros(())
        maximum_weight, entropy_value, null_value, low, high, std, gap_value = torch.stack((
            weights.max(), entropy, null, scores.min(), scores.max(),
            scores.std(unbiased=False), gap,
        )).cpu().tolist()
        return {**result, "max_weight": maximum_weight, "entropy_nats": entropy_value,
                "effective_rows": math.exp(entropy_value), "null_weight": null_value,
                "score_min": low, "score_max": high, "score_std": std,
                "top1_top2_gap": gap_value if len(scores) > 1 else None}


class RetrievalMixin:
    def total_rows(self, state: MemoryState) -> tuple[list[Row], Tensor]:
        if self.config.retrieval_space == "full_table":
            # The candidate domain depends only on the physical table shape.
            # Sparse storage is expanded numerically; it never masks candidates.
            candidates = [(head, row) for head in range(self.config.num_heads)
                          for row in range(self.config.buckets)]
            total = self._zero_row.expand(len(candidates), -1)
            if state.delta:
                stored = sorted(state.delta)
                for row in stored:
                    self._validate_row(row)
                indices = torch.tensor([head * self.config.buckets + row for head, row in stored],
                                       device=total.device, dtype=torch.long)
                values = torch.stack([state.delta[row] for row in stored])
                # Keep the graph even for explicitly stored zero values, notably
                # a forward-zero D2 update whose gate must still receive gradients.
                total = total.index_copy(0, indices, values)
            return candidates, total
        candidates = sorted(state.delta)
        if not candidates:
            return candidates, self.base_table.new_empty((0, self.config.row_dim))
        # T0 is exactly zero. A single stack avoids one GPU add per candidate.
        return candidates, torch.stack([state.delta[row] for row in candidates])

    def retrieve(
        self, state: MemoryState, h1_last: Tensor, mode: str = "hard",
        alpha: float = 1.0, temperature: float = 1.0, null_key: bool = False,
        score_mode: str | None = None,
    ) -> ReadResult:
        """Read the configured candidate domain using dense, mixed, or hard Top-8.

        full_table includes every physical slot, including never-written and
        zero-valued slots. registered is explicit historical compatibility.

        The optional fixed-logit zero-value null key participates only in the
        selected distribution's denominator. It is not a registered row and
        does not displace one of the eight real rows. In mixed mode its mass is
        alpha times its sparse-branch mass. Null keys do not by themselves give
        unselected scores direct gradients or guarantee exploration.
        """
        if mode not in {"dense", "mixed", "hard"}:
            raise ValueError(f"unknown retrieval mode: {mode}")
        selected_score_mode = self.config.score_mode if score_mode is None else score_mode
        if selected_score_mode not in {"scaled_dot", "cosine"}:
            raise ValueError("score_mode must be scaled_dot or cosine")
        if not 0.0 <= alpha <= 1.0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("alpha must be in [0,1] and temperature must be positive")
        if tuple(h1_last.shape) != (self.config.hidden_size,):
            raise ValueError("query hidden vector has wrong shape")
        candidates, total = self.total_rows(state)
        empty_scores = self.base_table.new_empty(0)
        if not candidates:
            return ReadResult(
                value=self.base_table.new_zeros(self.config.num_heads * self.config.row_dim),
                rows=[], weights=empty_scores, scores=empty_scores,
                all_weights=empty_scores, candidates=[],
                indices=torch.empty(0, device=self.base_table.device, dtype=torch.long),
                null_weight=self.base_table.new_zeros(()),
                temperature=float(temperature), score_mode=selected_score_mode,
                retrieval_space=self.config.retrieval_space,
                physical_slot_count=self.config.num_heads * self.config.buckets,
                stored_row_count=len(state.delta),
            )
        heads = torch.tensor([row[0] for row in candidates], device=total.device, dtype=torch.long)
        query = self.query_net(h1_last.to(self.query_net.weight.dtype))
        keys = self.key_net(torch.cat([total, self.key_head_embedding(heads)], dim=-1))
        if selected_score_mode == "cosine":
            # A fixed temperature is applied below. Do not also divide cosine
            # scores by sqrt(key_dim), which would change the chosen scale.
            query = F.normalize(query, p=2, dim=-1, eps=1e-8)
            keys = F.normalize(keys, p=2, dim=-1, eps=1e-8)
            scores = keys @ query
        else:
            # Preserve v1's executed arithmetic and default configuration.
            scores = (keys @ query) / math.sqrt(self.config.key_dim)
        # Candidates are sorted by physical ID. Stable sorting therefore gives
        # reproducible (head,row) tie breaking, without perturbing the logits.
        indices = torch.argsort(scores, descending=True, stable=True)[:min(8, len(candidates))]
        selected_scores = scores[indices] / temperature
        null_weight = scores.new_zeros(())
        if null_key:
            sparse_probs = torch.cat([selected_scores, scores.new_zeros(1)]).softmax(0)
            sparse_selected, sparse_null = sparse_probs[:-1], sparse_probs[-1]
        else:
            sparse_selected = selected_scores.softmax(0)
            sparse_null = scores.new_zeros(())
        sparse = torch.zeros_like(scores).scatter(0, indices, sparse_selected)
        if mode == "hard":
            all_weights = sparse
            null_weight = sparse_null
        elif mode == "dense":
            all_weights = (scores / temperature).softmax(0)
        else:
            dense = (scores / temperature).softmax(0)
            all_weights = (1.0 - alpha) * dense + alpha * sparse
            null_weight = alpha * sparse_null
        if self.config.retrieval_space == "full_table":
            # This dense product includes every physical row. Head-major layout
            # avoids materializing another full-table weighted-value tensor.
            slots = torch.bmm(all_weights.reshape(self.config.num_heads, 1, self.config.buckets),
                              total.reshape(self.config.num_heads, self.config.buckets,
                                            self.config.row_dim)).squeeze(1)
        else:
            slots = total.new_zeros(self.config.num_heads, self.config.row_dim)
            slots = slots.index_add(0, heads, all_weights.unsqueeze(-1) * total)
        rows = [candidates[index] for index in indices.detach().cpu().tolist()]
        return ReadResult(
            value=slots.reshape(-1), rows=rows, weights=all_weights[indices],
            scores=scores, all_weights=all_weights, candidates=candidates,
            indices=indices, null_weight=null_weight,
            temperature=float(temperature), score_mode=selected_score_mode,
            retrieval_space=self.config.retrieval_space,
            physical_slot_count=self.config.num_heads * self.config.buckets,
            stored_row_count=len(state.delta),
        )

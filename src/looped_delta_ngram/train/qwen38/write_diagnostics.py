"""Detached, update-local observations of actual write and budget arithmetic.

The collector never participates in routing, clipping, masks, or loss. It
retains Python numbers only; exact empirical quantiles use the update's whole
row sample pool instead of averaging block quantiles. Empty statistics are
None so the log renderer can omit them while keeping their zero denominator.
"""
from __future__ import annotations

from array import array

import numpy as np
import torch


def _score_statistics(scores):
    count = scores.numel()
    if not count:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    with torch.no_grad():
        values = scores.detach().double()
        # Keep the full population on its current device; only four reduced
        # scalars cross to CPU. Scaling prevents diagnostic-only overflow.
        scale = values.abs().max()
        scaled = values / torch.where(scale > 0, scale, torch.ones_like(scale))
        mean = scaled.mean().clamp(-1., 1.) * scale
        std = scaled.std(correction=0).clamp_max(1.) * scale
        mean, std, low, high = torch.stack((mean, std, values.min(), values.max())).cpu().tolist()
    return {"count": count, "mean": mean, "std": std, "min": low, "max": high}


def _quantiles(values):
    if not values:
        return {"median": None, "p95": None, "max": None}
    samples = np.frombuffer(values, dtype=np.float64)
    median, p95 = np.quantile(samples, [.5, .95], method="linear")
    return {"median": float(median), "p95": float(p95), "max": float(samples.max())}


class WriteDiagnostics:
    """One collector per optimizer update, including all of its write blocks."""

    def __init__(self, *, clean=False):
        self._score_count = 0
        self._blocks = {}
        self._native = {group: {"count": 0, "zero_radius_count": 0,
            "zero_radius_nonzero_count": 0, "undefined_ratio_count": 0, "values": array("d")}
            for group in ("count_1", "count_ge_2")}
        self._clean = clean
        kinds = ("main",) if clean else ("mixed", "occ")
        self._projection = {bank: {kind: {"count": 0, "triggered": 0}
            for kind in kinds} for bank in ("native", "unigram")}

    def record_budget(self, owner_id, block_index, population, scores):
        """Observe the exact raw z vector passed to the successful solver.

        The caller supplies the complete post-write/pre-prune population,
        including persistent rows not touched by the current source block.
        This is neither the per-event writer score nor shifted z_prime.
        """
        self._score_count += scores.numel()
        record = self._blocks.setdefault((int(owner_id), int(block_index)), {})
        record[population] = _score_statistics(scores)

    def record_native_write(self, complete_means, bases, counts, row_ids, cap):
        """Observe f=mean(complete target)-T0 before EMA/state projection.

        Inputs are already grouped by (owner,row) within the arrived block;
        counts are the real post-write row counts. Native padding is excluded.
        Zero radii are reported separately, never changed by an epsilon.
        """
        with torch.no_grad():
            valid = row_ids.detach() > 0
            post_counts = counts.detach()[valid]
            residual = complete_means.detach()[valid].double() - bases.detach()[valid].double()
            norms = torch.linalg.vector_norm(residual, dim=1)
            if cap.mode == "native_relative":
                radii = torch.linalg.vector_norm(bases.detach()[valid].double(), dim=1) * cap.limit
                zero = radii == 0
                ratios = norms.new_full(norms.shape, float("nan"))
                positive = radii > 0
                ratios[positive] = norms[positive] / radii[positive]
            else:
                zero = torch.zeros_like(post_counts, dtype=torch.bool)
                ratios = norms.new_full(norms.shape, float("nan"))
            for name, selected in (("count_1", post_counts == 1), ("count_ge_2", post_counts >= 2)):
                group = self._native[name]
                finite = selected & torch.isfinite(ratios)
                group["count"] += int(selected.sum())
                group["zero_radius_count"] += int((selected & zero).sum())
                group["zero_radius_nonzero_count"] += int((selected & zero & (norms > 0)).sum())
                group["undefined_ratio_count"] += int((selected & ~torch.isfinite(ratios)).sum())
                # Compact CPU doubles are the only sample buffer retained.
                group["values"].frombytes(ratios[finite].cpu().contiguous().numpy().tobytes())

    def record_projection(self, bank, kind, triggered):
        """Count actual newly processed row projections, including no-cap rows."""
        if self._clean and kind == "mixed":
            kind = "main"
        target = self._projection[bank][kind]
        target["count"] += triggered.numel()
        target["triggered"] += int(triggered.detach().sum())

    def snapshot(self):
        native = {name: {key: value for key, value in group.items() if key != "values"}
                  | {"finite_count": len(group["values"]), **_quantiles(group["values"])}
                  for name, group in self._native.items()}
        projection = {bank: {kind: {**value,
            "rate": value["triggered"] / value["count"] if value["count"] else None}
            for kind, value in kinds.items()} for bank, kinds in self._projection.items()}
        return {"budget_scores": {"count": self._score_count,
                    "blocks": [{"owner_id": owner, "block_index": block,
                                "populations": {name: dict(value) for name, value in populations.items()}}
                               for (owner, block), populations in self._blocks.items()]},
                "native_write": native, "projection": projection}

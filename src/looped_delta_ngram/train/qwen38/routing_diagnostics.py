"""Detached, original-query-only routing and read norms for one update.

Every valid address-masked query position is an opportunity, including prompt
and teacher-forced target-prefix positions. Native heads count separately
(16 opportunities per token); unigram counts once per token. A separate hit
denominator distinguishes choosing null with stored memory from empty reads.
Sources, padding, disabled legacy routers and backward replays are excluded.
Explicit question metadata only groups observations and never enters routing.
Write-count groups use the actual selected address after expert fallback:
0 (missing), 1, 2-5 and >5. Contribution norms include null zeros and the
existing native receiver cap, after the row mask exactly once and before the
native 160-wide frozen projection or unigram 2560-wide fusion. Quantiles use
linear interpolation over all individual reads, never averages of quantiles.
"""
from __future__ import annotations

from array import array
import math

import torch

from .schedule import normalize_question_kind


QUESTION_KINDS = ("memory", "unknown", "common", "raw", "unclassified")
ROUTE_SLOTS = ("mixed", "old", "new", "null")
WRITE_COUNT_GROUPS = ("0", "1", "2-5", ">5")


def read_contribution_norms(values):
    """Final residual norms without FP32 squared-sum overflow or a graph."""
    return values.detach().double().norm(dim=-1)


def _summary(counts):
    opportunities, selected, hits, selected_on_hits = counts
    return {"routing_opportunities": opportunities, "null_selected": selected,
            "null_selection_ratio": selected / opportunities if opportunities else None,
            "memory_hit_opportunities": hits, "null_selected_on_hits": selected_on_hits,
            "null_selection_ratio_on_hits": selected_on_hits / hits if hits else None}


def _route_summary(counts):
    total = sum(counts)
    return {"routing_opportunities": total,
            "selection_counts": dict(zip(ROUTE_SLOTS, counts)),
            "selection_ratios": {name: count / total if total else None
                                 for name, count in zip(ROUTE_SLOTS, counts)}}


def _norm_summary(values):
    ordered = sorted(values)
    def quantile(probability):
        if not ordered:
            return None
        position = (len(ordered) - 1) * probability
        lower, upper = math.floor(position), math.ceil(position)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {"count": len(ordered), "median": quantile(.5), "p95": quantile(.95)}


class QueryRoutingAccumulator:
    """CPU integer totals and scalar norm samples, with no retained tensors.

    The original four-argument observer still populates the exact legacy null
    summaries. Four-slot ratios require actual slot indices; write-count
    groups additionally require actual address counts, never inferred hits.
    """

    def __init__(self):
        self._counts = {}
        self._routes = {}
        self._by_write_count = {}
        self._contributions = {}

    def observer(self, question_kind):
        kind = normalize_question_kind(question_kind, allow_raw=True) or "unclassified"
        return _QueryRoutingObserver(self, kind)

    def _record(self, bank, kind, counts, routes=None, by_write_count=None, contributions=()):
        by_kind = self._counts.setdefault(bank, {name: [0, 0, 0, 0] for name in QUESTION_KINDS})
        by_kind[kind] = [old + value for old, value in zip(by_kind[kind], counts)]
        totals = self._routes.setdefault(bank, [0, 0, 0, 0])
        if routes is not None:
            self._routes[bank] = [old + value for old, value in zip(totals, routes)]
        grouped = self._by_write_count.setdefault(bank, {name: [0, 0, 0, 0] for name in WRITE_COUNT_GROUPS})
        if by_write_count is not None:
            for name, values in zip(WRITE_COUNT_GROUPS, by_write_count):
                grouped[name] = [old + value for old, value in zip(grouped[name], values)]
        self._contributions.setdefault(bank, array("d")).extend(contributions)

    def snapshot(self):
        return {bank: {"overall": _summary([sum(counts[index] for counts in by_kind.values())
                                            for index in range(4)]),
                       "by_question_kind": {kind: _summary(counts) for kind, counts in by_kind.items()},
                       "route_selection": _route_summary(self._routes[bank]),
                       "by_write_count": {name: _route_summary(counts)
                                          for name, counts in self._by_write_count[bank].items()},
                       "read_contribution": _norm_summary(self._contributions[bank])}
                for bank, by_kind in sorted(self._counts.items())}


class _QueryRoutingObserver:
    """The bound frame may outlive forward; later replay calls are no-ops."""

    def __init__(self, accumulator, kind):
        self._accumulator, self._kind = accumulator, kind
        self._active = self._used = False
        self._seen = set()

    def __enter__(self):
        if self._used:
            raise RuntimeError("a query routing observer cannot be reopened for replay")
        self._active = self._used = True
        return self

    def __exit__(self, *args):
        self._active = False

    def __call__(self, bank, null_selected, hits, valid_mask, *, selected=None,
                 counts=None, contribution=None):
        """Observe flat choices/counts and final per-read L2 norms once.

        Optional fields are detached before reduction. ``contribution`` is a
        flat float vector of norms, not the full selected-value matrix.
        """
        if not self._active or bank in self._seen:
            return
        if bank not in ("native", "unigram"):
            raise ValueError("routing observations require an explicit native/unigram bank")
        tensors = (null_selected, hits, valid_mask)
        if (any(not isinstance(value, torch.Tensor) or value.ndim != 1 or value.dtype != torch.bool
                for value in tensors)
                or any(value.shape != valid_mask.shape or value.device != valid_mask.device for value in tensors)):
            raise ValueError("routing observations need aligned flat boolean selection, hit and validity masks")
        for name, value in (("selected", selected), ("counts", counts), ("contribution", contribution)):
            if value is None:
                continue
            if (not isinstance(value, torch.Tensor) or value.shape != valid_mask.shape
                    or value.device != valid_mask.device
                    or (name == "contribution" and not value.is_floating_point())
                    or (name != "contribution" and value.dtype != torch.int64)):
                raise ValueError(f"{name} must be a flat aligned routing diagnostic tensor")
        null_selected, hits, valid = (value.detach() for value in tensors)
        hit_valid = hits & valid
        null_counts = torch.stack((valid.sum(), (null_selected & valid).sum(), hit_valid.sum(),
                                   (null_selected & hit_valid).sum())).cpu().tolist()
        routes, grouped = None, None
        if selected is not None:
            slots = selected.detach()[valid]
            if bool(((slots < 0) | (slots > 3)).any()):
                raise ValueError("selected slots must be mixed/old/new/null indices in [0,3]")
            routes = torch.bincount(slots, minlength=4).cpu().tolist()
            if counts is not None:
                writes = counts.detach()[valid]
                if bool((writes < 0).any()):
                    raise ValueError("selected-address write counts must be nonnegative")
                groups = torch.where(writes < 2, writes, torch.where(writes <= 5, 2, 3))
                grouped = torch.bincount(groups * 4 + slots, minlength=16).reshape(4, 4).cpu().tolist()
        contributions = () if contribution is None else contribution.detach()[valid].double().cpu().tolist()
        self._accumulator._record(bank, self._kind, null_counts, routes, grouped, contributions)
        self._seen.add(bank)

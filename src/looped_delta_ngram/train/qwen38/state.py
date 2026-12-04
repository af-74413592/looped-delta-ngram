"""Functional active-row storage and explicit EMA rules for Qwen3.8 training.

This is a value/count bank, not the complete memory protocol: slots, routing
codes, learned ranking scores, write-budget solving and expert-code lookup
belong to their callers. One bank has one row width. Native PLE rows and an
embedding-width branch must use separate banks rather than padded rows.

All stored deltas use FP32. Updates retain the complete
autograd history, change touched (owner, row) pairs only, and never apply a
global clock or lazy decay. State clipping is an explicit opt-in after event
averaging and EMA, separate from any target cap applied by the writer. The
default uncapped path retains its original FP32 arithmetic. Opted-in state
clipping computes the mean/EMA/norm in FP64 to avoid intermediate overflow,
then stores the hard radial projection in FP32. No cap or migration policy is
selected implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor

from .row_index import positions_in_sorted_pairs, merge_sorted_pairs


COMPLETE_ROW_EMA = "complete_row_ema"
ZERO_BASE_BIAS_CORRECTED_EMA = "zero_base_bias_corrected_ema"
UPDATE_MODES = (COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA)


@dataclass(frozen=True)
class StateCapConfig:
    """Optional raw-state bound, independent of writer target/output caps.

    native_relative uses radius ``limit * ||effective frozen T0||_2``;
    absolute uses radius ``limit``. A zero radius intentionally gives zero
    state and zero derivative, including at the origin. Limits are constants,
    never learned tensors. The default none mode does not change arithmetic.
    """

    mode: str = "none"
    limit: float | None = None

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in ("none", "native_relative", "absolute"):
            raise ValueError("state cap mode must be none, native_relative or absolute")
        if self.mode == "none":
            if self.limit is not None:
                raise ValueError("none state cap must not supply a limit")
            return
        if type(self.limit) not in (int, float):
            raise ValueError("state cap limit must be an explicit finite nonnegative scalar")
        try:
            limit = float(self.limit)
        except OverflowError as error:
            raise ValueError("state cap limit must be finite") from error
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("state cap limit must be finite and nonnegative")
        object.__setattr__(self, "limit", limit)


@dataclass(frozen=True)
class StateCapPolicy:
    """Immutable per-bank options; no relative cap on the zero-base unigram.

    Native line-B clipping is relative to its actual frozen effective base.
    Unigram capacity, when capped, must instead be an explicit absolute norm.
    These are generic options. The Qwen3.8 main method requires the native
    relative cap and no unigram state cap; the separate 8B recipe is unchanged.
    """

    native: StateCapConfig = field(default_factory=StateCapConfig)
    unigram: StateCapConfig = field(default_factory=StateCapConfig)

    def __post_init__(self):
        if not isinstance(self.native, StateCapConfig) or not isinstance(self.unigram, StateCapConfig):
            raise ValueError("both bank state caps must be StateCapConfig objects")
        if self.native.mode not in ("none", "native_relative"):
            raise ValueError("native state cap must be none or native_relative")
        if self.unigram.mode not in ("none", "absolute"):
            raise ValueError("zero-base unigram state cap must be none or an explicit absolute limit")


def _clip_state_delta(updated: Tensor, bases: Tensor, cap: StateCapConfig, *, projection_observer=None) -> Tensor:
    """Project touched post-EMA deltas, with the ordinary radial derivative.

    Only binding rows are projected; below-cap rows receive no repeated norm
    factor. Base rows are frozen. A one-ULP inward correction is used only if
    FP32 rounding would cross the bound; it preserves the analytic projection
    derivative rather than detaching the radial scale. Finite values whose
    uncapped result cannot fit FP32 still fail instead of silently saturating.
    """
    if not bool(torch.isfinite(updated.detach()).all()):
        raise ValueError("post-EMA state must be finite before state clipping")
    norms = torch.linalg.vector_norm(updated, dim=1)
    if cap.mode == "native_relative":
        radii = torch.linalg.vector_norm(bases.detach().double(), dim=1) * cap.limit
    else:
        radii = updated.new_full((len(updated),), cap.limit)
    zero = (radii == 0).nonzero().flatten()
    outside = ((norms > radii) & (radii > 0)).nonzero().flatten()
    values = updated
    if len(zero):
        values = values.index_copy(0, zero, updated[zero] * 0.)
    if len(outside):
        projected = updated[outside] * (radii[outside] / norms[outside])[:, None]
        values = values.index_copy(0, outside, projected)
    stored = values.float()
    if not bool(torch.isfinite(stored.detach()).all()):
        raise ValueError("post-EMA state cannot be represented as finite FP32")
    # A nearest FP32 rounding may land just outside the mathematical sphere,
    # especially at subnormal radii. Moving each rounded component one ULP
    # toward zero puts it no farther out than the FP64 projected component.
    with torch.no_grad():
        overshoot = (torch.linalg.vector_norm(stored.double(), dim=1) > radii).nonzero().flatten()
        inward = torch.nextafter(stored[overshoot], torch.zeros_like(stored[overshoot]))
    if len(overshoot):
        rounded = stored[overshoot]
        stored = stored.index_copy(0, overshoot, rounded + (inward - rounded.detach()))
    if projection_observer is not None:
        with torch.no_grad():
            triggered = norms.detach() > radii.detach()
        projection_observer(triggered)
    return stored


def _ids(name: str, value: Tensor, *, device=None, length=None) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != torch.int64 or value.ndim != 1):
        raise ValueError(f"{name} must be a one-dimensional int64 tensor")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on the bank device")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} has the wrong length")
    if bool((value < 0).any()):
        raise ValueError(f"{name} must contain nonnegative IDs")


def _matrix(name: str, value: Tensor, *, rows: int, width: int, device) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != torch.float32 or value.shape != (rows, width)):
        raise ValueError(f"{name} must be a dense FP32 tensor of shape [{rows}, {width}]")
    if value.device != device:
        raise ValueError(f"{name} must be on the bank device")
    if not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(f"{name} must be finite")


def _alpha(value: float, mode: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("alpha must be a finite number in [0, 1]")
    if value == 1 and mode != ZERO_BASE_BIAS_CORRECTED_EMA:
        raise ValueError("alpha=1 requires the zero-base running mean")
    return float(value)


def _first_indices(inverse: Tensor, groups: int) -> Tensor:
    """First input index of each group, without packing owner and row IDs."""
    initial = inverse.new_full((groups,), len(inverse))
    return initial.scatter_reduce(0, inverse, torch.arange(len(inverse), device=inverse.device),
                                  reduce="amin", include_self=True)


def _group_bases(keys: Tensor, base_rows: Tensor):
    unique, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
    first = _first_indices(inverse, len(unique))
    bases = base_rows.detach()[first]
    if not torch.equal(base_rows.detach(), bases[inverse]):
        raise ValueError("base_rows must be identical for the same (owner_id, row_id)")
    return unique, inverse, bases


def _read_scale(name: str, value, *, length: int, reference: Tensor) -> Tensor:
    if value is None:
        return reference.new_ones(length)
    if type(value) in (int, float):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
        return reference.new_full((length,), float(value))
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != torch.float32 or value.device != reference.device
            or value.shape not in (torch.Size([]), torch.Size([length]))):
        raise ValueError(f"{name} must be an FP32 scalar or [{length}] tensor on the bank device")
    if not bool((torch.isfinite(value.detach()) & (value.detach() >= 0)
                 & (value.detach() <= 1)).all()):
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return value.expand(length)


@dataclass(frozen=True)
class RowLookup:
    """Query-order online values; an absent address has zero delta/count."""

    delta: Tensor
    counts: Tensor
    present: Tensor


@dataclass(frozen=True)
class ActiveRowBank:
    """An immutable-by-API sparse bank with lexicographically sorted addresses.

    Public tensors must be treated as read-only. Methods never modify the bank
    or input tensors, and frozen fields prevent rebinding; PyTorch itself does
    not prohibit a caller from mutating a tensor's contents.

    base_rows is a detached snapshot for active-address consistency checks,
    not the frozen model's base table. Reads always require the caller's base
    lookup, including for absent/pruned rows. Pruning cannot erase that model
    table. Use stable owner IDs and model/base identity for a bank's lifetime.
    """

    owner_ids: Tensor
    row_ids: Tensor
    delta: Tensor
    counts: Tensor
    base_rows: Tensor

    def __post_init__(self) -> None:
        _ids("owner_ids", self.owner_ids)
        n, device = len(self.owner_ids), self.owner_ids.device
        _ids("row_ids", self.row_ids, device=device, length=n)
        _ids("counts", self.counts, device=device, length=n)
        if bool((self.counts == 0).any()):
            raise ValueError("active rows must have positive write-block counts")
        if (not isinstance(self.delta, Tensor) or self.delta.ndim != 2
                or self.delta.shape[1] < 1):
            raise ValueError("delta must have a positive row width")
        _matrix("delta", self.delta, rows=n, width=self.delta.shape[1], device=device)
        _matrix("base_rows", self.base_rows, rows=n, width=self.delta.shape[1], device=device)
        if n > 1:
            ordered = ((self.owner_ids[1:] > self.owner_ids[:-1])
                       | ((self.owner_ids[1:] == self.owner_ids[:-1])
                          & (self.row_ids[1:] > self.row_ids[:-1])))
            if not bool(ordered.all()):
                raise ValueError("addresses must be unique and sorted by (owner_id, row_id)")
        object.__setattr__(self, "base_rows", self.base_rows.detach())

    @property
    def width(self) -> int:
        return self.delta.shape[1]

    @property
    def device(self):
        return self.delta.device

    @property
    def values(self) -> Tensor:
        """Alias for the online delta, never a complete T0 + delta row."""
        return self.delta

    def __len__(self) -> int:
        return len(self.owner_ids)

    @classmethod
    def empty(cls, width: int, device="cpu") -> ActiveRowBank:
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        ids = torch.empty(0, device=device, dtype=torch.int64)
        values = torch.empty((0, width), device=device, dtype=torch.float32)
        return cls(ids, ids.clone(), values, ids.clone(), values.clone())

    def _keys(self) -> Tensor:
        return torch.stack((self.owner_ids, self.row_ids), dim=1)

    def _queries(self, owner_ids: Tensor, row_ids: Tensor) -> Tensor:
        _ids("owner_ids", owner_ids, device=self.device)
        _ids("row_ids", row_ids, device=self.device, length=len(owner_ids))
        return torch.stack((owner_ids, row_ids), dim=1)

    def _positions(self, query_keys: Tensor) -> Tensor:
        return positions_in_sorted_pairs(self.owner_ids, self.row_ids, query_keys)

    def lookup(self, owner_ids: Tensor, row_ids: Tensor) -> RowLookup:
        keys = self._queries(owner_ids, row_ids)
        positions = self._positions(keys)
        present = positions >= 0
        if not len(self):
            return RowLookup(self.delta.new_zeros((len(keys), self.width)),
                             self.counts.new_zeros(len(keys)), present)
        safe = positions.clamp_min(0)
        delta = torch.where(present[:, None], self.delta[safe], torch.zeros_like(self.delta[safe]))
        counts = torch.where(present, self.counts[safe], torch.zeros_like(positions))
        return RowLookup(delta, counts, present)

    def _check_existing_bases(self, keys: Tensor, bases: Tensor) -> None:
        positions = self._positions(keys)
        found = positions >= 0
        if bool(found.any()) and not torch.equal(self.base_rows[positions[found]], bases[found].detach()):
            raise ValueError("base_rows changed for an active (owner_id, row_id)")

    def upsert_block(self, owner_ids: Tensor, row_ids: Tensor, complete_targets: Tensor,
                     base_rows: Tensor, *, mode: str, alpha: float = .99,
                     state_cap: StateCapConfig | None = None, diagnostics=None) -> ActiveRowBank:
        """Average each address's events and apply exactly one row-local EMA.

        All events belong to one arrived block per owner. Targets must already
        express complete rows in that bank's coordinate system. A native update
        is delta' = alpha*delta + (1-alpha)*(mean(target)-T0).
        Zero-base mode requires T0=0 and uses w_n=(1-alpha)/(1-alpha**n),
        with the limit w_n=1/n at alpha=1. The update is
        delta'=(1-w_n)*delta+w_n*mean(target), where n counts touched blocks.
        An explicit state_cap projects that resulting raw delta once, after
        the mean and EMA, before the caller applies read masks or pruning.
        Untouched rows are copied unchanged. Keep the cap policy immutable for
        the lifetime of a bank; none is the backward-compatible default.

        Frozen base snapshots are detached; targets and old deltas are not.
        Same-address bases must agree exactly within this call and with every
        active snapshot. The caller owns immutable base identity after prune.
        This primitive does not reset state for a hash collision: a separate
        collision policy must explicitly prune/replace an online address.
        """
        if mode not in UPDATE_MODES:
            raise ValueError(f"mode must be one of {UPDATE_MODES}")
        cap = StateCapConfig() if state_cap is None else state_cap
        if not isinstance(cap, StateCapConfig):
            raise ValueError("state_cap must be a StateCapConfig")
        if cap.mode == "native_relative" and mode != COMPLETE_ROW_EMA:
            raise ValueError("native_relative state cap cannot define a zero-base unigram capacity")
        alpha = _alpha(alpha, mode)
        keys = self._queries(owner_ids, row_ids)
        _matrix("complete_targets", complete_targets, rows=len(keys), width=self.width, device=self.device)
        _matrix("base_rows", base_rows, rows=len(keys), width=self.width, device=self.device)
        if mode == ZERO_BASE_BIAS_CORRECTED_EMA and bool((base_rows.detach() != 0).any()):
            raise ValueError("zero_base_bias_corrected_ema requires exactly zero base_rows")
        if not len(keys):
            return self
        touched, inverse, bases = _group_bases(keys, base_rows)
        self._check_existing_bases(touched, bases)
        old = self.lookup(touched[:, 0], touched[:, 1])
        if bool((old.counts == torch.iinfo(torch.int64).max).any()):
            raise OverflowError("write-block count would overflow int64")
        work = complete_targets if cap.mode == "none" else complete_targets.double()
        previous = old.delta if cap.mode == "none" else old.delta.double()
        frozen = bases if cap.mode == "none" else bases.double()
        multiplicity = torch.bincount(inverse, minlength=len(touched)).to(work.dtype)
        means = work.new_zeros((len(touched), self.width)).index_add(
            0, inverse, work) / multiplicity[:, None]
        counts = old.counts + 1
        bank_name = "native" if mode == COMPLETE_ROW_EMA else "unigram"
        observer = None
        if diagnostics is not None:
            valid = touched[:, 1] > 0 if bank_name == "native" else torch.ones_like(counts, dtype=torch.bool)
            observer = lambda triggered: diagnostics.record_projection(bank_name, "mixed", triggered[valid])
            if bank_name == "native":
                diagnostics.record_native_write(means, bases, counts, touched[:, 1], cap)
        if mode == COMPLETE_ROW_EMA:
            updated = alpha * previous + (1. - alpha) * (means - frozen)
        else:
            if alpha == 1:
                weight = counts.double().reciprocal()
            elif alpha == 0:
                weight = torch.ones_like(counts, dtype=torch.float64)
            else:
                weight = (1. - alpha) / -torch.expm1(counts.double() * math.log(alpha))
                weight = torch.where(counts == 1, torch.ones_like(weight), weight)
            weight = weight.to(work.dtype)[:, None]
            updated = (1. - weight) * previous + weight * means
        if cap.mode != "none":
            updated = _clip_state_delta(updated, bases, cap, projection_observer=observer)
        elif observer is not None:
            observer(torch.zeros_like(counts, dtype=torch.bool))
        union, old_at, new_at = merge_sorted_pairs(self.owner_ids, self.row_ids, touched)
        values = self.delta.new_zeros((len(union), self.width)).index_copy(
            0, old_at, self.delta).index_copy(0, new_at, updated)
        all_bases = self.base_rows.new_zeros((len(union), self.width)).index_copy(
            0, old_at, self.base_rows).index_copy(0, new_at, bases)
        all_counts = self.counts.new_zeros(len(union)).index_copy(
            0, old_at, self.counts).index_copy(0, new_at, counts)
        return ActiveRowBank(union[:, 0], union[:, 1], values, all_counts, all_bases)

    def prune(self, keep_mask: Tensor) -> ActiveRowBank:
        """Remove online state/counts only; caller-provided T0 is unaffected."""
        if (not isinstance(keep_mask, Tensor) or keep_mask.layout != torch.strided
                or keep_mask.dtype != torch.bool or keep_mask.shape != (len(self),)
                or keep_mask.device != self.device):
            raise ValueError("keep_mask must be a bool [active_rows] tensor on the bank device")
        return ActiveRowBank(self.owner_ids[keep_mask], self.row_ids[keep_mask],
                             self.delta[keep_mask], self.counts[keep_mask], self.base_rows[keep_mask])

    def read(self, owner_ids: Tensor, row_ids: Tensor, base_rows: Tensor, *,
             mask=None, gamma=None) -> Tensor:
        """Return frozen T0 + gamma * mask * delta in the query order.

        Missing addresses still return their supplied T0. Both scales default
        to one and may be numbers, FP32 scalars or FP32 [queries] tensors in
        [0,1]. Gradients through scales and online values are retained. Reading
        a zero mask does not prune; physical pruning is an explicit operation.
        """
        keys = self._queries(owner_ids, row_ids)
        _matrix("base_rows", base_rows, rows=len(keys), width=self.width, device=self.device)
        unique, _, bases = _group_bases(keys, base_rows)
        self._check_existing_bases(unique, bases)
        m = _read_scale("mask", mask, length=len(keys), reference=self.delta)
        g = _read_scale("gamma", gamma, length=len(keys), reference=self.delta)
        found = self.lookup(owner_ids, row_ids)
        return base_rows.detach() + (g * m)[:, None] * found.delta

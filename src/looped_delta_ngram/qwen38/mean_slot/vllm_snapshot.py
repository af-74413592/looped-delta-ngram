"""Immutable two-bank FP32 memory snapshots for the Qwen3.8 Mean-Slot vLLM reader.

Snapshots store budget-masked effective residuals for one trajectory owner:
  * native bank: physical PLE row ID in [1, row_capacity] -> FP32 [160]
  * unigram bank: token ID in [0, vocab_size) -> FP32 [2560]

Query inference is read-only, so masks m_j are constant and pre-multiplied into
the stored FP32 residuals during export or live commit. No Lagrangian budget
solve or BF16 table merge happens during token generation.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import Tensor

from .layout import PLELayout
from .memory import NATIVE_ROW_WIDTH, UNIGRAM_ROW_WIDTH
from .online import OnlineMemory, OnlineReadView

SNAPSHOT_FORMAT = "looped-delta-ngram-qwen38-mean-slot-vllm-snapshot"
SNAPSHOT_SCHEMA = 1
DEFAULT_VOCAB_SIZE = 248320
_LAYOUT_FIELDS = frozenset({
    "head_offsets", "head_vocab_sizes", "input_dim", "row_width",
    "heads_per_order", "orders", "hc_count", "ple_layer_id",
})
_PAYLOAD_FIELDS = frozenset({
    "format", "schema", "identity", "layout", "vocab_size", "owner_id",
    "row_format", "masks_materialized", "source_kind", "content_sha256",
    "native_rows", "native_values", "unigram_rows", "unigram_values",
})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _tensor_sha256(value: Tensor) -> str:
    cpu = value.detach().contiguous().cpu()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_sha256(value: str, label: str = "expected_sha256") -> str:
    _require(
        isinstance(value, str) and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value),
        f"{label} must be a 64-character hex SHA256",
    )
    return value.lower()


def _check_owner(owner_id: int) -> None:
    _require(type(owner_id) is int and owner_id == 0,
             "vLLM snapshot serving requires canonical integer owner_id=0")


def _resolve_source_owner_id(source_owner_id: int | None, present_owners: set[int]) -> int:
    if source_owner_id is None:
        if not present_owners:
            return 0
        _require(len(present_owners) == 1,
                 "multi-owner memory requires an explicit source_owner_id")
        return next(iter(present_owners))
    _require(type(source_owner_id) is int and source_owner_id >= 0,
             "source_owner_id must be a nonnegative integer")
    if present_owners:
        _require(
            source_owner_id in present_owners,
            f"source_owner_id={source_owner_id} is absent from non-empty memory owners {sorted(present_owners)}",
        )
    return source_owner_id


def _check_vocab_size(vocab_size: int) -> int:
    _require(type(vocab_size) is int and vocab_size > 0,
             "vocab_size must be a positive integer")
    return vocab_size


def _check_device(device: torch.device | str) -> torch.device:
    resolved = torch.device(device)
    _require(resolved.type in {"cpu", "cuda"}, "snapshot device must be cpu or cuda")
    return resolved


def coerce_ple_layout(layout: PLELayout | Mapping[str, Any]) -> PLELayout:
    if isinstance(layout, PLELayout):
        return layout
    _require(isinstance(layout, Mapping) and set(layout) == _LAYOUT_FIELDS,
             "layout must provide the complete Qwen3.8 PLELayout fields")
    fields = dict(layout)
    for key in ("head_offsets", "head_vocab_sizes", "orders"):
        seq = fields[key]
        _require(isinstance(seq, (tuple, list)) and all(type(v) is int for v in seq),
                 f"layout {key} must be a sequence of integers")
        fields[key] = tuple(seq)
    for key in _LAYOUT_FIELDS - {"head_offsets", "head_vocab_sizes", "orders"}:
        _require(type(fields[key]) is int, f"layout {key} must be an integer")
    result = PLELayout(**fields)
    _require(result.row_capacity <= torch.iinfo(torch.int64).max,
             "layout row capacity exceeds int64")
    return result


def layout_to_dict(layout: PLELayout) -> dict[str, Any]:
    return {
        key: list(val) if isinstance(val, tuple) else val
        for key in sorted(_LAYOUT_FIELDS)
        for val in (getattr(layout, key),)
    }


def _normalize_identity(identity: Mapping[str, Any] | None) -> dict[str, Any]:
    if identity is None:
        return {"kind": "unspecified"}
    _require(isinstance(identity, Mapping) and bool(identity),
             "snapshot identity must be a nonempty JSON-serializable mapping")
    return json.loads(_canonical_json(dict(identity)))


def _validate_bank_tensors(
    rows: Tensor,
    values: Tensor,
    *,
    width: int,
    min_id: int,
    max_id_inclusive: int,
    bank_name: str,
) -> None:
    _require(isinstance(rows, Tensor) and rows.layout == torch.strided
             and rows.dtype == torch.int64 and rows.ndim == 1,
             f"{bank_name} rows must be strided int64 [R]")
    _require(isinstance(values, Tensor) and values.layout == torch.strided
             and values.dtype == torch.float32
             and values.shape == (rows.numel(), width),
             f"{bank_name} values must be strided float32 [R, {width}]")
    _require(rows.device == values.device and rows.device.type in {"cpu", "cuda"},
             f"{bank_name} rows and values must share a CPU or CUDA device")
    if rows.numel() > 0:
        _require(not bool(((rows < min_id) | (rows > max_id_inclusive)).any()),
                 f"{bank_name} row ID lies outside [{min_id}, {max_id_inclusive}]")
        if rows.numel() > 1:
            _require(bool((rows[1:] > rows[:-1]).all()),
                     f"{bank_name} row IDs must be strictly sorted and unique")
        _require(bool(torch.isfinite(values).all()),
                 f"{bank_name} values must be finite")


def snapshot_content_sha256(
    layout: PLELayout,
    vocab_size: int,
    native_rows: Tensor,
    native_values: Tensor,
    unigram_rows: Tensor,
    unigram_values: Tensor,
) -> str:
    return _canonical_sha256({
        "format": SNAPSHOT_FORMAT,
        "schema": SNAPSHOT_SCHEMA,
        "layout": layout_to_dict(layout),
        "vocab_size": vocab_size,
        "native_rows": {"count": native_rows.numel(), "sha256": _tensor_sha256(native_rows)},
        "native_values": {"shape": list(native_values.shape), "sha256": _tensor_sha256(native_values)},
        "unigram_rows": {"count": unigram_rows.numel(), "sha256": _tensor_sha256(unigram_rows)},
        "unigram_values": {"shape": list(unigram_values.shape), "sha256": _tensor_sha256(unigram_values)},
    })


def _extract_effective_bank(
    bank_rows,
    bank_masks: Tensor,
    *,
    source_owner_id: int,
    width: int,
    min_id: int,
    max_id_inclusive: int,
    bank_name: str,
    target_device: torch.device,
    drop_zero_rows: bool = True,
) -> tuple[Tensor, Tensor]:
    with torch.inference_mode(False), torch.no_grad():
        if len(bank_rows) == 0:
            return (
                torch.empty(0, dtype=torch.int64, device=target_device),
                torch.empty((0, width), dtype=torch.float32, device=target_device),
            )
        owner_keep = bank_rows.owner_ids == source_owner_id
        if not bool(owner_keep.any()):
            return (
                torch.empty(0, dtype=torch.int64, device=target_device),
                torch.empty((0, width), dtype=torch.float32, device=target_device),
            )
        rows = bank_rows.row_ids[owner_keep].detach().to(dtype=torch.int64)
        eff = (bank_masks[owner_keep].detach().float()[:, None]
               * bank_rows.delta[owner_keep].detach().float())
        if drop_zero_rows and rows.numel() > 0:
            nonzero = eff.ne(0.0).any(dim=-1)
            rows = rows[nonzero]
            eff = eff[nonzero]
        if rows.numel() > 1:
            order = torch.argsort(rows)
            rows = rows[order]
            eff = eff[order]
        rows_out = rows.to(device=target_device, copy=True).contiguous()
        vals_out = eff.to(device=target_device, copy=True).contiguous()
    _validate_bank_tensors(
        rows_out, vals_out,
        width=width, min_id=min_id, max_id_inclusive=max_id_inclusive,
        bank_name=bank_name,
    )
    return rows_out, vals_out


@dataclass(frozen=True)
class FrozenMeanSlotVLLMSnapshot:
    """Immutable GPU/CPU two-bank lookup table with tensor version guards."""

    _native_rows: Tensor = field(repr=False)
    _native_values: Tensor = field(repr=False)
    _unigram_rows: Tensor = field(repr=False)
    _unigram_values: Tensor = field(repr=False)
    _offsets: Tensor = field(repr=False)
    _ends: Tensor = field(repr=False)
    _identity_json: str = field(repr=False)
    _layout_json: str = field(repr=False)
    vocab_size: int
    content_sha256: str
    file_sha256: str | None = None
    source_kind: str = "online_memory"
    owner_id: int = 0
    _versions: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _check_owner(self.owner_id)
        _check_vocab_size(self.vocab_size)
        _check_sha256(self.content_sha256, "content_sha256")
        if self.file_sha256 is not None:
            _check_sha256(self.file_sha256, "file_sha256")
        object.__setattr__(
            self, "_versions",
            tuple(tensor._version for tensor in self._tensors()),
        )

    def _tensors(self) -> tuple[Tensor, ...]:
        return (
            self._native_rows, self._native_values,
            self._unigram_rows, self._unigram_values,
            self._offsets, self._ends,
        )

    def check_intact(self) -> None:
        if tuple(tensor._version for tensor in self._tensors()) != self._versions:
            raise RuntimeError("Mean-Slot vLLM snapshot tensors were mutated after construction")

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(self._identity_json)

    @property
    def layout(self) -> PLELayout:
        return coerce_ple_layout(json.loads(self._layout_json))

    @property
    def native_row_count(self) -> int:
        return int(self._native_rows.numel())

    @property
    def unigram_row_count(self) -> int:
        return int(self._unigram_rows.numel())

    @property
    def device(self) -> torch.device:
        return self._native_rows.device

    @classmethod
    def from_tensors(
        cls,
        *,
        native_rows: Tensor,
        native_values: Tensor,
        unigram_rows: Tensor,
        unigram_values: Tensor,
        layout: PLELayout | Mapping[str, Any],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        identity: Mapping[str, Any] | None = None,
        source_kind: str = "tensors",
        file_sha256: str | None = None,
        owner_id: int = 0,
        device: torch.device | str | None = None,
    ) -> FrozenMeanSlotVLLMSnapshot:
        _check_owner(owner_id)
        _check_vocab_size(vocab_size)
        native_layout = coerce_ple_layout(layout)
        metadata = _normalize_identity(identity)
        _require(
            isinstance(native_rows, Tensor) and native_rows.dtype in (torch.int32, torch.int64)
            and isinstance(unigram_rows, Tensor) and unigram_rows.dtype in (torch.int32, torch.int64),
            "snapshot row IDs must be integer tensors",
        )
        _require(
            isinstance(native_values, Tensor) and native_values.is_floating_point()
            and isinstance(unigram_values, Tensor) and unigram_values.is_floating_point(),
            "snapshot residual values must be floating-point tensors",
        )
        target = _check_device(native_rows.device if device is None else device)
        with torch.inference_mode(False), torch.no_grad():
            n_rows = native_rows.detach().to(device=target, dtype=torch.int64, copy=True).contiguous()
            n_vals = native_values.detach().to(device=target, dtype=torch.float32, copy=True).contiguous()
            u_rows = unigram_rows.detach().to(device=target, dtype=torch.int64, copy=True).contiguous()
            u_vals = unigram_values.detach().to(device=target, dtype=torch.float32, copy=True).contiguous()
            offsets = torch.tensor(native_layout.head_offsets, dtype=torch.int64, device=target)[None, :]
            ends = offsets + torch.tensor(native_layout.head_vocab_sizes, dtype=torch.int64, device=target)[None, :]
        _validate_bank_tensors(
            n_rows, n_vals,
            width=NATIVE_ROW_WIDTH, min_id=1, max_id_inclusive=native_layout.row_capacity,
            bank_name="native",
        )
        _validate_bank_tensors(
            u_rows, u_vals,
            width=UNIGRAM_ROW_WIDTH, min_id=0, max_id_inclusive=vocab_size - 1,
            bank_name="unigram",
        )
        content_sha = snapshot_content_sha256(
            native_layout, vocab_size, n_rows, n_vals, u_rows, u_vals,
        )
        return cls(
            n_rows, n_vals, u_rows, u_vals, offsets, ends,
            _canonical_json(metadata), _canonical_json(layout_to_dict(native_layout)),
            vocab_size=vocab_size, content_sha256=content_sha,
            file_sha256=file_sha256, source_kind=source_kind, owner_id=owner_id,
        )

    @classmethod
    def empty(
        cls,
        *,
        layout: PLELayout | Mapping[str, Any],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        identity: Mapping[str, Any] | None = None,
        device: torch.device | str = "cpu",
    ) -> FrozenMeanSlotVLLMSnapshot:
        target = _check_device(device)
        with torch.inference_mode(False), torch.no_grad():
            empty_ids = torch.empty(0, dtype=torch.int64, device=target)
            empty_nat = torch.empty((0, NATIVE_ROW_WIDTH), dtype=torch.float32, device=target)
            empty_uni = torch.empty((0, UNIGRAM_ROW_WIDTH), dtype=torch.float32, device=target)
        return cls.from_tensors(
            native_rows=empty_ids, native_values=empty_nat,
            unigram_rows=empty_ids, unigram_values=empty_uni,
            layout=layout, vocab_size=vocab_size,
            identity=identity or {"kind": "empty"},
            source_kind="empty", device=target,
        )

    @classmethod
    def from_read_view(
        cls,
        view: OnlineReadView,
        *,
        layout: PLELayout | Mapping[str, Any],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        source_owner_id: int | None = None,
        identity: Mapping[str, Any] | None = None,
        source_kind: str = "read_view",
        device: torch.device | str | None = None,
        drop_zero_rows: bool = True,
    ) -> FrozenMeanSlotVLLMSnapshot:
        _require(isinstance(view, OnlineReadView), "expected an OnlineReadView")
        present = (
            set(view.native_rows.owner_ids.detach().cpu().tolist())
            | set(view.unigram_rows.owner_ids.detach().cpu().tolist())
        )
        resolved_owner = _resolve_source_owner_id(source_owner_id, present)
        native_layout = coerce_ple_layout(layout)
        _check_vocab_size(vocab_size)
        target = _check_device(view.native_rows.device if device is None else device)
        n_rows, n_vals = _extract_effective_bank(
            view.native_rows, view.native_masks,
            source_owner_id=resolved_owner, width=NATIVE_ROW_WIDTH,
            min_id=1, max_id_inclusive=native_layout.row_capacity,
            bank_name="native", target_device=target, drop_zero_rows=drop_zero_rows,
        )
        u_rows, u_vals = _extract_effective_bank(
            view.unigram_rows, view.unigram_masks,
            source_owner_id=resolved_owner, width=UNIGRAM_ROW_WIDTH,
            min_id=0, max_id_inclusive=vocab_size - 1,
            bank_name="unigram", target_device=target, drop_zero_rows=drop_zero_rows,
        )
        return cls.from_tensors(
            native_rows=n_rows, native_values=n_vals,
            unigram_rows=u_rows, unigram_values=u_vals,
            layout=native_layout, vocab_size=vocab_size,
            identity=identity, source_kind=source_kind, device=target,
        )

    @classmethod
    def from_online_memory(
        cls,
        memory: OnlineMemory,
        *,
        layout: PLELayout | Mapping[str, Any],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        source_owner_id: int | None = None,
        identity: Mapping[str, Any] | None = None,
        source_kind: str = "online_memory",
        device: torch.device | str | None = None,
        drop_zero_rows: bool = True,
    ) -> FrozenMeanSlotVLLMSnapshot:
        _require(isinstance(memory, OnlineMemory), "expected an OnlineMemory")
        present = (
            {owner for owner, _ in memory.controllers}
            | set(memory.native.rows.owner_ids.detach().cpu().tolist())
            | set(memory.unigram.rows.owner_ids.detach().cpu().tolist())
        )
        resolved_owner = _resolve_source_owner_id(source_owner_id, present)
        cap = memory.policy.state_caps.native
        if cap.mode == "native_relative" and len(memory.native.rows) > 0:
            delta_norms = torch.linalg.vector_norm(memory.native.rows.delta.double(), dim=-1)
            base_norms = torch.linalg.vector_norm(memory.native.rows.base_rows.double(), dim=-1)
            bound = float(cap.limit) * base_norms + 1e-5
            _require(bool((delta_norms <= bound).all()),
                     "native residual exceeds declared native_state_cap radius")
        return cls.from_read_view(
            memory.reader_view(),
            layout=layout, vocab_size=vocab_size,
            source_owner_id=resolved_owner, identity=identity,
            source_kind=source_kind, device=device, drop_zero_rows=drop_zero_rows,
        )

    def to(self, device: torch.device | str) -> FrozenMeanSlotVLLMSnapshot:
        self.check_intact()
        target = _check_device(device)
        if target == self.device:
            return self
        with torch.inference_mode(False), torch.no_grad():
            copied = tuple(tensor.to(device=target, copy=True) for tensor in self._tensors())
        return FrozenMeanSlotVLLMSnapshot(
            *copied,
            self._identity_json,
            self._layout_json,
            vocab_size=self.vocab_size,
            content_sha256=self.content_sha256,
            file_sha256=self.file_sha256,
            source_kind=self.source_kind,
            owner_id=self.owner_id,
        )

    def export_tensors(self) -> dict[str, Tensor]:
        """Return detached clones for collective TP broadcast or serialization."""
        self.check_intact()
        with torch.inference_mode(False), torch.no_grad():
            return {
                "native_rows": self._native_rows.detach().clone(),
                "native_values": self._native_values.detach().clone(),
                "unigram_rows": self._unigram_rows.detach().clone(),
                "unigram_values": self._unigram_values.detach().clone(),
            }

    def lookup_native(
        self,
        native_ids: Tensor,
        *,
        owner_id: int = 0,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Read FP32 [tokens, 2560] from 0-based native global IDs [tokens, 16]."""
        _check_owner(owner_id)
        self.check_intact()
        _require(
            isinstance(native_ids, Tensor) and native_ids.layout == torch.strided
            and native_ids.dtype in (torch.int32, torch.int64)
            and native_ids.ndim == 2 and native_ids.shape[1] == 16,
            "native_ids must be strided int32/int64 [tokens, 16]",
        )
        _require(native_ids.device == self.device,
                 "native_ids and snapshot must reside on the same device")
        tokens = native_ids.shape[0]
        if valid_mask is not None:
            _require(
                isinstance(valid_mask, Tensor) and valid_mask.layout == torch.strided
                and valid_mask.dtype == torch.bool and valid_mask.shape == (tokens,)
                and valid_mask.device == self.device,
                "valid_mask must be strided bool [tokens] on the snapshot device",
            )
        if tokens == 0:
            return self._native_values.new_zeros((0, 16 * NATIVE_ROW_WIDTH))
        valid_entries = (native_ids >= self._offsets) & (native_ids < self._ends)
        if valid_mask is not None:
            valid_entries = (~valid_mask[:, None]) | valid_entries
        in_range = valid_entries.all()
        msg = "native ID lies outside its checkpoint-defined PLE head region"
        if self.device.type == "cuda":
            torch._assert_async(in_range, msg)
        elif not bool(in_range):
            raise ValueError(msg)
        with torch.no_grad():
            if not self.native_row_count:
                return self._native_values.new_zeros((tokens, 16 * NATIVE_ROW_WIDTH))
            queried_ids = native_ids.to(dtype=torch.int64)
            if valid_mask is not None:
                queried_ids = torch.where(valid_mask[:, None], queried_ids, self._offsets)
            physical = queried_ids.reshape(-1) + 1
            positions = torch.searchsorted(self._native_rows, physical)
            safe = positions.clamp_max(self.native_row_count - 1)
            hit = (positions < self.native_row_count) & (self._native_rows[safe] == physical)
            out = torch.where(hit[:, None], self._native_values[safe], 0.0).reshape(tokens, 16 * NATIVE_ROW_WIDTH)
            if valid_mask is not None:
                out = torch.where(valid_mask[:, None], out, 0.0)
            return out

    def lookup_unigram(
        self,
        input_ids: Tensor,
        *,
        owner_id: int = 0,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Read FP32 [tokens, 2560] from token IDs [tokens]."""
        _check_owner(owner_id)
        self.check_intact()
        _require(
            isinstance(input_ids, Tensor) and input_ids.layout == torch.strided
            and input_ids.dtype in (torch.int32, torch.int64) and input_ids.ndim == 1,
            "input_ids must be strided int32/int64 [tokens]",
        )
        _require(input_ids.device == self.device,
                 "input_ids and snapshot must reside on the same device")
        tokens = input_ids.shape[0]
        if valid_mask is not None:
            _require(
                isinstance(valid_mask, Tensor) and valid_mask.layout == torch.strided
                and valid_mask.dtype == torch.bool and valid_mask.shape == (tokens,)
                and valid_mask.device == self.device,
                "valid_mask must be strided bool [tokens] on the snapshot device",
            )
        if tokens == 0:
            return self._unigram_values.new_zeros((0, UNIGRAM_ROW_WIDTH))
        valid_entries = (input_ids >= 0) & (input_ids < self.vocab_size)
        if valid_mask is not None:
            valid_entries = (~valid_mask) | valid_entries
        in_range = valid_entries.all()
        msg = "token ID lies outside the bound vocabulary range"
        if self.device.type == "cuda":
            torch._assert_async(in_range, msg)
        elif not bool(in_range):
            raise ValueError(msg)
        with torch.no_grad():
            if not self.unigram_row_count:
                return self._unigram_values.new_zeros((tokens, UNIGRAM_ROW_WIDTH))
            queries = input_ids.to(dtype=torch.int64)
            if valid_mask is not None:
                queries = torch.where(valid_mask, queries, 0)
            positions = torch.searchsorted(self._unigram_rows, queries)
            safe = positions.clamp_max(self.unigram_row_count - 1)
            hit = (positions < self.unigram_row_count) & (self._unigram_rows[safe] == queries)
            out = torch.where(hit[:, None], self._unigram_values[safe], 0.0)
            if valid_mask is not None:
                out = torch.where(valid_mask[:, None], out, 0.0)
            return out


def save_vllm_snapshot(
    path: str | Path,
    *,
    snapshot: FrozenMeanSlotVLLMSnapshot | None = None,
    memory: OnlineMemory | None = None,
    view: OnlineReadView | None = None,
    layout: PLELayout | Mapping[str, Any] | None = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    source_owner_id: int | None = None,
    identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write an immutable two-bank snapshot and return its SHA256 receipt."""
    provided = sum(item is not None for item in (snapshot, memory, view))
    _require(provided == 1, "supply exactly one of snapshot, memory, or view")
    if snapshot is None:
        _require(layout is not None, "layout is required when exporting memory or view")
        if memory is not None:
            snapshot = FrozenMeanSlotVLLMSnapshot.from_online_memory(
                memory, layout=layout, vocab_size=vocab_size,
                source_owner_id=source_owner_id, identity=identity, device="cpu",
            )
        else:
            snapshot = FrozenMeanSlotVLLMSnapshot.from_read_view(
                view, layout=layout, vocab_size=vocab_size,
                source_owner_id=source_owner_id, identity=identity, device="cpu",
            )
    else:
        _require(isinstance(snapshot, FrozenMeanSlotVLLMSnapshot),
                 "snapshot must be a FrozenMeanSlotVLLMSnapshot")
        snapshot = snapshot.to("cpu")
    tensors = snapshot.export_tensors()
    payload = {
        "format": SNAPSHOT_FORMAT,
        "schema": SNAPSHOT_SCHEMA,
        "identity": snapshot.identity,
        "layout": layout_to_dict(snapshot.layout),
        "vocab_size": snapshot.vocab_size,
        "owner_id": snapshot.owner_id,
        "row_format": "native_physical_plus_one_and_unigram_token_id",
        "masks_materialized": True,
        "source_kind": snapshot.source_kind,
        "content_sha256": snapshot.content_sha256,
        **tensors,
    }
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix="." + target.name + "-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _file_sha256(tmp_path)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "path": str(target),
        "sha256": digest,
        "snapshot_sha256": digest,
        "content_sha256": snapshot.content_sha256,
        "schema": SNAPSHOT_SCHEMA,
        "native_rows": snapshot.native_row_count,
        "unigram_rows": snapshot.unigram_row_count,
        "vocab_size": snapshot.vocab_size,
        "owner_id": snapshot.owner_id,
    }


def load_vllm_snapshot(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_identity: Mapping[str, Any] | None = None,
    expected_layout: PLELayout | Mapping[str, Any] | None = None,
    expected_vocab_size: int | None = None,
    expected_owner_id: int = 0,
    device: torch.device | str = "cpu",
) -> FrozenMeanSlotVLLMSnapshot:
    """Validate file SHA256, layout, and row invariants before constructing a snapshot."""
    _check_owner(expected_owner_id)
    target_device = _check_device(device)
    source = Path(path)
    _require(source.is_file() and not source.is_symlink(),
             "snapshot path must be an existing regular file")
    with source.open("rb") as stream:
        raw_bytes = stream.read()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        _require(actual_sha == _check_sha256(expected_sha256),
                 "snapshot file SHA256 differs from expected_sha256")
    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    _require(isinstance(payload, dict) and set(payload) == _PAYLOAD_FIELDS,
             "snapshot payload fields differ from the two-bank schema")
    _require(payload["format"] == SNAPSHOT_FORMAT and type(payload["schema"]) is int
             and payload["schema"] == SNAPSHOT_SCHEMA,
             "unsupported two-bank vLLM snapshot format or schema")
    _require(payload["owner_id"] == expected_owner_id
             and payload["row_format"] == "native_physical_plus_one_and_unigram_token_id"
             and payload["masks_materialized"] is True
             and isinstance(payload["source_kind"], str) and bool(payload["source_kind"]),
             "snapshot metadata invariants failed")
    layout = coerce_ple_layout(payload["layout"])
    if expected_layout is not None:
        _require(layout == coerce_ple_layout(expected_layout),
                 "snapshot PLELayout differs from expected_layout")
    vocab_size = _check_vocab_size(payload["vocab_size"])
    if expected_vocab_size is not None:
        _require(vocab_size == _check_vocab_size(expected_vocab_size),
                 "snapshot vocab_size differs from expected_vocab_size")
    identity = _normalize_identity(payload["identity"])
    if expected_identity is not None:
        _require(identity == _normalize_identity(expected_identity),
                 "snapshot identity differs from expected_identity")
    loaded = FrozenMeanSlotVLLMSnapshot.from_tensors(
        native_rows=payload["native_rows"],
        native_values=payload["native_values"],
        unigram_rows=payload["unigram_rows"],
        unigram_values=payload["unigram_values"],
        layout=layout,
        vocab_size=vocab_size,
        identity=identity,
        source_kind=payload["source_kind"],
        file_sha256=actual_sha,
        owner_id=expected_owner_id,
        device=target_device,
    )
    _require(loaded.content_sha256 == _check_sha256(payload["content_sha256"], "content_sha256"),
             "snapshot content_sha256 does not match its loaded tensors")
    return loaded

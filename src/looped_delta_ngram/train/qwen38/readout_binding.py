"""Scoped V7.5 occurrence routing and V8 main-card reads at the native Qwen3.8 PLE.

The old native lookup remains responsible for physical addresses, effective T0
and capture validation. Its static patch is replaced, at the same boundary,
by a contextual read of the two-bank snapshot. All online mutation stays in
the writer. This module neither owns the frozen model nor registers its tables.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import copy

import torch
from torch import Tensor

from .fusion import ScopedUnigramFusion, UnigramResidualFusion
from .expert_code import (EXPERT_QUERY_FALLBACK, EXPERT_SOURCE_READ, ExpertCodeIndex, expert_contextual_read,
                          project_native_fallback, select_expert_rows, validate_codes)
from .expert_storage import take_code_rows
from .online import _read_mask
from .read_precision import make_contextual_precision
from .retrieval import V75NullReadout
from .routing_diagnostics import read_contribution_norms


@dataclass(frozen=True, slots=True)
class ExpertReadEvent:
    """One address eligible to read memory; a missing selected row contributes zero."""

    phase: str
    bank: str
    owner_id: int
    batch_index: int
    token_position: int
    token_id: int
    native_head: int | None
    receiver_row: int
    selected_row: int | None
    outcome: str   # exact | borrowed | miss


_expert_trace = ContextVar("qwen38_v8_validation_expert_trace", default=None)


def _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers, selected=None):
    """Stream scalar identities in bounded transfers without retaining a device tensor or a graph."""
    phase = "source" if frame.labels is None else "query"
    ids = frame.input_ids
    for start in range(0, len(receivers), 4096):
        stop = min(start + 4096, len(receivers))
        addresses = torch.arange(start, stop, device=ids.device)
        tokens = token_indices[addresses // heads]
        receivers_chunk = receivers[start:stop]
        chosen = torch.full_like(receivers_chunk, -1) if selected is None else selected[start:stop]
        packet = torch.stack((tokens, ids.flatten()[tokens], addresses % heads, receivers_chunk, chosen), dim=1)
        for token, token_id, head, receiver, row in packet.tolist():
            batch, position = divmod(token, ids.shape[1])
            selected_row = row if row >= 0 else None
            outcome = "miss" if selected_row is None else ("exact" if row == receiver else "borrowed")
            observer(ExpertReadEvent(phase, bank_name, frame.owner_id, batch, position, token_id,
                                     head if bank_name == "native" else None, receiver, selected_row, outcome))


class ScopedV8CleanReadout(ScopedUnigramFusion):
    """Read a single masked value per physical address on source and query forwards."""

    readout_mode = "v8_clean"

    def __init__(self, adapter, ple_module, *, fusion):
        if getattr(adapter, "ple_layer", None) is not ple_module:
            raise ValueError("readout and native adapter must bind the same PLE")
        super().__init__(ple_module, fusion)
        self.adapter = adapter
        self.precision = make_contextual_precision(adapter)
        self._precision_identity = self.precision.identity()
        self._precision_identity["delta_selection"] = "source and query both read current mask times main-card delta"
        self._precision_identity["native_adapter"] = "T0 and physical addresses only (evidence mode, state=None)"
        self._bound = ContextVar("qwen38_v8_clean_read_snapshot", default=None)

    def contract(self):
        return {"schema": "qwen38_v8_clean_scoped_readout_v1", "readout": self.readout_mode,
                "source_and_query": "each frame reads the exact main-card address first, using its address mask",
                "source_read": EXPERT_SOURCE_READ,
                "native_read": "receiver T0 plus the masked main-card delta, projected against receiver T0 on fallback",
                "unigram_read": "current mask times zero-base main-card value",
                "expert_fallback": EXPERT_QUERY_FALLBACK,
                "fusion": self.fusion.contract(), "native_precision": copy.deepcopy(self._precision_identity),
                "recompute": "unsupported"}

    @contextmanager
    def observe_expert_reads(self, observer):
        """Call observer(ExpertReadEvent) for each addressed read in expert-enabled queries.

        Filter by bank as needed. The exact-miss denominator consists
        of 'borrowed' plus 'miss'. Compare borrowed selected rows to independent
        support labels. The scope never collects events itself.
        """
        if not callable(observer):
            raise TypeError("expert read observer must be callable")
        token = _expert_trace.set((self, observer))
        try:
            yield
        finally:
            _expert_trace.reset(token)

    @contextmanager
    def bind(self, frame, view, *, expert_index=None, expert_codes=None, native_state_cap=None):
        if self._bound.get() is not None or self._running:
            raise RuntimeError("nested V8 clean readout snapshots are unsupported")
        if view.native_retrieval is not None or view.unigram_retrieval is not None:
            raise ValueError("V8 clean reads require a main-card-only snapshot")
        row_ids = view.native_rows.row_ids
        if bool(((row_ids < 1) | (row_ids > self.adapter.layout.row_capacity)).any()):
            raise ValueError("native bank rows must be physical IDs in [1,row_capacity]; zero is padding")
        if (expert_index is None) != (expert_codes is None):
            raise ValueError("expert reads need both frozen index and query codes")
        if expert_index is not None:
            if frame.labels is None:
                raise ValueError("V8 clean expert fallback is query-only")
            if not isinstance(expert_index, ExpertCodeIndex):
                raise TypeError("expert reads require an explicit index")
            expert_index.check_memory(view)
            validate_codes(expert_codes, expert_index.config, shape=frame.input_ids.shape, device=frame.input_ids.device)
        token = self._bound.set((frame, view, expert_index, expert_codes, native_state_cap))
        try:
            yield
        finally:
            self._bound.reset(token)

    def run(self, model_call, *, unigram: Tensor, valid_mask: Tensor):
        bound = self._bound.get()
        if bound is None or self._running or not callable(model_call):
            raise RuntimeError("V8 clean forward requires one bound read snapshot")
        frame, view, expert_index, expert_codes, native_state_cap = bound
        ids = frame.input_ids
        if (valid_mask.shape != ids.shape or valid_mask.dtype != torch.bool
                or not torch.equal(valid_mask, frame.address_mask)):
            raise ValueError("read mask differs from the bound source/query frame")
        if unigram.shape != (*ids.shape, 2560) or unigram.device != ids.device:
            raise ValueError("unigram placeholder and native frame differ")
        # Exclude template positions before looking up either bank (token 0 is
        # a legitimate unigram). Apply each donor/receiver row's budget mask once.
        token_indices = valid_mask.flatten().nonzero().flatten()
        token_codes = (None if expert_codes is None else
                       take_code_rows(expert_codes.flatten(0, 1), token_indices, dtype=expert_codes.dtype))
        trace = None if expert_index is None else _expert_trace.get()
        observer = trace[1] if trace is not None and trace[0] is self else None

        def main_card(bank_name, physical, base=None):
            bank, masks = getattr(view, bank_name + "_rows"), getattr(view, bank_name + "_masks")
            heads = physical.shape[-1]
            dense = bank.delta.new_zeros((ids.numel(), heads * bank.width))
            if not len(bank) and observer is None:
                return dense.reshape(*ids.shape, heads * bank.width)
            receivers = physical.reshape(-1, heads)[token_indices].flatten()
            if not len(bank):
                _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers)
                return dense.reshape(*ids.shape, heads * bank.width)
            rows = receivers
            owners = torch.full_like(rows, frame.owner_id)
            if expert_index is not None:
                eligible = None
                if expert_index.config.only_after_exact_hit:
                    # Each head's previous token in this sequence, before any borrowing.
                    hit = bank._positions(bank._queries(owners, rows)) >= 0
                    exact = valid_mask.new_zeros((*ids.shape, heads))
                    exact.flatten(0, 1)[token_indices] = hit.reshape(-1, heads)
                    previous = torch.zeros_like(exact)
                    previous[:, 1:] = exact[:, :-1]
                    eligible = previous.flatten(0, 1)[token_indices].flatten()
                codes = token_codes[:, None].expand(-1, heads, -1, -1).flatten(0, 1)
                rows, fallback = select_expert_rows(expert_index, bank_name, view, owners, rows, codes,
                                                    layout=self.adapter.layout, eligible=eligible)
            positions = bank._positions(bank._queries(owners, rows))
            if observer is not None:
                _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers,
                                   selected=torch.where(positions >= 0, rows, -1))
            at = positions.clamp_min(0)
            values = torch.where((positions >= 0)[:, None], masks[at, None] * bank.delta[at], 0.)
            if expert_index is not None and bank_name == "native":
                receiver_base = base.detach().reshape(ids.numel(), heads, bank.width)[token_indices].flatten(0, 1)
                values = project_native_fallback(values, fallback, receiver_base, native_state_cap)
            dense = dense.index_copy(0, token_indices, values.reshape(-1, heads * bank.width))
            return dense.reshape(*ids.shape, heads * bank.width)

        def native_delta(native_ids, base):
            read = self.adapter._current()
            if (self._bound.get() is not bound or not torch.equal(read.valid_mask, valid_mask)
                    or not torch.equal(read.input_ids, ids)):
                raise RuntimeError("native lookup does not match the bound V8 frame")
            return main_card("native", read.capture.physical_rows, base)

        values = main_card("unigram", ids[..., None])
        # A base-only adapter has no packed state on which to check the output gradient.
        require_native_grad = (torch.is_grad_enabled() and len(view.native_rows) > 0
                               and (view.native_rows.delta.requires_grad or view.native_masks.requires_grad))
        try:
            self.precision.delta_provider = native_delta
            with self.precision:
                return super().run(model_call, unigram=values, valid_mask=valid_mask,
                                   require_native_grad=require_native_grad)
        finally:
            self.precision.delta_provider = None


class ScopedV75Readout:
    """Use unchanged source mixed reads and gamma-free mixed/old/new/null queries.

    Qwen3.8 presents four 2560-dimensional residual streams before its PLE.
    ``mean_streams`` is the declared model-specific query representation. It
    preserves gradient through the current hidden state, as V7.5 does. Native
    row patches are read before the frozen PLE projections; the zero-base
    unigram contribution is added by the separately declared fusion module.
    """

    def __init__(self, adapter, ple_module, *, native_gate, unigram_gate,
                 fusion: UnigramResidualFusion, query_hidden="mean_streams"):
        if query_hidden != "mean_streams":
            raise ValueError("select the explicit mean_streams Qwen3.8 query representation")
        if getattr(adapter, "ple_layer", None) is not ple_module:
            raise ValueError("readout and native adapter must bind the same PLE")
        if not isinstance(fusion, UnigramResidualFusion):
            raise TypeError("unigram fusion must be explicit")
        for gate in (native_gate, unigram_gate):
            if not isinstance(gate, V75NullReadout) or gate.code_dim != 64:
                raise ValueError("the main native readout requires gamma-free null routing with code dimension 64")
        self.adapter, self.ple_module = adapter, ple_module
        self.native_gate, self.unigram_gate, self.fusion = native_gate, unigram_gate, fusion
        self.query_hidden = query_hidden
        self.precision = make_contextual_precision(adapter)
        self._precision_identity = self.precision.identity()
        self._bound = ContextVar("qwen38_v75_read_snapshot", default=None)
        self._running = False

    def contract(self):
        return {"schema": "qwen38_v75_scoped_readout_v3", "slots": 2, "code_dim": 64,
                "query_hidden": "mean of four pre-PLE streams; no detach",
                "native_read": "T0 + current_m * selected_delta",
                "unigram_read": "current_m * selected_zero_base_value",
                "candidates": ["mixed", "old", "new", "null"],
                "gamma": "absent",
                "null": "exact zero value; per-bank learnable scalar b_null=-1; no code or projection",
                "source_read": "current_m * mixed_delta; no slot routing or gamma, matching V7.5",
                "fusion": self.fusion.contract(), "native_precision": copy.deepcopy(self._precision_identity),
                "recompute": "unsupported"}

    @contextmanager
    def bind(self, frame, view, *, expert_index=None, expert_codes=None, native_state_cap=None):
        if self._bound.get() is not None or self._running:
            raise RuntimeError("nested V7.5 readout snapshots are unsupported")
        if (getattr(view, "native_retrieval", None) is None
                or getattr(view, "unigram_retrieval", None) is None):
            raise ValueError("V7.5 reads require both occurrence/code snapshots")
        if (expert_index is None) != (expert_codes is None):
            raise ValueError("expert reads need both frozen index and query codes")
        if expert_index is not None:
            if not isinstance(expert_index, ExpertCodeIndex) or frame.labels is None:
                raise ValueError("expert fallback is query-only and requires an explicit index")
            expert_index.check_memory(view)
            validate_codes(expert_codes, expert_index.config, shape=frame.input_ids.shape, device=frame.input_ids.device)
        token = self._bound.set((frame, view, expert_index, expert_codes, native_state_cap))
        try:
            yield
        finally:
            self._bound.reset(token)

    def run(self, model_call, *, unigram: Tensor, valid_mask: Tensor):
        bound = self._bound.get()
        if bound is None:
            raise RuntimeError("V7.5 model forward must bind its immutable read snapshot")
        if self._running or not callable(model_call):
            raise RuntimeError("nested or invalid V7.5 model forward")
        frame, view, expert_index, expert_codes, native_state_cap = bound
        ids = frame.input_ids
        if not torch.equal(valid_mask, frame.address_mask):
            raise ValueError("read mask differs from the bound source/query frame")
        if unigram.shape != (*ids.shape, 2560) or unigram.device != ids.device:
            raise ValueError("unigram placeholder and native frame differ")
        owners = torch.full_like(ids, frame.owner_id)
        captured = {}

        def contextual(bank, row_ids, query, *, base=None):
            shape = row_ids.shape
            query_owners = owners if bank == "unigram" else owners[..., None].expand_as(row_ids)
            gate = self.unigram_gate if bank == "unigram" else self.native_gate
            observer = getattr(frame, "routing_observer", None)
            read_details = {}
            if observer is not None:
                original_gate = gate
                observed_mask = (valid_mask if bank == "unigram" else
                                 valid_mask[..., None].expand_as(row_ids)).flatten()
                def gate(values, codes, hidden, hits, available):
                    result, details = original_gate(values, codes, hidden, hits, available, return_details=True)
                    read_details.update(details)
                    return result
            selected_rows = row_ids.flatten()
            if expert_index is None:
                result = view.contextual_read(bank, query_owners.flatten(), selected_rows, query.reshape(-1, 2560), gate)
            else:
                eligible = valid_mask if bank == "unigram" else valid_mask[..., None].expand_as(row_ids)
                if expert_index.config.only_after_exact_hit:
                    rows = getattr(view, bank + "_rows")
                    exact = (rows._positions(rows._queries(query_owners.flatten(), selected_rows)) >= 0).reshape(shape)
                    # Previous token in the same bank/head, never previous flattened head.
                    previous = torch.zeros_like(exact)
                    previous[:, 1:] = exact[:, :-1] & eligible[:, :-1]
                    eligible = eligible & previous
                codes = (expert_codes if bank == "unigram" else
                         expert_codes[:, :, None].expand(*shape, *expert_codes.shape[-2:]))
                expert_result = expert_contextual_read(expert_index, bank, view, query_owners.flatten(), selected_rows,
                    query.reshape(-1, 2560), gate, codes.reshape(-1, *expert_codes.shape[-2:]),
                    layout=self.adapter.layout, eligible=eligible.flatten(), receiver_base=base,
                    native_state_cap=native_state_cap, return_selected_rows=observer is not None)
                if observer is None:
                    result = expert_result
                else:
                    result, selected_rows = expert_result
            if observer is not None:
                # Capture the actual injected residual, including expert donor
                # selection and the native receiver cap. Its row mask is already
                # applied exactly once; no projection/fusion has run here.
                counts = getattr(view, bank + "_retrieval").write_counts(query_owners.flatten(), selected_rows)
                observer(bank, read_details["null_selected"], read_details["hits"], observed_mask,
                    selected=read_details["selected"], counts=counts,
                    contribution=read_contribution_norms(result))
            return result

        def before_ple(module, args, kwargs):
            if self._bound.get() is not bound:
                return
            hidden = args[0] if args else kwargs.get("hidden_states")
            expected = (ids.shape[1], ids.shape[0], 4 * 2560)
            if (not isinstance(hidden, Tensor) or hidden.shape != expected
                    or hidden.device != ids.device or "hidden" in captured):
                raise ValueError("PLE query must be one complete [T,B,4*2560] hidden state")
            query = hidden.transpose(0, 1).reshape(*ids.shape, 4, 2560).float().mean(-2)
            captured["hidden"] = query
            result = (view.read_unigram(owners.flatten(), ids.flatten()) if frame.labels is None else
                      contextual("unigram", ids, query))
            captured["unigram"] = torch.where(valid_mask[..., None],
                result.reshape(*ids.shape, 2560), torch.zeros_like(query))

        def selected_native_delta(native_ids, base):
            if "hidden" not in captured or "native" in captured:
                raise RuntimeError("native read did not follow its unique PLE hidden capture")
            if frame.labels is None:
                physical = self.adapter.layout.physical_rows(native_ids, valid_mask)
                row_owners = owners[..., None].expand_as(physical).flatten()
                rows = physical.flatten()
                bank = view.native_rows
                delta = bank.lookup(row_owners, rows).delta
                delta = delta * _read_mask(bank, view.native_masks, row_owners, rows)[:, None]
                delta = delta.reshape(*ids.shape, 16, 160)
                captured["native"] = True
            else:
                physical = self.adapter.layout.physical_rows(native_ids, valid_mask)
                query = captured["hidden"][:, :, None, :].expand(*ids.shape, 16, 2560)
                delta = contextual("native", physical, query, base=base.detach().float().reshape(-1, 160))
                delta = delta.reshape(*ids.shape, 16, 160)
            delta = torch.where(valid_mask[..., None, None], delta, torch.zeros_like(delta))
            captured["native"] = True
            return delta.flatten(-2)

        def after_ple(module, args, kwargs, output):
            if self._bound.get() is not bound:
                return None
            if "unigram" not in captured or not captured.get("native") or captured.get("finished"):
                raise RuntimeError("incomplete or repeated contextual PLE read")
            captured["finished"] = True
            return self.fusion(output, captured["unigram"], valid_mask)

        handles = []
        self._running = True
        try:
            self.precision.delta_provider = selected_native_delta
            handles.append(self.ple_module.register_forward_pre_hook(before_ple, with_kwargs=True))
            handles.append(self.ple_module.register_forward_hook(after_ple, with_kwargs=True))
            with self.precision:
                result = model_call()
            if not captured.get("finished"):
                raise RuntimeError("model forward did not complete its contextual PLE read")
            return result
        finally:
            for handle in handles:
                handle.remove()
            self.precision.delta_provider = None
            self._running = False
            captured.clear()

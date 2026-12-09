"""Scoped Mean-Slot occurrence routing and Mean-Slot main-card reads at the native Qwen3.8 PLE.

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
from .fusion import ScopedUnigramFusion
from .expert_code import EXPERT_QUERY_FALLBACK, EXPERT_SOURCE_READ, ExpertCodeIndex, project_native_fallback, select_expert_rows, validate_codes
from .expert_storage import take_code_rows
from .read_precision import make_contextual_precision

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
    outcome: str
_expert_trace = ContextVar('qwen38_expert_trace', default=None)

def _frame_lane_owners(frame) -> tuple[int, ...]:
    lane_owners = getattr(frame, 'lane_owners', None)
    if lane_owners is not None:
        return lane_owners
    owners = getattr(frame, 'owner_ids', None)
    if owners is not None:
        return tuple(owners)
    return (frame.owner_id,)


def _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers, selected=None):
    """Stream scalar identities in bounded transfers without retaining a device tensor or a graph."""
    phase = 'query' if frame.labels is not None or getattr(frame, 'inference_only', False) is True else 'source'
    ids = frame.input_ids
    lane_owners = _frame_lane_owners(frame)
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
            outcome = 'miss' if selected_row is None else 'exact' if row == receiver else 'borrowed'
            observer(ExpertReadEvent(phase, bank_name, lane_owners[batch], batch, position, token_id, head if bank_name == 'native' else None, receiver, selected_row, outcome))

class ScopedMeanSlotReadout(ScopedUnigramFusion):
    """Read a single masked value per physical address on source and query forwards."""
    readout_mode = 'mean_slot'

    def __init__(self, adapter, ple_module, *, fusion):
        if getattr(adapter, 'ple_layer', None) is not ple_module:
            raise ValueError('readout and native adapter must bind the same PLE')
        super().__init__(ple_module, fusion)
        self.adapter = adapter
        self.precision = make_contextual_precision(adapter)
        self._precision_identity = self.precision.identity()
        self._precision_identity['delta_selection'] = 'source and query both read current mask times main-card delta'
        self._precision_identity['native_adapter'] = 'T0 and physical addresses only (evidence mode, state=None)'
        self._bound = ContextVar('qwen38_mean_slot_read_snapshot', default=None)

    def contract(self):
        return {'schema': 'qwen38_mean_slot_scoped_readout', 'readout': self.readout_mode, 'source_and_query': 'each frame reads the exact main-card address first, using its address mask', 'source_read': EXPERT_SOURCE_READ, 'native_read': 'receiver T0 plus the masked main-card delta, projected against receiver T0 on fallback', 'unigram_read': 'current mask times zero-base main-card value', 'expert_fallback': EXPERT_QUERY_FALLBACK, 'fusion': self.fusion.contract(), 'native_precision': copy.deepcopy(self._precision_identity), 'recompute': 'unsupported'}

    @contextmanager
    def observe_expert_reads(self, observer):
        """Call observer(ExpertReadEvent) for each addressed read in expert-enabled queries.

        Filter by bank as needed. The exact-miss denominator consists
        of 'borrowed' plus 'miss'. Compare borrowed selected rows to independent
        support labels. The scope never collects events itself.
        """
        if not callable(observer):
            raise TypeError('expert read observer must be callable')
        token = _expert_trace.set((self, observer))
        try:
            yield
        finally:
            _expert_trace.reset(token)

    @contextmanager
    def bind(self, frame, view, *, expert_index=None, expert_codes=None, native_state_cap=None):
        if self._bound.get() is not None or self._running:
            raise RuntimeError('nested Mean-Slot readout snapshots are unsupported')
        row_ids = view.native_rows.row_ids
        if bool(((row_ids < 1) | (row_ids > self.adapter.layout.row_capacity)).any()):
            raise ValueError('native bank rows must be physical IDs in [1,row_capacity]; zero is padding')
        if (expert_index is None) != (expert_codes is None):
            raise ValueError('expert reads need both frozen index and query codes')
        if expert_index is not None:
            if frame.labels is None and getattr(frame, 'inference_only', False) is not True:
                raise ValueError('Mean-Slot expert fallback is query-only')
            if not isinstance(expert_index, ExpertCodeIndex):
                raise TypeError('expert reads require an explicit index')
            expert_index.check_memory(view)
            validate_codes(expert_codes, expert_index.config, shape=frame.input_ids.shape, device=frame.input_ids.device)
        token = self._bound.set((frame, view, expert_index, expert_codes, native_state_cap))
        try:
            yield
        finally:
            self._bound.reset(token)

    def run(self, model_call, *, unigram: Tensor, valid_mask: Tensor):
        bound = self._bound.get()
        if bound is None or self._running or (not callable(model_call)):
            raise RuntimeError('Mean-Slot forward requires one bound read snapshot')
        frame, view, expert_index, expert_codes, native_state_cap = bound
        ids = frame.input_ids
        if valid_mask.shape != ids.shape or valid_mask.dtype != torch.bool or (not torch.equal(valid_mask, frame.address_mask)):
            raise ValueError('read mask differs from the bound source/query frame')
        if unigram.shape != (*ids.shape, 2560) or unigram.device != ids.device:
            raise ValueError('unigram placeholder and native frame differ')
        lane_owners = torch.tensor(_frame_lane_owners(frame), dtype=torch.long, device=ids.device)
        token_indices = valid_mask.flatten().nonzero().flatten()
        token_lanes = torch.div(token_indices, ids.shape[1], rounding_mode='floor')
        token_codes = None if expert_codes is None else take_code_rows(expert_codes.flatten(0, 1), token_indices, dtype=expert_codes.dtype)
        trace = None if expert_index is None else _expert_trace.get()
        observer = trace[1] if trace is not None and trace[0] is self else None

        def main_card(bank_name, physical, base=None):
            bank, masks = (getattr(view, bank_name + '_rows'), getattr(view, bank_name + '_masks'))
            heads = physical.shape[-1]
            dense = bank.delta.new_zeros((ids.numel(), heads * bank.width))
            if not len(bank) and observer is None:
                return dense.reshape(*ids.shape, heads * bank.width)
            receivers = physical.reshape(-1, heads)[token_indices].flatten()
            if not len(bank):
                _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers)
                return dense.reshape(*ids.shape, heads * bank.width)
            rows = receivers
            owners = lane_owners[token_lanes][:, None].expand(-1, heads).reshape(-1)
            if expert_index is not None:
                eligible = None
                if expert_index.config.only_after_exact_hit:
                    hit = bank._positions(bank._queries(owners, rows)) >= 0
                    exact = valid_mask.new_zeros((*ids.shape, heads))
                    exact.flatten(0, 1)[token_indices] = hit.reshape(-1, heads)
                    previous = torch.zeros_like(exact)
                    previous[:, 1:] = exact[:, :-1]
                    eligible = previous.flatten(0, 1)[token_indices].flatten()
                codes = token_codes[:, None].expand(-1, heads, -1, -1).flatten(0, 1)
                rows, fallback = select_expert_rows(expert_index, bank_name, view, owners, rows, codes, layout=self.adapter.layout, eligible=eligible)
            positions = bank._positions(bank._queries(owners, rows))
            if observer is not None:
                _emit_expert_reads(observer, frame, bank_name, heads, token_indices, receivers, selected=torch.where(positions >= 0, rows, -1))
            at = positions.clamp_min(0)
            values = torch.where((positions >= 0)[:, None], masks[at, None] * bank.delta[at], 0.0)
            if expert_index is not None and bank_name == 'native':
                receiver_base = base.detach().reshape(ids.numel(), heads, bank.width)[token_indices].flatten(0, 1)
                values = project_native_fallback(values, fallback, receiver_base, native_state_cap)
            dense = dense.index_copy(0, token_indices, values.reshape(-1, heads * bank.width))
            return dense.reshape(*ids.shape, heads * bank.width)

        def native_delta(native_ids, base):
            read = self.adapter._current()
            if self._bound.get() is not bound or not torch.equal(read.valid_mask, valid_mask) or (not torch.equal(read.input_ids, ids)):
                raise RuntimeError('native lookup does not match the bound Mean-Slot frame')
            return main_card('native', read.capture.physical_rows, base)
        values = main_card('unigram', ids[..., None])
        require_native_grad = torch.is_grad_enabled() and len(view.native_rows) > 0 and (view.native_rows.delta.requires_grad or view.native_masks.requires_grad)
        try:
            self.precision.delta_provider = native_delta
            with self.precision:
                return super().run(model_call, unigram=values, valid_mask=valid_mask, require_native_grad=require_native_grad)
        finally:
            self.precision.delta_provider = None

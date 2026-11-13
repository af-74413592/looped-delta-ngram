"""Scoped V7.5 occurrence routing at the native Qwen3.8 PLE boundary.

The old native lookup remains responsible for physical addresses, effective T0
and capture validation. Its static patch is replaced, at the same boundary,
by a contextual read of the two-bank snapshot. All online mutation stays in
the writer. This module neither owns the frozen model nor registers its tables.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor

from .fusion import UnigramResidualFusion
from .expert_code import ExpertCodeIndex, expert_contextual_read, validate_codes


class ScopedV75Readout:
    """Use V7.5 source mixed reads and K=2/code-64/gamma query reads.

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
            if not callable(gate) or getattr(gate, "code_dim", None) != 64:
                raise ValueError("the V7.5 readout requires a 64-dimensional routing code")
        self.adapter, self.ple_module = adapter, ple_module
        self.native_gate, self.unigram_gate, self.fusion = native_gate, unigram_gate, fusion
        self.query_hidden = query_hidden
        self._bound = ContextVar("qwen38_v75_read_snapshot", default=None)
        self._running = False

    def contract(self):
        return {"schema": "qwen38_v75_scoped_readout_v1", "slots": 2, "code_dim": 64,
                "query_hidden": "mean of four pre-PLE streams; no detach",
                "native_read": "T0 + gamma * current_m * selected_delta",
                "unigram_read": "gamma * current_m * selected_zero_base_value",
                "gamma_code": "mixed code regardless of routed candidate",
                "source_read": "current_m * mixed_delta; no slot routing or gamma, matching V7.5",
                "fusion": self.fusion.contract(), "recompute": "unsupported"}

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
        prior_instance = self.adapter.__dict__.get("_overlay")
        had_instance = "_overlay" in self.adapter.__dict__
        previous_overlay = self.adapter._overlay

        def contextual(bank, row_ids, query, *, base=None):
            shape = row_ids.shape
            query_owners = owners if bank == "unigram" else owners[..., None].expand_as(row_ids)
            gate = self.unigram_gate if bank == "unigram" else self.native_gate
            if expert_index is None:
                return view.contextual_read(bank, query_owners.flatten(), row_ids.flatten(), query.reshape(-1, 2560), gate)
            eligible = valid_mask if bank == "unigram" else valid_mask[..., None].expand_as(row_ids)
            if expert_index.config.only_after_exact_hit:
                rows = getattr(view, bank + "_rows")
                exact = (rows._positions(rows._queries(query_owners.flatten(), row_ids.flatten())) >= 0).reshape(shape)
                # Previous token in the same bank/head, never previous flattened head.
                previous = torch.zeros_like(exact)
                previous[:, 1:] = exact[:, :-1] & eligible[:, :-1]
                eligible = eligible & previous
            codes = (expert_codes if bank == "unigram" else
                     expert_codes[:, :, None].expand(*shape, *expert_codes.shape[-2:]))
            return expert_contextual_read(expert_index, bank, view, query_owners.flatten(), row_ids.flatten(),
                query.reshape(-1, 2560), gate, codes.reshape(-1, *expert_codes.shape[-2:]),
                layout=self.adapter.layout, eligible=eligible.flatten(),
                receiver_base=base, native_state_cap=native_state_cap)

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

        def overlay(native_ids, base):
            # Invoke the existing chain once so native/base/precision observers
            # see their original validation and T0. Its static delta is replaced.
            original = previous_overlay(native_ids, base)
            if "hidden" not in captured or "native" in captured:
                raise RuntimeError("native read did not follow its unique PLE hidden capture")
            if frame.labels is None:
                captured["native"] = True
                return original
            physical = self.adapter.layout.physical_rows(native_ids, valid_mask)
            query = captured["hidden"][:, :, None, :].expand(*ids.shape, 16, 2560)
            delta = contextual("native", physical, query, base=base.detach().float().reshape(-1, 160))
            delta = delta.reshape(*ids.shape, 16, 160)
            delta = torch.where(valid_mask[..., None, None], delta, torch.zeros_like(delta))
            captured["native"] = True
            # Retain the dtype returned by the existing precision wrapper.
            return (base.detach().float().reshape_as(delta) + delta).reshape_as(base).to(original.dtype)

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
            self.adapter._overlay = overlay
            handles.append(self.ple_module.register_forward_pre_hook(before_ple, with_kwargs=True))
            handles.append(self.ple_module.register_forward_hook(after_ple, with_kwargs=True))
            result = model_call()
            if not captured.get("finished"):
                raise RuntimeError("model forward did not complete its contextual PLE read")
            return result
        finally:
            for handle in handles:
                handle.remove()
            displaced = self.adapter.__dict__.get("_overlay") is not overlay
            if not displaced:
                if had_instance:
                    self.adapter._overlay = prior_instance
                else:
                    delattr(self.adapter, "_overlay")
            self._running = False
            captured.clear()
            if displaced:
                raise RuntimeError("native overlay was displaced during the scoped read")

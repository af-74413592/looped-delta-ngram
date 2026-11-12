"""Observe complete native T0 rows without replacing the native PLE reader.

The optional delta-ngram Qwen38NativePLEAdapter calls ``_overlay(ids, base)``
after its native lookup has dequantized and TP-reduced the complete base rows.
This context wraps that boundary, not the embedding's delta-bearing output.
It does not import delta-ngram, load a model, rehash tokens, or change a return
value, gradient, parameter, buffer, or read/write mask.

The context can be inside or outside Qwen38SplitPLEPrecision. Contexts must
close in normal last-in-first-out order. A displaced hook is an error; cleanup
never overwrites another installed hook. This cannot stop another context's
own incorrect out-of-order cleanup from replacing our hook.

CPU boundary tests are not full-model, GPU, or distributed runtime acceptance.
Capturing copies all lookup rows for one invocation and therefore costs memory.
The returned tensors are detached, independent snapshots, read-only by API.
"""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
from torch import Tensor


Result = TypeVar("Result")


@dataclass(frozen=True)
class NativeBaseObservation:
    """Native lane/token/head order, without owner sorting or row deduplication.

    ``base_rows`` is FP32 [B,T,H,D] effective T0, before any online delta.
    ``native_ids`` retain native global IDs (including valid native row zero).
    ``physical_rows`` retain the adapter's namespace (masked zero sentinel).
    ``valid_mask`` permits reading; the explicit ``write_mask`` permits writing
    newly arrived tokens and may be a strict subset, including all false.
    """

    base_rows: Tensor
    native_ids: Tensor
    physical_rows: Tensor
    owner_ids: Tensor
    valid_mask: Tensor
    write_mask: Tensor
    native_dtype: torch.dtype
    lookup_backend: str
    mode: str


@dataclass
class _Request:
    write_mask: Tensor
    pending: NativeBaseObservation | None = None
    native_capture: Any = None
    read: Any = None
    lookups: int = 0


def _tensor(name, value, *, dtype, shape, device) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != dtype or tuple(value.shape) != tuple(shape)
            or value.device != device):
        raise ValueError(f"{name} has an invalid dtype, shape, layout, or device")


class NativeBaseCollector:
    """Reversible observation of the existing adapter's complete native read.

    Example (the original adapter return tuple is preserved)::

        with NativeBaseCollector(adapter) as collector:
            native_return, observation = collector.run_native(
                lambda: adapter.run_native(
                    model_call, input_ids=tokens, valid_mask=read_mask,
                    owner_ids=owners, mode="evidence"),
                write_mask=new_token_mask)
            result, native_capture = native_return

    The delegate must execute and return exactly one complete
    ``adapter.run_native`` call. An overlay observation alone is not success:
    the surrounding PLE/model forward must also finish. Failures clear the
    pending and previous published observation. Calls made directly through
    the adapter while this context is installed pass through without capture.

    One collector supports sequential calls, not concurrent or nested calls.
    Backward/checkpoint replay should use the existing adapter binding rules;
    this utility never detaches or replaces the native output graph.
    """

    _marker = "_looped_qwen38_native_base_collector"

    def __init__(self, adapter) -> None:
        for name in ("_overlay", "_current", "run_native"):
            if not callable(getattr(adapter, name, None)):
                raise TypeError(f"native adapter must expose callable {name}")
        read_context = getattr(adapter, "_read", None)
        if not isinstance(read_context, ContextVar):
            raise TypeError("native adapter must expose its bound read ContextVar")
        layout = getattr(adapter, "layout", None)
        width = getattr(layout, "row_width", None)
        dim = getattr(layout, "input_dim", None)
        if (type(width) is not int or width < 1 or type(dim) is not int
                or dim < width or dim % width
                or not callable(getattr(layout, "physical_rows", None))):
            raise TypeError("native adapter has no complete headed-row layout")
        self.adapter = adapter
        self._width, self._heads = width, dim // width
        self._request: ContextVar[_Request | None] = ContextVar(
            f"native_base_capture_{id(self)}", default=None)
        self._active = False
        self._running = False
        self._closed = False
        self.last_capture: NativeBaseObservation | None = None

    def __enter__(self):
        if self._closed or self._active or hasattr(self.adapter, self._marker):
            raise RuntimeError("native base capture is closed or already installed")
        if self.adapter._read.get() is not None:
            raise RuntimeError("cannot install native base capture during a read")
        self._had_overlay = "_overlay" in self.adapter.__dict__
        self._overlay_instance = self.adapter.__dict__.get("_overlay")
        self._original_overlay = self.adapter._overlay
        # Retain this exact bound method object for restoration ownership checks.
        self._installed_overlay = self._overlay
        self.adapter._overlay = self._installed_overlay
        setattr(self.adapter, self._marker, self)
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def close(self) -> None:
        if not self._active:
            return
        if self._running or self.adapter._read.get() is not None:
            raise RuntimeError("cannot close native base capture during a read")
        if (self.adapter.__dict__.get("_overlay") is not self._installed_overlay
                or getattr(self.adapter, self._marker, None) is not self):
            raise RuntimeError(
                "native base capture hook was displaced; close contexts in LIFO order")
        if self._had_overlay:
            self.adapter._overlay = self._overlay_instance
        else:
            delattr(self.adapter, "_overlay")
        delattr(self.adapter, self._marker)
        self.last_capture = None
        self._active, self._closed = False, True

    def run_native(
        self, native_call: Callable[[], tuple[Result, Any]], *, write_mask: Tensor,
    ) -> tuple[tuple[Result, Any], NativeBaseObservation]:
        """Return ``(unaltered_native_return, snapshot)`` after complete success."""
        if not self._active or getattr(self.adapter, self._marker, None) is not self:
            raise RuntimeError("native base capture context is not installed")
        if self._running or self.adapter._read.get() is not None:
            raise RuntimeError("nested or concurrent native base capture is unsupported")
        self.last_capture = None
        if not callable(native_call):
            raise TypeError("native_call must be a zero-argument callable")
        if (not isinstance(write_mask, Tensor) or write_mask.layout != torch.strided
                or write_mask.dtype != torch.bool or write_mask.ndim != 2):
            raise ValueError("write_mask must be an explicit dense boolean [B,T] tensor")
        request = _Request(write_mask.detach().clone())
        token = self._request.set(request)
        self._running = True
        try:
            native_return = native_call()
            if (request.lookups != 1 or request.pending is None
                    or request.read is None or not request.read.ple_completed
                    or not isinstance(native_return, tuple) or len(native_return) != 2
                    or native_return[1] is not request.native_capture
                    or self.adapter._read.get() is not None):
                raise RuntimeError(
                    "delegate must return exactly one complete bound native read")
            self.last_capture = request.pending
            return native_return, request.pending
        finally:
            # Do not keep failed read/state/autograd references in this context.
            request.pending = request.native_capture = request.read = None
            self._running = False
            self._request.reset(token)

    def _snapshot(self, native_ids: Tensor, base: Tensor, read, write_mask):
        if (not isinstance(native_ids, Tensor) or native_ids.layout != torch.strided
                or native_ids.dtype != torch.long or native_ids.ndim != 3
                or native_ids.shape[-1] != self._heads):
            raise ValueError("native IDs must use the complete native [B,T,H] layout")
        shape, device = native_ids.shape[:2], native_ids.device
        headed = (*shape, self._heads, self._width)
        flat = (*shape, self._heads * self._width)
        if (not isinstance(base, Tensor) or base.layout != torch.strided
                or base.device != device or base.dtype not in (
                    torch.float16, torch.bfloat16, torch.float32)
                or tuple(base.shape) not in (headed, flat)):
            raise ValueError("base must contain the complete dequantized native T0 rows")
        _tensor("valid_mask", read.valid_mask, dtype=torch.bool, shape=shape, device=device)
        _tensor("write_mask", write_mask, dtype=torch.bool, shape=shape, device=device)
        _tensor("owner_ids", read.owner_ids, dtype=torch.long, shape=(shape[0],), device=device)
        if bool((write_mask & ~read.valid_mask).any()):
            raise ValueError("write_mask must be a subset of the native valid/read mask")
        physical = self.adapter.layout.physical_rows(native_ids, read.valid_mask)
        _tensor("physical_rows", physical, dtype=torch.long,
                shape=native_ids.shape, device=device)
        return NativeBaseObservation(
            base.detach().reshape(headed).float().clone(),
            native_ids.detach().clone(), physical.detach().clone(),
            read.owner_ids.detach().clone(), read.valid_mask.detach().clone(),
            write_mask.detach().clone(), base.dtype, str(self.adapter.backend), str(read.mode))

    def _overlay(self, native_ids, base):
        request = self._request.get()
        if request is None:
            return self._original_overlay(native_ids, base)
        if request.lookups:
            raise RuntimeError("capture delegate must execute exactly one native lookup")
        request.lookups += 1
        read = self.adapter._current()
        # Snapshot the entry value before delegating. Never copy, detach, cast,
        # or otherwise transform the return value supplied by the saved hook.
        snapshot = self._snapshot(native_ids, base, read, request.write_mask)
        output = self._original_overlay(native_ids, base)
        native_capture = read.capture
        if native_capture is None or any(not torch.equal(getattr(native_capture, name),
                                                         getattr(snapshot, name))
                                         for name in ("native_ids", "physical_rows",
                                                      "owner_ids", "valid_mask")):
            raise RuntimeError("native capture binding disagrees with the observed lookup")
        request.pending, request.native_capture, request.read = snapshot, native_capture, read
        return output

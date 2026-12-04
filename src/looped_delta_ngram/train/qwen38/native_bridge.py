"""Native read snapshots and source capture for the optional pinned adapter.

The reference package is imported only when building a native read snapshot.
No model, CUDA runtime, precision policy or unigram injection is selected here.
Native bank row IDs are *physical* IDs observed by NativeBaseCollector:
global native ID + 1, with zero reserved for padding. Query snapshots preserve
the delta and mask graph; detached source snapshots never replace writer state.
"""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn

from .native_capture import NativeBaseCollector, NativeBaseObservation
from .state import ActiveRowBank


def _owners(value: Tensor, *, device=None) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != torch.long or value.ndim != 1 or not value.numel()
            or (device is not None and value.device != device) or bool((value < 0).any())):
        raise ValueError("owner_ids must be nonempty nonnegative int64 [lanes] on the bank device")


@dataclass(frozen=True)
class NativeReadBatch:
    """Reference state and the explicit external-to-local owner translation.

    ``owner_keys`` contains sorted unique external labels. ``local_owner_ids``
    indexes it in runtime lane order, including repeated/reordered owners.
    Reference counts are FP32 reader metadata; they must never be written back
    to the integer-count Looped bank (large integers can round in FP32).
    """

    state: Any
    local_owner_ids: Tensor
    owner_keys: Tensor
    owner_ids: Tensor

    @classmethod
    def base_only(cls, owner_ids: Tensor) -> NativeReadBatch:
        """Use the adapter's T0-only protocol while a bound split reader supplies the delta."""
        _owners(owner_ids)
        keys, local = torch.unique(owner_ids, sorted=True, return_inverse=True)
        return cls(None, local, keys, owner_ids.detach().clone())

    @property
    def adapter_mode(self):
        return "evidence" if self.state is None else "query"


def build_native_read_batch(bank: ActiveRowBank, masks: Tensor, owner_ids: Tensor,
                            layout, *, detach: bool) -> NativeReadBatch:
    """Pack only requested owners into a genuine reference BatchMemoryState.

    No frozen T0 rows are copied into the exported values: each value is just
    m*delta. There is no lazy alpha decay and no native row-ID reconstruction.
    The reference adapter performs its unchanged native lookup/readout.
    """
    if not isinstance(bank, ActiveRowBank) or bank.width != 160:
        raise ValueError("native reads require a 160-dimensional ActiveRowBank")
    if type(detach) is not bool:
        raise ValueError("detach must explicitly be boolean")
    _owners(owner_ids, device=bank.device)
    if (not isinstance(masks, Tensor) or masks.layout != torch.strided
            or masks.dtype != torch.float32 or masks.shape != (len(bank),)
            or masks.device != bank.device
            or not bool((torch.isfinite(masks) & (masks >= 0) & (masks <= 1)).all())):
        raise ValueError("masks must be aligned finite FP32 [active_rows] values in [0,1]")
    capacity = getattr(layout, "row_capacity", None)
    if (getattr(layout, "row_width", None) != 160
            or getattr(layout, "input_dim", None) != 2560
            or type(capacity) is not int or capacity < 1
            or capacity > torch.iinfo(torch.long).max):
        raise ValueError("layout must expose the native 2560/160 physical-row namespace")
    if bool(((bank.row_ids < 1) | (bank.row_ids > capacity)).any()):
        raise ValueError("native bank rows must be physical IDs in [1,row_capacity]; zero is padding")
    if (not detach and (bank.delta.requires_grad or masks.requires_grad)
            and (not torch.is_grad_enabled() or torch.is_inference_mode_enabled())):
        raise RuntimeError("a differentiable query snapshot requires gradients to be enabled")

    keys, lane_owners = torch.unique(owner_ids, sorted=True, return_inverse=True)
    if keys.numel() * (capacity + 1) - 1 > torch.iinfo(torch.long).max:
        raise ValueError("native packed owner namespace would overflow int64")
    positions = torch.searchsorted(keys, bank.owner_ids)
    safe = positions.clamp_max(keys.numel() - 1)
    selected = (positions < keys.numel()) & (keys[safe] == bank.owner_ids)
    rows = bank.row_ids[selected]
    # Avoid representing capacity+1 in int64 for the legal single-owner case.
    packed = (rows.clone() if keys.numel() == 1 else
              positions[selected] * (capacity + 1) + rows)
    if bool(selected.any()):
        values = bank.delta[selected] * masks[selected, None]
    else:
        # An empty autograd-bearing value tensor would make the reference
        # adapter incorrectly demand a nonempty native output gradient path.
        values = bank.delta.new_empty((0, 160))
    counts = bank.counts[selected].to(dtype=torch.float32)
    if detach:
        values = values.detach().clone()
    # Tensor indexing already allocated independent bytes. Clone all metadata
    # explicitly, including lane owners supplied directly by the caller.
    packed, counts = packed.detach().clone(), counts.detach().clone()
    try:
        from delta_ngram.batching import BatchMemoryState
        from delta_ngram.state import SparseMemoryState
    except ImportError as error:
        raise ImportError("native reads require the separately installed delta_ngram reference package") from error
    state = BatchMemoryState(SparseMemoryState(packed, values, counts), int(keys.numel()), capacity)
    return NativeReadBatch(state, lane_owners.detach().clone(), keys.detach().clone(),
                           owner_ids.detach().clone())


@dataclass(frozen=True)
class NativeWrittenLane:
    owner_id: int
    lane: int
    positions: Tensor
    input_ids: Tensor
    hidden: Tensor
    physical_rows: Tensor
    base_rows: Tensor


@dataclass(frozen=True)
class NativeSourceObservation:
    """Detached source features in lane order, before any memory write.

    The hidden dtype is the actual observed pre-LM-head dtype; writer feature
    normalization/casting remains explicit in the writer. ``base.owner_ids``
    are local reference owners, while ``owner_ids`` are external bank labels.
    """

    hidden: Tensor
    base: NativeBaseObservation
    input_ids: Tensor
    owner_ids: Tensor
    local_owner_ids: Tensor

    def writer_base(self) -> NativeBaseObservation:
        """Restore external owner labels for the writer's address namespace.

        The original ``base`` retains the adapter's local owner IDs. Physical
        rows, T0 and read/write masks are the same captured tensors; only the
        owner labels are replaced with an independent external-label snapshot.
        """
        if not torch.equal(self.base.owner_ids, self.local_owner_ids):
            raise ValueError("source observation local owner binding differs")
        return replace(self.base, owner_ids=self.owner_ids.detach().clone())

    def written_lanes(self) -> tuple[NativeWrittenLane, ...]:
        """Crop only explicit write positions, preserving empty runtime lanes."""
        result = []
        for lane in range(self.hidden.shape[0]):
            positions = self.base.write_mask[lane].nonzero(as_tuple=False).flatten()
            result.append(NativeWrittenLane(
                int(self.owner_ids[lane]), lane, positions.detach().clone(),
                self.input_ids[lane, positions].detach().clone(),
                self.hidden[lane, positions].detach().clone(),
                self.base.physical_rows[lane, positions].detach().clone(),
                self.base.base_rows[lane, positions].detach().clone()))
        return tuple(result)


class _HeadReached(Exception):
    pass


class NativeSourceEncoder:
    """Run one memory-aware source forward, stopping before the LM head.

    Supply the actual native output-layer module. Its pre-hook input is
    sequence-major [T,B,2560]. The zero-argument callback owns model-specific
    inputs/framing, padding and distributed collective participation. It must
    execute exactly one complete PLE followed by this head boundary and must
    not swallow the private stop signal. No labels or model are created here.
    """

    def __init__(self, adapter, output_layer: nn.Module) -> None:
        if not callable(getattr(adapter, "run_native", None)):
            raise TypeError("adapter must expose run_native")
        if not isinstance(output_layer, nn.Module):
            raise TypeError("output_layer must be the native nn.Module head boundary")
        self.adapter, self.output_layer = adapter, output_layer
        self._running = False
        self._request = ContextVar("qwen38_native_source", default=None)

    def encode(self, model_call: Callable[[], Any], *, input_ids: Tensor,
               valid_mask: Tensor, write_mask: Tensor, owner_ids: Tensor,
               bank: ActiveRowBank, masks: Tensor, base_only: bool = False) -> NativeSourceObservation:
        """Use base_only when model_call supplies the native delta through its own split reader."""
        if self._running:
            raise RuntimeError("nested or concurrent source encoding is unsupported")
        if not callable(model_call):
            raise TypeError("model_call must be a zero-argument callable")
        if not isinstance(bank, ActiveRowBank) or bank.width != 160:
            raise ValueError("source encoding requires a native 160-dimensional bank")
        if (not isinstance(input_ids, Tensor) or input_ids.layout != torch.strided
                or input_ids.dtype != torch.long or input_ids.ndim != 2
                or min(input_ids.shape) < 1 or input_ids.device != bank.device):
            raise ValueError("input_ids must be nonempty int64 [lanes,tokens] on the bank device")
        for name, value in (("valid_mask", valid_mask), ("write_mask", write_mask)):
            if (not isinstance(value, Tensor) or value.layout != torch.strided
                    or value.dtype != torch.bool or value.shape != input_ids.shape
                    or value.device != input_ids.device):
                raise ValueError(f"{name} must be boolean [lanes,tokens] on the token device")
        if bool((write_mask & ~valid_mask).any()):
            raise ValueError("write_mask must be a subset of valid_mask")
        _owners(owner_ids, device=bank.device)
        if owner_ids.shape != (input_ids.shape[0],):
            raise ValueError("one external owner is required per runtime lane")
        input_ids = input_ids.detach().clone()
        valid_mask, write_mask = valid_mask.detach().clone(), write_mask.detach().clone()
        owner_ids = owner_ids.detach().clone()
        observed: list[Tensor] = []
        signal = _HeadReached()

        def before_head(module, args, kwargs):
            if self._request.get() is not signal:
                return
            value = args[0] if args else kwargs.get("hidden_states", kwargs.get("input_"))
            expected = (input_ids.shape[1], input_ids.shape[0], 2560)
            if (not isinstance(value, Tensor) or value.layout != torch.strided
                    or value.shape != expected or value.device != input_ids.device
                    or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or observed):
                raise ValueError("source head input must occur once as floating [T,B,2560]")
            hidden = value.detach().transpose(0, 1).contiguous().clone()
            if not bool(torch.isfinite(hidden[valid_mask]).all()):
                raise ValueError("source hidden features contain nonfinite real-token values")
            observed.append(hidden)
            raise signal

        def until_head():
            token = self._request.set(signal)
            try:
                try:
                    model_call()
                except _HeadReached as error:
                    if error is signal:
                        return None
                    raise
                raise RuntimeError("model_call must reach the source head and propagate its stop signal")
            finally:
                self._request.reset(token)

        self._running = True
        handle = None
        try:
            with torch.no_grad():
                binding = (NativeReadBatch.base_only(owner_ids) if base_only else
                           build_native_read_batch(bank, masks, owner_ids, self.adapter.layout, detach=True))
                with NativeBaseCollector(self.adapter) as collector:
                    handle = self.output_layer.register_forward_pre_hook(before_head, with_kwargs=True)
                    _, base = collector.run_native(lambda: self.adapter.run_native(
                        until_head, input_ids=input_ids, valid_mask=valid_mask,
                        owner_ids=binding.local_owner_ids, mode=binding.adapter_mode, state=binding.state),
                        write_mask=write_mask)
                if len(observed) != 1:
                    raise RuntimeError("source encoding did not capture the head input exactly once")
                return NativeSourceObservation(observed[0], base, input_ids.detach().clone(),
                    binding.owner_ids, binding.local_owner_ids)
        finally:
            if handle is not None:
                handle.remove()
            observed.clear()
            self._running = False

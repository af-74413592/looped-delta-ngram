"""Source-only frozen observations for the V7.5 Qwen3.8 writer counterpart."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .successor import SourceSuccessorObservation


class FrozenSuccessorLookup:
    """Look up raw frozen E/U rows at write time without storing either table.

    Native TP1 input/output vocabulary tables must be supplied explicitly.
    Quantized or sharded tables need their own audited lookup implementation;
    converting their storage bytes to floating point is not dequantization.
    """

    def __init__(self, input_embedding: nn.Module, output_layer: nn.Module, *, vocab_size: int):
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be explicit and positive")
        self.input_embedding, self.output_layer, self.vocab_size = input_embedding, output_layer, vocab_size
        self._weights()

    def _weights(self):
        result = []
        for module in (self.input_embedding, self.output_layer):
            weight = getattr(module, "weight", None)
            if (not isinstance(weight, Tensor) or weight.layout != torch.strided
                    or weight.ndim != 2 or weight.shape[1] != 2560
                    or weight.shape[0] < self.vocab_size
                    or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or weight.requires_grad or weight.is_quantized
                    or getattr(module, "weight_scale_inv", None) is not None
                    or getattr(module, "weight_scale", None) is not None):
                raise ValueError("successors require explicit frozen unquantized complete 2560-wide E/U tables")
            result.append(weight)
        if result[0].device != result[1].device:
            raise ValueError("frozen E/U tables must share the source device")
        return tuple(result)

    @torch.no_grad()
    def __call__(self, frame) -> SourceSuccessorObservation:
        ids, mask = frame.input_ids, frame.write_mask
        input_weight, output_weight = self._weights()
        if (ids.ndim != 2 or ids.dtype != torch.long or ids.device != input_weight.device
                or mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device):
            raise ValueError("successor lookup requires aligned source token IDs and write mask")
        if bool(((ids[mask] < 0) | (ids[mask] >= self.vocab_size)).any()):
            raise ValueError("source successor IDs are outside the bound vocabulary")
        # Only source tokens are gathered, even if a template uses a different
        # padded-vocabulary convention. Missing next tokens are handled later.
        inputs = input_weight.new_zeros((*ids.shape, 2560), dtype=torch.float32)
        outputs = torch.zeros_like(inputs)
        inputs[mask] = F.embedding(ids[mask], input_weight).float()
        outputs[mask] = F.embedding(ids[mask], output_weight).float()
        return SourceSuccessorObservation(inputs, outputs, mask)


@dataclass(frozen=True)
class V75SourceObservation:
    summed_attention: Tensor
    successor: SourceSuccessorObservation


class _CaptureResult:
    def __init__(self):
        self._result = None

    @property
    def result(self):
        if self._result is None:
            raise RuntimeError("source observations are available only after the complete native encode")
        return self._result


class V75SourceObserver:
    """Capture attention once during the same memory-aware source encoding.

    The caller owns the attention capture's lifetime. There is no second
    backbone forward, no query attention capture and no future-block lookup.
    """

    def __init__(self, attention_capture, successor_lookup: FrozenSuccessorLookup):
        if any(not callable(getattr(attention_capture, name, None)) for name in ("begin", "end", "abort")):
            raise TypeError("attention capture must expose begin, end and abort")
        if not isinstance(successor_lookup, FrozenSuccessorLookup):
            raise TypeError("successor lookup must explicitly bind frozen native E/U tables")
        self.attention_capture, self.successor_lookup = attention_capture, successor_lookup
        self._active = False

    @contextmanager
    def observe(self, frame):
        if self._active or torch.is_grad_enabled():
            raise RuntimeError("source observation requires one nonnested no-grad encoding")
        if frame.labels is not None:
            raise ValueError("query labels cannot enter source feature capture")
        holder = _CaptureResult()
        self._active = True
        try:
            self.attention_capture.begin()
            yield holder
            attention = self.attention_capture.end()
            if attention is None:
                attention = self.attention_capture.sum
            if (not isinstance(attention, Tensor) or attention.shape != (
                    frame.input_ids.shape[0], frame.input_ids.shape[1], frame.input_ids.shape[1])
                    or attention.device != frame.input_ids.device or not bool(torch.isfinite(attention).all())):
                raise ValueError("native attention capture does not cover the complete source frame")
            holder._result = V75SourceObservation(attention.detach().clone(), self.successor_lookup(frame))
        except BaseException:
            self.attention_capture.abort()
            raise
        finally:
            self._active = False

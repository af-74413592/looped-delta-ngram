"""Contextual delta selection for the audited native split PLE arithmetic.

The separately installed delta_ngram implementation owns the FP32 projection,
norm/gate/convolution and final cast. Only its delta packet producer changes:
the selected query residual must never be rounded into the BF16 base branch.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor


PROTOCOL = "qwen38_contextual_split_native_base_fp32_delta_v1"
SPLIT_MARKER = "_delta_ngram_split_ple_precision"


def make_contextual_precision(adapter):
    """Validate the actual BF16 PLE and return its exclusively owned scope."""
    if hasattr(adapter.ple_layer, SPLIT_MARKER):
        raise ValueError("V75 readout owns split precision; remove the external split wrapper")
    try:
        from delta_ngram.qwen38_precision import Qwen38SplitPLEPrecision
    except ImportError as error:
        raise ImportError("V75 native reads require the audited delta_ngram split PLE runtime") from error

    class ContextualSplitPrecision(Qwen38SplitPLEPrecision):
        delta_provider = None

        def __enter__(self):
            if not callable(self.delta_provider):
                raise RuntimeError("contextual split precision needs a bound delta provider")
            if (self.ple.key_proj.weight.dtype != torch.bfloat16
                    or self.ple.value_proj.weight.dtype != torch.bfloat16
                    or any(p.requires_grad or p._version != version for p, version in self._parameters)):
                raise ValueError("native split reader precision or frozen parameters changed")
            result = super().__enter__()
            self._installed_compute = self.ple.__dict__["compute"]
            self._installed_overlay = self.adapter.__dict__["_overlay"]
            return result

        def __exit__(self, exc_type, exc, traceback):
            displaced = (self._active and (self.ple.__dict__.get("compute") is not self._installed_compute
                         or self.adapter.__dict__.get("_overlay") is not self._installed_overlay
                         or getattr(self.ple, self._marker, None) is not self))
            if displaced:
                # Restore only hooks still owned by this scope, never overwrite
                # a foreign wrapper that appeared during a forward.
                for obj, key, installed, had, original in (
                    (self.ple, "compute", self._installed_compute, self._had_compute, self._compute_instance),
                    (self.adapter, "_overlay", self._installed_overlay, self._had_overlay, self._overlay_instance)):
                    if obj.__dict__.get(key) is installed:
                        if had:
                            setattr(obj, key, original)
                        else:
                            delattr(obj, key)
                if getattr(self.ple, self._marker, None) is self:
                    delattr(self.ple, self._marker)
                self._active = False
                raise RuntimeError("contextual split hooks were displaced during the forward")
            return super().__exit__(exc_type, exc, traceback)

        def identity(self):
            result = super().identity()
            result.update({"contextual_protocol": PROTOCOL,
                "contextual_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "delta_selection": "source masked mixed; query current mask times selected mixed/old/new/null value exactly once; no gamma",
                "base_overlay": "original effective T0 unchanged; contextual delta only in FP32 packet"})
            return result

        def _overlay(self, native_ids, base):
            if not self._inside_compute or self._packet is not None or not callable(self.delta_provider):
                raise RuntimeError("contextual split overlay requires one bound delta provider")
            # Preserve the adapter/base collector's validation and T0 capture.
            # Its rounded static mixed-row return is intentionally unused.
            self._original_overlay(native_ids, base)
            read = self.adapter._current()
            flat = base.detach().reshape(*native_ids.shape[:2], -1)
            delta = self.delta_provider(native_ids, base)
            if (not isinstance(delta, Tensor) or delta.dtype != torch.float32
                    or delta.device != flat.device or delta.shape != flat.shape
                    or not bool(torch.isfinite(delta.detach()).all())):
                raise ValueError("contextual split requires a finite FP32 delta matching the native base")
            if self.delta_observer is not None:
                self.delta_observer({"dense_delta": delta, "native_ids": native_ids,
                    "physical_rows": self.adapter.layout.physical_rows(native_ids, read.valid_mask),
                    "valid_mask": read.valid_mask, "owner_ids": read.owner_ids, "mode": read.mode})
            self._packet = (delta, read.valid_mask, read.mode)
            return base.detach()

    return ContextualSplitPrecision(adapter)

"""Configurable unigram branch at the native second-layer PLE output.

The reference PLE has already completed its projections, gates and convolution
when this hook runs. This independent branch bypasses that convolution. It is
added before the outer four-stream residual addition and attention HC.
Only complete, unpacked TP1/PP1/CP1/EP1, non-SP forwards are supported by the
model binding. This module does not alter the original PLE or its lookup tables.
"""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class UnigramFusionConfig:
    projection: str
    gate: str
    initial_gates: tuple[float, float, float, float]
    projection_std: float | None
    accumulation: str

    def __post_init__(self):
        if self.projection not in ("broadcast", "linear"):
            raise ValueError("projection must explicitly be broadcast or linear")
        if self.gate not in ("fixed", "sigmoid"):
            raise ValueError("gate must explicitly be fixed or sigmoid")
        try:
            values = tuple(self.initial_gates)
        except TypeError as error:
            raise ValueError("initial_gates must contain four finite scalars") from error
        if (len(values) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or any(not 0 <= v <= 1 for v in values)):
            raise ValueError("initial_gates must contain four finite scalars in [0,1]")
        if self.gate == "sigmoid" and any(not 0 < v < 1 for v in values):
            raise ValueError("sigmoid initial gates must be strictly between zero and one")
        object.__setattr__(self, "initial_gates", tuple(float(v) for v in values))
        if self.projection == "broadcast":
            if self.projection_std is not None:
                raise ValueError("broadcast mode has no projection initialization")
        elif (type(self.projection_std) not in (int, float) or not math.isfinite(self.projection_std)
              or self.projection_std <= 0):
            raise ValueError("linear projection requires explicit positive finite initialization std")
        if self.accumulation not in ("native", "float32"):
            raise ValueError("accumulation must explicitly be native or float32")


class UnigramResidualFusion(nn.Module):
    """Zero-base 2560 -> four 2560-dimensional streams, with no affine bias.

    Broadcast has no projection parameters. Linear uses a full 2560->10240
    projection; its capacity and cost differ and must be declared in the run.
    Fixed zero gates intentionally suppress that stream's writer gradient.
    Sigmoid gates use finite nonzero initialization. FP32 trainable weights
    and input conversion are explicit; native/fp32 refers to the final add.
    """
    def __init__(self, config: UnigramFusionConfig):
        super().__init__()
        if not isinstance(config, UnigramFusionConfig):
            raise TypeError("fusion requires an explicit UnigramFusionConfig")
        self.config = config
        initial = torch.tensor(config.initial_gates, dtype=torch.float32)
        if config.gate == "sigmoid":
            if not bool(((initial > 0) & (initial < 1)).all()):
                raise ValueError("sigmoid initial gates must remain strictly between zero and one in FP32")
            self.gate_logits = nn.Parameter(torch.logit(initial))
        else:
            self.register_buffer("fixed_gates", initial)
        self.projection = None
        if config.projection == "linear":
            scale = torch.tensor(config.projection_std, dtype=torch.float32)
            if not bool(torch.isfinite(scale) & (scale > 0)):
                raise ValueError("projection initialization std must be finite and positive in FP32")
            self.projection = nn.Linear(2560, 10240, bias=False, dtype=torch.float32)
            nn.init.normal_(self.projection.weight, std=config.projection_std)

    def contract(self):
        return {"schema": "qwen38_unigram_ple_output_v1", **asdict(self.config),
                "input_width": 2560, "residual_streams": 4, "output_width": 10240,
                "site": "second-layer PLE output, after native convolution, before outer residual and attention HC",
                "native_ple": "unchanged", "new_branch_convolution": False,
                "zero_base": True, "projection_bias": False}

    def forward(self, native_output: Tensor, unigram: Tensor, valid_mask: Tensor) -> Tensor:
        if (not isinstance(native_output, Tensor) or native_output.layout != torch.strided
                or native_output.ndim != 3 or native_output.shape[-1] != 10240
                or native_output.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("native PLE output must be floating [T,B,10240]")
        t, b, _ = native_output.shape
        if (not isinstance(unigram, Tensor) or unigram.layout != torch.strided
                or unigram.shape != (b, t, 2560) or unigram.device != native_output.device
                or unigram.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("unigram read must be floating [B,T,2560] on the native device")
        if (not isinstance(valid_mask, Tensor) or valid_mask.layout != torch.strided
                or valid_mask.shape != (b, t) or valid_mask.dtype != torch.bool
                or valid_mask.device != native_output.device):
            raise ValueError("valid_mask must be boolean [B,T] on the native device")
        if not bool(torch.isfinite(unigram.detach()[valid_mask]).all()):
            raise ValueError("unigram read contains nonfinite addressed values")
        gate = self.gate_logits.sigmoid() if self.config.gate == "sigmoid" else self.fixed_gates
        if gate.device != native_output.device or gate.dtype != torch.float32:
            raise ValueError("fusion gates must remain FP32 on the native device")
        if self.projection is not None and (self.projection.weight.device != native_output.device
                                            or self.projection.weight.dtype != torch.float32):
            raise ValueError("fusion projection must remain FP32 on the native device")
        # Disable an outer autocast context: the configured FP32 branch is a
        # precision contract, not an implicit consequence of input dtype.
        with torch.autocast(device_type=native_output.device.type, enabled=False):
            x = torch.where(valid_mask[..., None], unigram.float(), 0.)
            if self.projection is None:
                branch = x[:, :, None, :].expand(b, t, 4, 2560)
            else:
                branch = self.projection(x).reshape(b, t, 4, 2560)
            branch = (branch * gate[None, None, :, None]).reshape(b, t, 10240).transpose(0, 1)
            if self.config.accumulation == "native":
                return native_output + branch.to(native_output.dtype)
            return (native_output.float() + branch).to(native_output.dtype)


class ScopedUnigramFusion:
    """One scoped invocation of one explicitly bound PLE module.

    Register this hook after the native adapter's existing exit hook, without
    prepend: native lookup/delta checks must see their unchanged output. A
    context-local request prevents unrelated threads/contexts using the module
    from inheriting the branch. Exceptions (including the source head-stop
    signal) propagate unchanged and the hook is always removed. Activation
    recomputation after this scope is unsupported and rejected by model binding.
    """
    def __init__(self, ple_module: nn.Module, fusion: UnigramResidualFusion):
        if not isinstance(ple_module, nn.Module) or not isinstance(fusion, UnigramResidualFusion):
            raise TypeError("scope requires a PLE nn.Module and UnigramResidualFusion")
        self.ple_module, self.fusion = ple_module, fusion
        self._request = ContextVar("qwen38_unigram_fusion", default=None)
        self._running = False

    def run(self, model_call: Callable, *, unigram: Tensor, valid_mask: Tensor,
            require_native_grad: bool = False):
        if not callable(model_call):
            raise TypeError("model_call must be a zero-argument callable")
        if self._running:
            raise RuntimeError("nested or concurrent fusion calls are unsupported")
        marker, count = object(), 0

        def after_ple(module, args, kwargs, output):
            nonlocal count
            if self._request.get() is not marker:
                return None
            count += 1
            if count != 1:
                raise RuntimeError("bound native PLE must execute exactly once")
            if require_native_grad and (not isinstance(output, Tensor) or not output.requires_grad):
                raise RuntimeError("native PLE output lost the training delta gradient")
            return self.fusion(output, unigram, valid_mask)

        self._running = True
        handle = token = None
        try:
            # The reference adapter installs its hook when entering its context;
            # this ordinary later hook leaves that established ordering intact.
            handle = self.ple_module.register_forward_hook(after_ple, with_kwargs=True)
            token = self._request.set(marker)
            result = model_call()
            if count != 1:
                raise RuntimeError("model call did not execute the bound native PLE exactly once")
            return result
        finally:
            if token is not None:
                self._request.reset(token)
            if handle is not None:
                handle.remove()
            self._running = False

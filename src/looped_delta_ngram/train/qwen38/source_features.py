"""Native Q/K observations and V7.5 source feature quadruples for Qwen3.8.

The capture observes the actual core-attention boundary, after native Q/K
normalization and RoPE. It does not rerun projections or replace attention.
GDN layers have no softmax probability matrix and must be explicitly excluded.
The supported native execution is unpacked sbhd, without caches, parallel
partitions, attention bias, sliding windows or non-vanilla softmax. QSA's TE
boolean masks are supported; its integer-index/packed/CP path is rejected.

A calibration identity and full-position baseline are supplied by the caller.
This module neither invents a Qwen3.8 baseline nor reuses an 8B baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...memory.bidirectional_attention import BidirectionalExcessAttentionPool
from .writer import WriterFeatures


def _sha256(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{name} must be a lowercase SHA256 identity")


def _path(value):
    return (isinstance(value, str) and bool(value)
            and all(part and part.isidentifier() or part.isdigit() for part in value.split(".")))


@dataclass(frozen=True)
class NativeAttentionSite:
    """One native self_attention path and its explicit TP1 head geometry/scale."""
    attention_path: str
    query_heads: int
    kv_heads: int
    head_dim: int
    softmax_scale: float

    def __post_init__(self):
        if not _path(self.attention_path) or not self.attention_path.endswith(".self_attention"):
            raise ValueError("attention_path must identify a native .self_attention module")
        if any(type(v) is not int or v < 1 for v in (self.query_heads, self.kv_heads, self.head_dim)):
            raise ValueError("native attention head geometry must be positive integers")
        if self.query_heads % self.kv_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        if (type(self.softmax_scale) not in (int, float)
                or not math.isfinite(self.softmax_scale) or self.softmax_scale <= 0):
            raise ValueError("softmax scale must be explicit, finite and positive")
        object.__setattr__(self, "softmax_scale", float(self.softmax_scale))


@dataclass(frozen=True)
class NativeAttentionContract:
    sites: tuple[NativeAttentionSite, ...]
    excluded_gdn_paths: tuple[str, ...]
    identity_sha256: str

    def __post_init__(self):
        object.__setattr__(self, "sites", tuple(self.sites))
        object.__setattr__(self, "excluded_gdn_paths", tuple(self.excluded_gdn_paths))
        _sha256(self.identity_sha256, "attention contract")
        if not self.sites or any(not isinstance(s, NativeAttentionSite) for s in self.sites):
            raise ValueError("attention contract needs explicit native attention sites")
        paths = [s.attention_path for s in self.sites] + list(self.excluded_gdn_paths)
        if (any(not _path(p) or not p.endswith(".self_attention") for p in paths)
                or len(set(paths)) != len(paths)):
            raise ValueError("attention and excluded GDN paths must be distinct native sites")


def _arguments(signature, args, kwargs):
    bound = signature.bind_partial(*args, **kwargs).arguments
    result = dict(bound)
    for name, parameter in signature.parameters.items():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            result.update(result.pop(name, {}))
    return result


def _unsupported_execution(module):
    for obj in (module, getattr(module, "config", None)):
        if obj is None:
            continue
        for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size",
                     "context_parallel_size", "expert_model_parallel_size"):
            if getattr(obj, name, 1) != 1:
                raise ValueError(f"native attention capture requires {name} == 1")
        for name in ("sequence_parallel", "checkpoint_core_attention", "qk_clip",
                     "apply_query_key_layer_scaling", "recompute_activations",
                     "gradient_checkpointing", "enable_cuda_graph"):
            if getattr(obj, name, False):
                raise ValueError(f"unsupported native attention capture option: {name}")
        for name in ("recompute_granularity", "recompute_method", "window_size"):
            if getattr(obj, name, None) is not None:
                raise ValueError(f"unsupported native attention capture option: {name}")
        if getattr(obj, "softmax_type", "vanilla") != "vanilla":
            raise ValueError("native attention capture requires vanilla softmax")
        if getattr(obj, "qkv_format", "sbhd") != "sbhd":
            raise ValueError("native attention capture requires unpacked sbhd Q/K")


class NativeAttentionSumCapture:
    """Sum actual core Q/K probabilities over query heads and selected layers.

    The declared precision matches the V7.5 feature capture: native Q/K dtype
    for QK and scale, FP32 softmax without a probability cast back to BF16, and
    FP32 head/layer sums. This is a feature observation, not a claim of bitwise
    equivalence to a fused attention kernel's internal accumulator.

    begin/end surround the source encoder, whose deliberate pre-head stop may
    escape model.forward. Completion therefore checks every declared native
    core call and its return, not a model-level post-forward hook.
    """

    def __init__(self, model: nn.Module, contract: NativeAttentionContract):
        if not isinstance(model, nn.Module) or not isinstance(contract, NativeAttentionContract):
            raise TypeError("capture requires a native model and explicit attention contract")
        self.model, self.contract = model, contract
        self._model_signature = inspect.signature(model.forward)
        self._modules = self._validate_binding()
        self._signatures = [inspect.signature(core.forward) for _, core in self._modules]
        self._active = self._closed = False
        self._handles = []
        self.abort()
        try:
            self._handles.append(model.register_forward_pre_hook(self._model_before, with_kwargs=True))
            for index, (_, core) in enumerate(self._modules):
                self._handles.extend([
                    core.register_forward_pre_hook(self._core_before(index), with_kwargs=True),
                    core.register_forward_hook(self._core_after(index), with_kwargs=True, always_call=True),
                ])
        except BaseException:
            self.close()
            raise

    def _validate_binding(self):
        named = dict(self.model.named_modules(remove_duplicate=False))
        actual = [name for name in named if name.endswith(".self_attention")]
        selected = [site.attention_path for site in self.contract.sites]
        excluded = set(self.contract.excluded_gdn_paths)
        if set(actual) != set(selected) | excluded or [p for p in actual if p not in excluded] != selected:
            raise ValueError("contract must cover every native self_attention in model order, excluding GDN explicitly")
        if len({id(named[p]) for p in actual}) != len(actual):
            raise ValueError("shared native attention modules cannot be counted as distinct layers")
        for path in excluded:
            module = named[path]
            if (hasattr(module, "core_attention") or not any(
                    c.__name__ in ("Qwen4ExpGDN", "GatedDeltaNet") for c in type(module).__mro__)):
                raise ValueError("only actual GDN modules without softmax core attention may be excluded")
        result = []
        for site in self.contract.sites:
            attention = named[site.attention_path]
            core = getattr(attention, "core_attention", None)
            if not isinstance(core, nn.Module):
                raise ValueError("declared attention site has no native core_attention module")
            observed_scales = []
            for module in (attention, core):
                _unsupported_execution(module)
                for name, expected in (("num_attention_heads", site.query_heads),
                                       ("num_query_groups", site.kv_heads),
                                       ("kv_channels", site.head_dim)):
                    actual_value = getattr(getattr(module, "config", None), name, expected)
                    if actual_value != expected:
                        raise ValueError(f"declared native attention geometry differs at {name}")
                scale = getattr(module, "softmax_scale", None)
                if scale is None:
                    scale = getattr(getattr(module, "config", None), "softmax_scale", None)
                if scale is not None and float(scale) != site.softmax_scale:
                    raise ValueError("declared native softmax scale differs from the bound module")
                if scale is not None:
                    observed_scales.append(float(scale))
            if not observed_scales and site.softmax_scale != site.head_dim ** -0.5:
                raise ValueError("undeclared native scale defaults to head_dim ** -0.5, not an arbitrary contract scale")
            result.append((attention, core))
        return result

    def begin(self):
        if self._closed or self._active:
            raise RuntimeError("native attention capture is closed or already active")
        if torch.is_grad_enabled():
            raise RuntimeError("source attention capture must begin under no_grad")
        current = self._validate_binding()
        if any(a is not b for pair, saved in zip(current, self._modules) for a, b in zip(pair, saved)):
            raise ValueError("native attention module identity changed after binding")
        for module in self.model.modules():
            if module.training:
                raise ValueError("native source attention capture requires eval mode")
            _unsupported_execution(module)
        if any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("native source model must be frozen")
        self.abort()
        self._active = True
        return self

    def end(self) -> Tensor:
        if not self._active:
            raise RuntimeError("native attention capture is not active")
        complete = (not self._failed and self._forward_count == 1 and self._pending is None
                    and self._seen == list(range(len(self.contract.sites))) and self._total is not None)
        value = self._total
        self.abort()
        if not complete:
            raise RuntimeError("capture did not observe exactly one complete native core-attention sequence")
        self.sum = value.detach()
        return self.sum

    def abort(self):
        self._active = False
        self._failed = False
        self._total = self._pending = self.sum = None
        self._seen = []
        self._forward_count = 0
        self._shape = None

    def close(self):
        self.abort()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._closed = True

    def _model_before(self, module, args, kwargs):
        if not self._active:
            return
        if self._forward_count:
            self._failed = True
            raise RuntimeError("one capture may observe only one native model forward")
        values = _arguments(self._model_signature, args, kwargs)
        ids = values.get("input_ids")
        if (not isinstance(ids, Tensor) or ids.dtype != torch.long or ids.ndim != 2
                or min(ids.shape) < 1):
            self._failed = True
            raise ValueError("native capture requires nonempty unpadded [B,T] input_ids")
        for name in ("inference_context", "inference_params", "past_key_values", "past_key_value",
                     "packed_seq_params", "sequence_len_offset"):
            if values.get(name) is not None:
                self._failed = True
                raise ValueError(f"native source attention does not support {name}")
        expected = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        positions = values.get("position_ids")
        if positions is not None and (not isinstance(positions, Tensor) or not torch.equal(positions, expected)):
            self._failed = True
            raise ValueError("native source positions must start at zero without padding or cache offsets")
        mask = values.get("attention_mask")
        causal = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool, device=ids.device).triu(1)
        if mask is not None and (not isinstance(mask, Tensor) or mask.dtype != torch.bool
                or mask.device != ids.device or mask.shape != (ids.shape[0], 1, *causal.shape)
                or not torch.equal(mask, causal.expand_as(mask))):
            self._failed = True
            raise ValueError("model mask must be absent or full causal True-is-blocked [B,1,T,T]")
        self._shape = (ids.shape[0], ids.shape[1], ids.device)
        self._forward_count = 1

    def _core_before(self, index):
        @torch.no_grad()
        def hook(module, args, kwargs):
            if not self._active:
                return
            if (self._failed or self._forward_count != 1 or self._pending is not None
                    or self._seen != list(range(index))):
                self._failed = True
                raise RuntimeError("native attention calls do not follow the complete declared layer order")
            try:
                values = _arguments(self._signatures[index], args, kwargs)
                summed = self._probability_sum(index, module, values)
                self._pending = (index, summed)
            except BaseException:
                self._failed = True
                raise
        return hook

    def _probability_sum(self, index, module, values):
        site = self.contract.sites[index]
        batch, length, device = self._shape
        query, key, value = (values.get(name) for name in ("query", "key", "value"))
        for name, tensor, heads in (("query", query, site.query_heads), ("key", key, site.kv_heads)):
            if (not isinstance(tensor, Tensor) or tensor.layout != torch.strided
                    or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or tensor.device != device or tensor.shape != (length, batch, heads, site.head_dim)
                    or not bool(torch.isfinite(tensor).all())):
                raise ValueError(f"native {name} must be complete finite normalized/RoPE sbhd Q/K")
        if query.dtype != key.dtype:
            raise ValueError("native Q/K dtypes differ")
        if (not isinstance(value, Tensor) or value.device != device or value.ndim != 4
                or value.shape[:3] != (length, batch, site.kv_heads)):
            raise ValueError("native value geometry does not match the complete Q/K block")
        if values.get("packed_seq_params") is not None or values.get("attention_bias") is not None:
            raise ValueError("native capture does not support packed sequences or attention bias")
        _unsupported_execution(module)
        mask = values.get("attention_mask")
        kind = values.get("attn_mask_type", getattr(module, "attn_mask_type", None))
        kind = getattr(kind, "name", kind)
        causal = torch.ones(length, length, dtype=torch.bool, device=device).triu(1)
        if mask is not None and (not isinstance(mask, Tensor) or mask.dtype != torch.bool):
            raise ValueError("integer QSA selections and additive masks are unsupported; require TE bool masks")
        if kind not in ("causal", "arbitrary"):
            raise ValueError("native capture requires causal or QSA arbitrary mask semantics")
        if mask is not None and (mask.device != device or mask.shape != (batch, 1, length, length)):
            raise ValueError("native TE mask must have exact [B,1,T,T] geometry")
        if kind == "causal":
            if mask is not None and not torch.equal(mask, causal.expand_as(mask)):
                raise ValueError("a noncausal selection requires native arbitrary mask mode")
            blocked = causal[None, None]
        else:
            if mask is None or bool((~mask & causal).any()):
                raise ValueError("native QSA arbitrary mask must explicitly exclude every future key")
            if not bool((~mask).any(-1).all()):
                raise ValueError("native QSA mask contains an empty probability denominator")
            blocked = mask
        with torch.autocast(device_type=device.type, enabled=False):
            q = query.detach().permute(1, 2, 0, 3)
            k = key.detach().permute(1, 2, 0, 3).repeat_interleave(site.query_heads // site.kv_heads, dim=1)
            scores = torch.matmul(q, k.transpose(-2, -1)) * site.softmax_scale
            scores = scores.masked_fill(blocked, -torch.inf)
            summed = scores.softmax(-1, dtype=torch.float32).sum(1)
        if not bool(torch.isfinite(summed).all()):
            raise ValueError("native Q/K probability observation is nonfinite")
        return summed

    def _core_after(self, index):
        def hook(module, args, kwargs, output):
            if not self._active:
                return
            if output is None or self._pending is None or self._pending[0] != index:
                self._failed = True
                self._pending = None
                return
            summed = self._pending[1]
            self._total = summed if self._total is None else self._total + summed
            self._seen.append(index)
            self._pending = None
        return hook


class V75SourceFeatures(nn.Module):
    """[H, right-4 mean, forward excess pool, backward excess pool], width 10240.

    Each lane's readable source mask must be one contiguous body. Prefix and
    suffix positions get zero features. Pool baseline positions remain those
    of the full prefix-plus-body frame; they are never reset at the body edge.
    Only the original pool's two independent rho parameters receive gradients.
    """

    def __init__(self, baseline: Tensor, kappa_forward_init: float,
                 kappa_backward_init: float, *, calibration_identity_sha256: str,
                 capture_identity_sha256: str | None = None,
                 learnable: bool = True):
        super().__init__()
        _sha256(calibration_identity_sha256, "calibration")
        if capture_identity_sha256 is not None:
            _sha256(capture_identity_sha256, "attention capture")
        if type(learnable) is not bool:
            raise ValueError("learnable must be explicit boolean")
        if (not isinstance(baseline, Tensor) or baseline.layout != torch.strided
                or not baseline.is_floating_point()):
            raise ValueError("baseline must be a dense floating full-position attention matrix")
        self.calibration_identity_sha256 = calibration_identity_sha256
        self.capture_identity_sha256 = capture_identity_sha256
        self.pool = BidirectionalExcessAttentionPool(
            baseline, kappa_forward_init, kappa_backward_init, learnable=learnable)
        if (not bool(torch.isfinite(self.pool.baseline).all())
                or bool((self.pool.baseline.triu(1) != 0).any())):
            raise ValueError("baseline must be causal and representable as finite FP32")
        # The training checkpoint contract stores tensor-only module state.
        # Persist immutable identities as bytes, not get_extra_state objects.
        identities = {"calibration": calibration_identity_sha256,
                      "capture": capture_identity_sha256,
                      "baseline": self._baseline_sha256(),
                      "recipe": hashlib.sha256(b"qwen38_v75_H_R4_pforward_pbackward_v1").hexdigest()}
        for name, identity in identities.items():
            self.register_buffer("_" + name + "_identity_bytes", torch.tensor(
                list(bytes.fromhex(identity)) if identity is not None else [],
                dtype=torch.uint8, device=self.pool.baseline.device))

    @property
    def feature_dim(self):
        return 4 * 2560

    def _baseline_sha256(self):
        return hashlib.sha256(self.pool.baseline.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def contract(self):
        return {"schema": "qwen38_v75_source_features_v1",
                "calibration_identity_sha256": self.calibration_identity_sha256,
                "capture_identity_sha256": self.capture_identity_sha256,
                "baseline_sha256": self._baseline_sha256(),
                "baseline_shape": list(self.pool.baseline.shape),
                "baseline_storage": "FP32 full-position row-major",
                "features": ["H", "R4", "p_forward", "p_backward"],
                "hidden_width": 2560, "feature_dim": self.feature_dim, "right_window": 4,
                "pool_parameters": ["rho_forward", "rho_backward"],
                "pool_parameters_tied": False,
                "learnable_pool": self.pool.rho_forward.requires_grad,
                "source_mask": "one contiguous body per lane; zero outside",
                "baseline_positions": "full prefix-plus-body positions, never rebased",
                "backbone_observations": "hidden and summed attention detached",
                "feature_dtype": "FP32"}

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ("calibration", "capture", "baseline", "recipe"):
            key = "_" + name + "_identity_bytes"
            expected, incoming = getattr(self, key), state_dict.get(prefix + key)
            if (not isinstance(incoming, Tensor) or incoming.dtype != torch.uint8
                    or incoming.shape != expected.shape
                    or not torch.equal(incoming.detach().cpu(), expected.detach().cpu())):
                raise ValueError("source feature checkpoint calibration identity, capture, baseline or recipe differs")
        incoming = state_dict.get(prefix + "pool.baseline")
        if (not isinstance(incoming, Tensor) or incoming.layout != torch.strided
                or incoming.dtype != torch.float32 or incoming.shape != self.pool.baseline.shape
                or hashlib.sha256(incoming.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    != self._baseline_sha256()):
            raise ValueError("source feature checkpoint baseline content differs from calibration identity")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, hidden: Tensor, context_mask: Tensor, *, summed_attention: Tensor) -> WriterFeatures:
        if (not isinstance(hidden, Tensor) or hidden.layout != torch.strided or hidden.ndim != 3
                or min(hidden.shape[:2]) < 1 or hidden.shape[-1] != 2560
                or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("source hidden must be nonempty FP16/BF16/FP32 [B,T,2560]")
        batch, length, _ = hidden.shape
        if (not isinstance(context_mask, Tensor) or context_mask.dtype != torch.bool
                or context_mask.shape != (batch, length) or context_mask.device != hidden.device):
            raise ValueError("source context mask must be aligned boolean [B,T]")
        if (not isinstance(summed_attention, Tensor) or not summed_attention.is_floating_point()
                or summed_attention.shape != (batch, length, length)
                or summed_attention.device != hidden.device
                or not bool(torch.isfinite(summed_attention.detach()).all())
                or bool((summed_attention.detach() < 0).any())
                or bool((summed_attention.detach().triu(1) != 0).any())):
            raise ValueError("summed attention must be complete finite nonnegative causal [B,T,T]")
        if self.pool.baseline.device != hidden.device or self.pool.baseline.dtype != torch.float32:
            raise ValueError("V7.5 pooling must use an FP32 baseline on the source device")
        if any(parameter.dtype != torch.float32 or parameter.device != hidden.device
               for parameter in (self.pool.rho_forward, self.pool.rho_backward)):
            raise ValueError("V7.5 pooling parameters must be FP32 on the source device")
        values = []
        for lane in range(batch):
            positions = context_mask[lane].nonzero().flatten()
            if not len(positions):
                values.append(hidden.new_zeros((length, self.feature_dim), dtype=torch.float32))
                continue
            start, end = int(positions[0]), int(positions[-1]) + 1
            if len(positions) != end - start:
                raise ValueError("V7.5 source feature mask must describe one contiguous source body")
            if not bool(torch.isfinite(hidden[lane, start:end].detach()).all()):
                raise ValueError("source body hidden states must be finite")
            features = self.pool.feature_quadruples(
                hidden[lane, start:end], summed_attention[lane, :end, :end],
                prefix_length=start, right_window=4, dtype=torch.float32)
            values.append(F.pad(features, (0, 0, start, length - end)))
        return WriterFeatures(torch.stack(values), context_mask.detach().clone())

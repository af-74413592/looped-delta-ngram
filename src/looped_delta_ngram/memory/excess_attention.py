"""Isolated candidate: summed causal attention excess with a learned shrinkage.

This module is not used by the published E1 runner. Capture observes the native
Qwen3 forward without replacing attention or returning modified hook outputs.
Only batch size one, unpadded, full causal blocks starting at position zero are
supported. A fresh cache created by that forward is harmless; an incoming cache
is rejected. Prefix and self tokens remain in every attention denominator.
"""
from __future__ import annotations

import inspect
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PRECISION_CONTRACT = {
    "qk_source": "native normalized Q/K and native RoPE, without projection or norm recomputation",
    "qk_matmul_scaling_mask": "native tensor dtypes and native causal mask semantics",
    "softmax_dtype": "torch.float32",
    "probability_dtype_before_sum": "torch.float32; no cast back to the native query dtype",
    "head_and_layer_sum_dtype": "torch.float32",
}


class AttentionSumCapture:
    """Capture S[b,j,t] = sum over layers/query heads of causal attention.

    The production contract is 28 layers, 16 query heads, and 8 KV heads. The
    explicit expected_* arguments permit genuinely small CPU contract tests.
    Hooks retain normalized Q/K only until the current attention call ends;
    after RoPE and FP32 softmax, only the [1,T,T] sum survives that layer.

    Usage::

        capture = AttentionSumCapture(pilot.base.model)
        with capture:
            hidden, cache = pilot.run_base(embeddings)
        summed = capture.sum  # detached FP32 [1,T,T]
        capture.close()

    begin()/end() are equivalent; call abort() if the observed forward raises.
    Construction/close install/remove hooks, while inactive hooks are no-ops.
    """

    def __init__(self, model: nn.Module, *, expected_layers: int = 28,
                 expected_query_heads: int = 16, expected_kv_heads: int = 8):
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3Attention, apply_rotary_pos_emb, repeat_kv,
        )

        if not hasattr(model, "layers") and hasattr(model, "model"):
            model = model.model
        if not hasattr(model, "layers") or not hasattr(model, "config"):
            raise TypeError("capture requires a Qwen3Model or Qwen3ForCausalLM")
        expected = (expected_layers, expected_query_heads, expected_kv_heads)
        if any(type(value) is not int or value <= 0 for value in expected):
            raise ValueError("expected layer/head counts must be positive integers")
        actual = (len(model.layers), model.config.num_attention_heads,
                  model.config.num_key_value_heads)
        if actual != expected or model.config.num_hidden_layers != expected_layers:
            raise ValueError(f"Qwen3 attention geometry {actual} differs from {expected}")
        if expected_query_heads % expected_kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        for index, layer in enumerate(model.layers):
            attention = layer.self_attn
            if not isinstance(attention, Qwen3Attention):
                raise TypeError("only the native Qwen3 attention module is supported")
            if (attention.layer_idx != index or
                    attention.q_proj.out_features != expected_query_heads * attention.head_dim or
                    attention.k_proj.out_features != expected_kv_heads * attention.head_dim or
                    attention.num_key_value_groups != expected_query_heads // expected_kv_heads):
                raise ValueError("Qwen3 projection dimensions or GQA mapping differ")
            if getattr(attention, "sliding_window", None) is not None:
                raise ValueError("sliding-window attention is not full causal attention")

        self.model = model
        self.layer_count, self.query_heads, self.kv_heads = expected
        self._apply_rope = apply_rotary_pos_emb
        self._repeat_kv = repeat_kv
        self._model_signature = inspect.signature(model.forward)
        self._active = False
        self._closed = False
        self._total = None
        self._pending = None
        self._seen = []
        self._forward_count = 0
        self._finished = False
        self.sum: Tensor | None = None
        self._handles = [
            model.register_forward_pre_hook(self._model_before, with_kwargs=True),
            model.register_forward_hook(self._model_after, with_kwargs=True, always_call=True),
        ]
        for index, layer in enumerate(model.layers):
            attention = layer.self_attn
            self._handles.extend([
                attention.register_forward_pre_hook(self._attention_before(index), with_kwargs=True),
                attention.q_norm.register_forward_hook(self._normalized(index, "q")),
                attention.k_norm.register_forward_hook(self._normalized(index, "k")),
                attention.register_forward_hook(self._attention_after(index),
                                                with_kwargs=True, always_call=True),
            ])

    def begin(self):
        if self._closed or self._active:
            raise RuntimeError("capture is closed or already active")
        if self.model.training or any(layer.self_attn.training for layer in self.model.layers):
            raise ValueError("capture requires eval mode (no attention dropout)")
        self._total = self._pending = self.sum = None
        self._seen = []
        self._forward_count = 0
        self._finished = False
        self._active = True
        return self

    def end(self) -> Tensor:
        if not self._active:
            raise RuntimeError("capture is not active")
        self._active = False
        complete = (self._finished and self._forward_count == 1 and
                    self._seen == list(range(self.layer_count)) and self._total is not None)
        self._pending = None
        if not complete:
            self._total = self.sum = None
            raise RuntimeError("capture did not observe exactly one complete Qwen3 block")
        self.sum = self._total.detach()
        self._total = None
        return self.sum

    def abort(self):
        self._active = False
        self._pending = self._total = self.sum = None
        self._finished = False

    def close(self):
        self.abort()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._closed = True

    def __enter__(self):
        return self.begin()

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.end()
        else:
            self.abort()
        return False

    def _model_before(self, module, args, kwargs):
        if not self._active:
            return
        if self._forward_count:
            raise RuntimeError("one capture may observe only one full-block forward")
        arguments = self._model_signature.bind_partial(*args, **kwargs).arguments
        ids = arguments.get("input_ids")
        embeddings = arguments.get("inputs_embeds")
        value = embeddings if embeddings is not None else ids
        if value is None or value.ndim not in (2, 3) or value.shape[0] != 1 or value.shape[1] < 1:
            raise ValueError("capture requires one nonempty, unpadded sequence")
        self._length = int(value.shape[1])
        if arguments.get("past_key_values") is not None or kwargs.get("past_key_value") is not None:
            raise ValueError("incoming KV caches are unsupported; capture a fresh full block")
        mask = arguments.get("attention_mask")
        if mask is not None and (not isinstance(mask, Tensor) or
                                 tuple(mask.shape) != (1, self._length) or
                                 not bool(torch.all(mask == 1))):
            raise ValueError("capture accepts only absent or all-one 2D padding masks")
        positions = arguments.get("position_ids")
        expected = torch.arange(self._length, device=value.device)[None]
        if positions is not None and not torch.equal(positions, expected):
            raise ValueError("capture positions must be contiguous and start at zero")
        cache_positions = kwargs.get("cache_position")
        if cache_positions is not None and not torch.equal(cache_positions, expected[0]):
            raise ValueError("capture cache positions must be contiguous and start at zero")
        self._forward_count += 1

    def _model_after(self, module, args, kwargs, output):
        if self._active:
            self._finished = output is not None and self._seen == list(range(self.layer_count))

    def _attention_before(self, index):
        def hook(module, args, kwargs):
            if not self._active:
                return
            if self._forward_count != 1 or self._pending is not None or len(self._seen) != index:
                raise RuntimeError("unexpected attention call order during capture")
            # Native decoder calls use keyword arguments; positional calls are
            # accepted too, using the actual attention forward signature.
            values = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
            hidden = values.get("hidden_states")
            if hidden is None or tuple(hidden.shape[:2]) != (1, self._length):
                raise ValueError("attention is not the registered full block")
            positions = values.get("position_embeddings")
            if positions is None or len(positions) != 2:
                raise ValueError("native Qwen3 RoPE tensors must be supplied")
            if any(tuple(part.shape) != (1, self._length, module.head_dim) for part in positions):
                raise ValueError("RoPE tensor geometry differs from the full block")
            mask = values.get("attention_mask")
            if mask is not None:
                if tuple(mask.shape) != (1, 1, self._length, self._length):
                    raise ValueError("attention mask is not an unpadded square causal mask")
                causal = torch.ones(self._length, self._length, device=mask.device, dtype=torch.bool).tril()
                matrix = mask[0, 0]
                valid = (torch.equal(matrix, causal) if matrix.dtype == torch.bool else
                         bool(torch.all(matrix[causal] == 0)) and
                         bool(torch.all(matrix[~causal] < -1e4)))
                if not valid:
                    raise ValueError("attention mask changes the full causal softmax")
            self._pending = {"index": index, "positions": tuple(p.detach() for p in positions),
                             "native_mask": mask.detach() if mask is not None else None}
        return hook

    def _normalized(self, index, name):
        def hook(module, args, output):
            if not self._active:
                return
            if self._pending is None or self._pending["index"] != index or name in self._pending:
                raise RuntimeError("unexpected normalized Q/K call during capture")
            heads = self.query_heads if name == "q" else self.kv_heads
            if output.ndim != 4 or tuple(output.shape[:3]) != (1, self._length, heads):
                raise ValueError("normalized Q/K shape differs from the GQA contract")
            self._pending[name] = output.detach().transpose(1, 2)
        return hook

    def _attention_after(self, index):
        @torch.no_grad()
        def hook(module, args, kwargs, output):
            if not self._active:
                return
            if output is None:
                self._pending = None
                return
            pending = self._pending
            if pending is None or pending["index"] != index or not {"q", "k"} <= pending.keys():
                raise RuntimeError("native attention did not produce both normalized Q/K tensors")
            # Preserve native QK/scaling/mask arithmetic. Only the softmax and
            # reduction are FP32; retaining probabilities before the native
            # BF16 cast matches the declared capture pseudocode.
            query, key = self._apply_rope(pending["q"], pending["k"], *pending["positions"])
            with torch.autocast(device_type=query.device.type, enabled=False):
                key = self._repeat_kv(key, module.num_key_value_groups)
                scores = torch.matmul(query, key.transpose(2, 3)) * module.scaling
                mask = pending["native_mask"]
                if mask is not None:
                    scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
                else:
                    future = torch.ones(self._length, self._length, device=scores.device,
                                        dtype=torch.bool).triu(1)
                    scores.masked_fill_(future, -torch.inf)
                summed = scores.softmax(dim=-1, dtype=torch.float32).sum(dim=1)
                if self._total is None:
                    self._total = summed
                else:
                    self._total.add_(summed)
            self._seen.append(index)
            self._pending = None
        return hook


class ExcessAttentionPool(nn.Module):
    """p_t = sum_{j>t} ReLU(S_jt-B_jt) H_j / (n_t*kappa + sum w).

    S is already summed over heads/layers; ReLU is applied exactly once after
    subtracting the fixed baseline. H and S are detached inside forward, while
    rho remains differentiable. No threshold, learned vector, floor, or other
    parameter is added. The caller must invoke this pool outside no_grad.

    baseline is a full-position [P+max_body,P+max_body] tensor; shorter blocks
    use its top-left submatrix. hidden contains only body positions [L,H], and
    summed_attention is the full [1,P+L,P+L] capture (or its 2D matrix).
    """

    def __init__(self, baseline: Tensor, kappa_init: float, *, learnable: bool = True):
        super().__init__()
        if baseline.ndim != 2 or baseline.shape[0] != baseline.shape[1] or not baseline.shape[0]:
            raise ValueError("baseline must be a nonempty full-position square matrix")
        if not torch.isfinite(baseline).all() or bool(torch.any(baseline < 0)):
            raise ValueError("baseline attention sums must be finite and nonnegative")
        if not math.isfinite(kappa_init) or kappa_init <= 0:
            raise ValueError("kappa_init must be finite and strictly positive")
        self.register_buffer("baseline", baseline.detach().float().clone())
        # Stable inverse softplus, including initial values larger than exp's
        # safe range. Fixed mode retains an identical state_dict representation.
        inverse = kappa_init + math.log(-math.expm1(-kappa_init))
        self.rho = nn.Parameter(torch.tensor(inverse, dtype=torch.float32, device=baseline.device),
                                requires_grad=learnable)
        self.last_stats: dict = {}

    @property
    def kappa(self) -> Tensor:
        return F.softplus(self.rho)

    def forward(self, hidden: Tensor, summed_attention: Tensor, *, prefix_length: int = 0) -> Tensor:
        if hidden.ndim != 2 or type(prefix_length) is not int or prefix_length < 0:
            raise ValueError("hidden must be [body_length,H] with a nonnegative integer prefix_length")
        attention = summed_attention.detach()
        if attention.ndim == 3 and attention.shape[0] == 1:
            attention = attention[0]
        length = len(hidden)
        full_length = prefix_length + length
        if attention.ndim != 2 or tuple(attention.shape) != (full_length, full_length):
            raise ValueError("attention must cover exactly the full prefix-plus-body block")
        if full_length > len(self.baseline):
            raise ValueError("block positions exceed the calibrated baseline")
        if hidden.device != self.baseline.device or attention.device != hidden.device:
            raise ValueError("hidden, attention and pool must be on the same device")
        if not torch.isfinite(attention).all() or not torch.isfinite(hidden).all():
            raise ValueError("pool inputs must be finite")
        kappa = self.kappa
        if not torch.isfinite(kappa) or not bool(kappa > 0):
            raise FloatingPointError("softplus(rho) is nonfinite or underflowed; no kappa floor is applied")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            body = hidden.detach().float()
            excess = (attention.float()[prefix_length:, prefix_length:] -
                      self.baseline[prefix_length:full_length, prefix_length:full_length])
            # Rows are later query j; columns are the target body token t.
            weights = excess.relu().tril(diagonal=-1)
            total_weight = weights.sum(dim=0)
            n_future = torch.arange(length - 1, -1, -1, device=hidden.device, dtype=torch.float32)
            denominator = n_future * kappa + total_weight
            # n=0 is a defined zero result, not an epsilon regularization.
            denominator = torch.where(n_future > 0, denominator, torch.ones_like(denominator))
            pooled = (weights.transpose(0, 1) @ body) / denominator[:, None]
            attenuation = total_weight / denominator
        with torch.no_grad():
            mean_weight = total_weight / n_future.clamp_min(1)
            norms = pooled.detach().norm(dim=-1)
            self.last_stats = {
                "kappa": float(kappa.detach()), "positions": length,
                "weight_sum": total_weight.tolist(), "future_count": n_future.int().tolist(),
                "mean_weight_per_future": mean_weight.tolist(),
                "attenuation": attenuation.detach().tolist(), "pool_norm": norms.tolist(),
                "mean_attenuation": float(attenuation.mean()) if length else 0.0,
                "mean_pool_norm": float(norms.mean()) if length else 0.0,
                "max_pool_norm": float(norms.max()) if length else 0.0,
            }
        return pooled

    def feature_triples(self, hidden: Tensor, summed_attention: Tensor, *, prefix_length: int = 0,
                        right_window: int = 4, dtype: torch.dtype | None = None) -> Tensor:
        """Keep RowWriter's H/right-mean slots and replace only its third slot."""
        if type(right_window) is not int or right_window < 0:
            raise ValueError("right_window must be a nonnegative integer")
        pooled = self(hidden, summed_attention, prefix_length=prefix_length)
        body = hidden.detach().to(dtype=dtype or hidden.dtype)
        right_sum = torch.zeros_like(body)
        right_count = body.new_zeros(len(body))
        for offset in range(1, min(right_window, len(body) - 1) + 1):
            right_sum[:-offset] = right_sum[:-offset] + body[offset:]
            right_count[:-offset] = right_count[:-offset] + 1
        right = right_sum / right_count.clamp_min(1)[:, None]
        return torch.cat((body, right, pooled.to(body.dtype)), dim=-1)

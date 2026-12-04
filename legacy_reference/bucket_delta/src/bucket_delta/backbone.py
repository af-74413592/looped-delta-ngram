"""Frozen Qwen3 adapter with one residual boundary and observational attention.

The adapter owns no memory or query state. An injector must be a pure function
of the current hidden chunk and its captured immutable read context. Activation
recomputation calls it again; callers commit query-cache state only after the
forward returns. Attention hooks are installed once and enabled only for source
capture; per-forward observations and injector references clear on exceptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .numerics import unit_normalize


class _ReachedH1(Exception):
    """Stop a vocabulary calibration forward at the ordinary injection boundary."""


@dataclass(frozen=True)
class BackboneOutput:
    hidden: Tensor
    cache: object | None = None
    attention_sum: Tensor | None = None
    key_hidden: Tensor | None = None


class _AttentionObserver:
    """Observe native normalized Q/K, native RoPE and FP32 probabilities.

    Sum over ALL decoder layers and query heads, including prefix/self tokens
    in the softmax denominator. Incoming caches and padded batches are excluded
    by the adapter. This does not replace any model attention implementation.
    """
    def __init__(self, model):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
        self.apply_rope, self.repeat_kv = apply_rotary_pos_emb, repeat_kv
        self.length, self.total, self.seen = 0, None, []
        self.enabled = False
        self.pending, self.handles = {}, []
        self.signatures = [inspect.signature(layer.self_attn.forward) for layer in model.layers]
        for index, layer in enumerate(model.layers):
            attention = layer.self_attn
            self.handles.extend((
                attention.register_forward_pre_hook(partial(self._before, index), with_kwargs=True),
                attention.q_norm.register_forward_hook(partial(self._normalized, index, "q")),
                attention.k_norm.register_forward_hook(partial(self._normalized, index, "k")),
                attention.register_forward_hook(partial(self._after, index), with_kwargs=True),
            ))
        self.layers = len(model.layers)

    def begin(self, length):
        if self.enabled:
            raise RuntimeError("attention capture is already enabled")
        self.length, self.total, self.seen, self.pending = length, None, [], {}
        self.enabled = True

    def end(self):
        self.enabled = False
        self.total, self.seen, self.pending = None, [], {}

    def _before(self, index, module, args, kwargs):
        if not self.enabled:
            return
        if index != len(self.seen) or self.pending:
            raise RuntimeError("attention capture must observe each layer exactly once in order")
        values = self.signatures[index].bind_partial(*args, **kwargs).arguments
        hidden = values.get("hidden_states")
        if hidden is None or hidden.shape[:2] != (1, self.length):
            raise ValueError("attention capture requires one full unpadded block")
        positions = values.get("position_embeddings")
        if positions is None or len(positions) != 2:
            raise ValueError("Qwen3 must supply its native rotary position tensors")
        mask = values.get("attention_mask")
        if mask is not None and tuple(mask.shape) != (1, 1, self.length, self.length):
            raise ValueError("source attention mask must be square and causal")
        self.pending = {"index": index, "rope": tuple(p.detach() for p in positions),
                        "mask": None if mask is None else mask.detach()}

    def _normalized(self, index, name, module, args, output):
        if not self.enabled:
            return
        if self.pending.get("index") != index or name in self.pending:
            raise RuntimeError("unexpected normalized Q/K during attention capture")
        if output.ndim != 4 or output.shape[:2] != (1, self.length):
            raise ValueError("normalized Q/K geometry differs from the source block")
        self.pending[name] = output.detach().transpose(1, 2)

    def _after(self, index, module, args, kwargs, output):
        if not self.enabled:
            return
        p = self.pending
        if p.get("index") != index or not {"q", "k"}.issubset(p):
            raise RuntimeError("native Qwen3 attention did not produce normalized Q/K")
        query, key = self.apply_rope(p["q"], p["k"], *p["rope"])
        with torch.autocast(device_type=query.device.type, enabled=False):
            key = self.repeat_kv(key, module.num_key_value_groups)
            scores = (query @ key.transpose(-1, -2)) * module.scaling
            mask = p["mask"]
            if mask is None:
                future = torch.ones(self.length, self.length, device=scores.device,
                                    dtype=torch.bool).triu(1)
                scores = scores.masked_fill(future, -torch.inf)
            elif mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask
            current = scores.softmax(-1, dtype=torch.float32).sum(1)[0]
        self.total = current if self.total is None else self.total + current
        self.seen.append(index)
        self.pending = {}

    def result(self):
        if self.seen != list(range(self.layers)) or self.total is None:
            raise RuntimeError("source attention capture was incomplete")
        return self.total.detach()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.end()


class FrozenQwen(nn.Module):
    """Single-sequence Qwen3 forward; source, raw LM and QA share injection.

    Tiny Qwen3 models can be passed directly for CPU integration tests. Local
    pretrained loading defaults to the original unquantized 8B geometry.
    """
    def __init__(self, base: nn.Module, tokenizer=None, *, device=None):
        super().__init__()
        config = base.config
        if getattr(config, "model_type", None) != "qwen3" or len(base.model.layers) < 2:
            raise ValueError("FrozenQwen requires a Qwen3 decoder with at least two layers")
        if getattr(config, "quantization_config", None) or getattr(base, "is_quantized", False):
            raise ValueError("quantized backbones are outside this experiment contract")
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
        for layer in base.model.layers:
            if not isinstance(layer.self_attn, Qwen3Attention):
                raise TypeError("only native Qwen3 attention is supported")
            if getattr(layer.self_attn, "sliding_window", None) is not None:
                raise ValueError("source attention requires full causal layers")
        self.base = base if device is None else base.to(device)
        self.base.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.eos = getattr(tokenizer, "eos_token_id", config.eos_token_id)
        self.hidden_size = config.hidden_size
        self._inside_forward = False
        self._attention_observer = _AttentionObserver(self.base.model)
        self._injector = None
        self._key_hidden = None
        self._boundary_handle = self.base.model.layers[1].register_forward_pre_hook(
            self._at_boundary, with_kwargs=True)

    @classmethod
    def from_pretrained(cls, path, *, device="cuda:0", dtype=torch.bfloat16,
                        require_8b=True):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        path = Path(path)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        if config.model_type != "qwen3" or getattr(config, "quantization_config", None):
            raise ValueError("a local, unquantized Qwen3 checkpoint is required")
        geometry = (config.hidden_size, config.num_hidden_layers,
                    config.num_attention_heads, config.num_key_value_heads)
        if require_8b and geometry != (4096, 36, 32, 8):
            raise ValueError(f"expected original Qwen3-8B geometry, found {geometry}")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
            torch_dtype=dtype, attn_implementation="sdpa")
        return cls(base, tokenizer, device=device)

    @property
    def device(self):
        return self.base.get_input_embeddings().weight.device

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def ids(self, text: str) -> list[int]:
        if self.tokenizer is None:
            raise ValueError("text tokenization requires a tokenizer")
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _ids(self, input_ids: Tensor | Sequence[int]) -> Tensor:
        ids = torch.as_tensor(input_ids, device=self.device)
        if ids.ndim != 1 or ids.numel() == 0 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be one nonempty integer sequence")
        if bool(((ids < 0) | (ids >= self.base.config.vocab_size)).any()):
            raise ValueError("input token is outside the model vocabulary")
        return ids.long()

    def embeddings(self, input_ids: Tensor | Sequence[int]) -> Tensor:
        return self.base.get_input_embeddings()(self._ids(input_ids)).float()

    @torch.no_grad()
    def calibrate_h1_center(self, prefix_ids: Sequence[int], *, epsilon: float):
        """Average 2,048 normalized, pre-injection vocabulary observations.

        Use actual, non-special tokenizer ids, spread across their sorted range.
        Each group starts at the same prefix with a fresh causal context. Smaller
        test vocabularies contribute every eligible id once.
        """
        vocabulary = self.tokenizer.get_vocab()
        excluded = set(getattr(self.tokenizer, "all_special_ids", (self.eos,)))
        candidates = sorted(set(vocabulary.values()) - excluded)
        rows = self.base.get_input_embeddings().weight.shape[0]
        if (not candidates or any(type(i) is not int or not 0 <= i < rows
                                  or i >= self.base.config.vocab_size for i in candidates)):
            raise ValueError("vocabulary calibration needs valid tokenizer ids with embedding rows")
        count = min(2048, len(candidates))
        selected = ([candidates[j * (len(candidates) - 1) // (count - 1)] for j in range(count)]
                    if count > 1 else candidates)
        prefix = tuple(prefix_ids)
        total = torch.zeros(self.hidden_size, dtype=torch.float64, device="cpu")
        def capture(hidden):
            raise _ReachedH1(hidden[len(prefix):])
        for start in range(0, count, 128):
            group = selected[start:start + 128]
            try:
                self(prefix + tuple(group), capture)
            except _ReachedH1 as captured:
                unit = unit_normalize(captured.args[0], epsilon)
            else:
                raise RuntimeError("layer-one vocabulary observation was missing")
            total.add_(unit.to(device="cpu", dtype=torch.float64).sum(dim=0))
        mu = (total / count).float()
        if not bool(torch.isfinite(mu).all()):
            raise FloatingPointError("nonfinite vocabulary h1 center")
        id_bytes = json.dumps(selected, separators=(",", ":")).encode("ascii")
        receipt = {"method": "sorted_non_special_ids_endpoint_stride_v1", "sample_chunk_tokens": 128,
                   "candidate_count": len(candidates), "body_sample_count": count,
                   "sample_ids_sha256": hashlib.sha256(id_bytes).hexdigest(),
                   "prefix_ids": list(prefix), "norm": mu.double().norm().item(),
                   "mu_sha256": hashlib.sha256(mu.numpy().tobytes()).hexdigest()}
        return mu, receipt

    def logits(self, hidden: Tensor) -> Tensor:
        return self.base.lm_head(hidden.to(self.base.lm_head.weight.dtype)).float()

    def forward(self, input_ids: Tensor | Sequence[int], injector: Callable[[Tensor], Tensor] | None = None,
                *, cache=None, use_cache=False, capture_attention=False,
                checkpoint=False) -> BackboneOutput:
        ids = self._ids(input_ids)
        if cache is not None and not use_cache:
            raise ValueError("an incoming KV cache requires use_cache=True")
        if capture_attention and (cache is not None or use_cache or torch.is_grad_enabled()):
            raise ValueError("source attention capture requires no_grad and a full uncached block")
        if checkpoint and (cache is not None or use_cache or capture_attention):
            raise ValueError("activation checkpointing requires an uncached non-capture forward")
        if checkpoint and torch.is_grad_enabled() and injector is not None:
            def recompute(tokens):
                result = self._run(tokens, injector, None, False, False)
                return result.hidden, result.key_hidden
            hidden, key_hidden = activation_checkpoint(
                recompute,
                ids, use_reentrant=False, preserve_rng_state=True)
            return BackboneOutput(hidden, key_hidden=key_hidden)
        return self._run(ids, injector, cache, use_cache, capture_attention)

    def _at_boundary(self, module, args, kwargs):
        if not self._inside_forward:
            return
        current = args[0] if args else kwargs["hidden_states"]
        # Record before injecting, even for the first empty-memory source block.
        self._key_hidden = current[0].detach().float()
        if self._injector is None:
            return
        residual = self._injector(current[0].float())
        if not isinstance(residual, Tensor) or residual.shape != current.shape[1:]:
            raise ValueError("injector must return [current_tokens, hidden_size]")
        if residual.device != current.device:
            raise ValueError("injector residual and backbone must share a device")
        chosen = current + residual[None].to(current.dtype)
        if args:
            return (chosen,) + args[1:], kwargs
        return args, {**kwargs, "hidden_states": chosen}

    def _run(self, ids, injector, cache, use_cache, capture_attention):
        if self._inside_forward:
            raise RuntimeError("this adapter does not support concurrent or nested forwards")
        self._inside_forward = True
        self._injector = injector
        self._key_hidden = None
        observer = self._attention_observer
        try:
            if capture_attention:
                observer.begin(ids.numel())
            output = self.base.model(input_ids=ids[None], past_key_values=cache,
                                     use_cache=use_cache, return_dict=True)
            summed = observer.result() if capture_attention else None
            if self._key_hidden is None:
                raise RuntimeError("layer-one input capture was incomplete")
            return BackboneOutput(output.last_hidden_state[0].float(),
                                  getattr(output, "past_key_values", None), summed, self._key_hidden)
        finally:
            self._injector = self._key_hidden = None
            observer.end()
            self._inside_forward = False

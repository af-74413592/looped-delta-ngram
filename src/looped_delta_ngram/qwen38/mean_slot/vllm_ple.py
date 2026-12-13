"""Two-bank split-precision PLE + Unigram reader for the isolated vLLM 0.30.0 fork.

Native hashing, pinned base-table lookup, BF16 base projection, request KV/GDN
caches, and short-convolution state kernels stay in vLLM. Only the native delta
projection, PLE norm/gate/short-conv body, and Unigram four-stream broadcast
addition run in FP32.

Operator boundary parity with native Mean-Slot training (split_precision + fusion):
  1. PLE body outputs FP32 gated_after_conv, cast to BF16: ple_bf16 = gated.to(bf16)
  2. Unigram [N, 2560] FP32 broadcasts across the 4 HC streams [N, 10240] FP32
     with fixed gates (1, 1, 1, 1) and float32 accumulation BEFORE outer residual:
       ple_fused = (ple_bf16.float() + unigram_4stream).to(bf16)
  3. Outer residual is added in BF16:
       output = hidden_states + ple_fused
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .layout import PLELayout
from .split_precision import PROTOCOL as NATIVE_PRECISION_PROTOCOL
from .split_precision import _ieee_matmul, grouped_rms_fp32
from .vllm_snapshot import (
    DEFAULT_VOCAB_SIZE,
    FrozenMeanSlotVLLMSnapshot,
    coerce_ple_layout,
    layout_to_dict,
    load_vllm_snapshot,
)

PROTOCOL = "qwen38_mean_slot_vllm_split_ple"
BINDING_ENV = "LOOPED_DELTA_NGRAM_VLLM_BINDING"
BINDING_SHA_ENV = "LOOPED_DELTA_NGRAM_VLLM_BINDING_SHA256"
_UNSET = object()
_environment: object | tuple[str | None, str | None] = _UNSET
_binding: dict[str, Any] | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_hex(value: Any, label: str) -> str:
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             f"{label} must be a lowercase 64-character hex SHA256")
    return value


def _read_binding(path: str, digest: str) -> dict[str, Any]:
    _sha256_hex(digest, BINDING_SHA_ENV)
    source = Path(path)
    _require(source.is_absolute() and source.is_file() and not source.is_symlink(),
             "vLLM binding path must be an existing absolute regular file")
    raw = source.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == digest, "vLLM binding SHA256 mismatch")
    data = json.loads(raw)
    _require(isinstance(data, dict) and type(data.get("schema")) is int and data["schema"] == 1,
             "unsupported Mean-Slot vLLM binding schema")
    mode = data.get("mode", "fixed_snapshot")
    _require(mode in ("fixed_snapshot", "live"), "binding mode must be fixed_snapshot or live")
    data["mode"] = mode
    data["_layout"] = coerce_ple_layout(data.get("layout"))
    vocab_size = data.get("vocab_size", DEFAULT_VOCAB_SIZE)
    _require(type(vocab_size) is int and vocab_size > 0, "binding vocab_size must be positive int")
    data["vocab_size"] = vocab_size
    if mode == "fixed_snapshot":
        _require(type(data.get("owner_id", 0)) is int and data.get("owner_id", 0) == 0,
                 "fixed_snapshot binding requires owner_id=0")
        data["owner_id"] = 0
        allow_replace = data.get("allow_idle_replace", False)
        _require(type(allow_replace) is bool, "allow_idle_replace must be boolean")
        data["allow_idle_replace"] = allow_replace
        snap_path = data.get("snapshot_path")
        _require(isinstance(snap_path, str) and Path(snap_path).is_absolute(),
                 "fixed_snapshot binding requires an absolute snapshot_path")
        _sha256_hex(data.get("snapshot_sha256"), "snapshot_sha256")
        if "identity" in data and data["identity"] is not None:
            _require(isinstance(data["identity"], dict) and bool(data["identity"]),
                     "binding identity must be a nonempty object when supplied")
    else:
        _require(data.get("protocol") == "qwen38_mean_slot_vllm_live",
                 "live mode binding must declare protocol='qwen38_mean_slot_vllm_live'")
    data["_binding_sha256"] = digest
    data["_binding_path"] = str(source.resolve())
    return data


def split_enabled() -> bool:
    """Lock environment binding on first inspection, including the disabled case."""
    global _environment, _binding
    current = (os.environ.get(BINDING_ENV), os.environ.get(BINDING_SHA_ENV))
    if _environment is _UNSET:
        if current == (None, None):
            _environment = current
            return False
        _require(all(current), f"{BINDING_ENV} and {BINDING_SHA_ENV} must be set together")
        parsed = _read_binding(current[0], current[1])
        _binding, _environment = parsed, current
    _require(current == _environment, "vLLM binding environment changed after initialization")
    return _binding is not None


def current_binding() -> dict[str, Any]:
    _require(split_enabled() and _binding is not None, "Mean-Slot vLLM binding is not enabled")
    return _binding


def reset_binding_state_for_tests() -> None:
    """Clear process-global binding cache inside isolated unit tests only."""
    global _environment, _binding
    _environment = _UNSET
    _binding = None


def assert_prefix_caching_disabled(*holders: Any) -> None:
    """Reject active automatic prefix caching so swapped/live memories never reuse stale KV."""
    for holder in holders:
        if holder is None:
            continue
        configs = (
            getattr(holder, "cache_config", None),
            getattr(getattr(holder, "vllm_config", None), "cache_config", None),
        )
        for cfg in configs:
            if cfg is not None and bool(getattr(cfg, "enable_prefix_caching", False)):
                raise ValueError(
                    "Mean-Slot vLLM serving requires enable_prefix_caching=False "
                    "to prevent cross-memory KV/conv cache reuse"
                )


def validate_vllm_ple_layer(ple, layout: PLELayout) -> None:
    assert_prefix_caching_disabled(ple)
    embedding = ple.ple_embedding
    _require(int(ple.layer_idx) + 1 == layout.ple_layer_id,
             "binding PLE layer index does not match loaded Qwen4ExpPLELayer")
    _require(int(ple.ple_dense_layer_id) == 0, "audited Qwen3.8 model has one dense PLE layer")
    _require(int(ple.hidden_size) == layout.input_dim and int(ple.hc_count) == layout.hc_count,
             "binding PLE width or hc_count differs from loaded Qwen4ExpPLELayer")
    heads_per_order = (
        int(embedding.heads_per_order)
        if hasattr(embedding, "heads_per_order")
        else int(embedding.heads_per_ngram)
    )
    _require(
        int(embedding.embedding_dim) == layout.input_dim
        and int(embedding.head_dim) == layout.row_width
        and heads_per_order == layout.heads_per_order,
        "binding PLE head geometry differs from loaded Qwen4ExpPLELayer",
    )
    _require(tuple(range(2, int(embedding.ngram_size) + 1)) == layout.orders,
             "binding n-gram orders differ from loaded Qwen4ExpPLELayer")
    for attr_name, expected in (
        ("ngram_heads_offsets", layout.head_offsets),
        ("ngram_heads_vocab_sizes", layout.head_vocab_sizes),
    ):
        observed = getattr(embedding, attr_name)
        _require(observed.dtype == torch.long and observed.ndim == 1
                 and tuple(observed.detach().cpu().tolist()) == expected,
                 f"binding {attr_name} differs from loaded PLE buffers")
    weight = ple.kv_proj.weight
    _require(
        weight.dtype == torch.bfloat16 and weight.ndim == 2
        and tuple(weight.shape) == (layout.input_dim * (layout.hc_count + 1), layout.input_dim),
        "split reader requires unquantized BF16 merged kv_proj [12800, 2560]",
    )
    _require(tuple(ple.kv_proj.output_sizes) == (layout.input_dim * layout.hc_count, layout.input_dim),
             "PLE kv_proj key/value output_sizes changed")
    _require(not any(param.requires_grad for param in ple.parameters()),
             "vLLM split PLE reader requires frozen PLE parameters")


@dataclass
class FixedSnapshotRuntime:
    snapshot: FrozenMeanSlotVLLMSnapshot
    binding_sha256: str
    allow_idle_replace: bool
    fp32_weight: Tensor
    fp32_weight_version: int
    parameters: tuple[tuple[Tensor, int], ...]
    layout: PLELayout
    vocab_size: int
    replacement_count: int = 0

    def check(self, ple) -> None:
        assert_prefix_caching_disabled(ple)
        _require(split_enabled() and _binding is not None and _binding["mode"] == "fixed_snapshot",
                 "fixed_snapshot binding is not active")
        _require(self.binding_sha256 == _binding["_binding_sha256"], "binding SHA256 changed")
        observed = tuple(ple.parameters())
        _require(
            len(observed) == len(self.parameters)
            and all(actual is param and param._version == ver
                    for actual, (param, ver) in zip(observed, self.parameters)),
            "frozen PLE weights changed after split reader initialization",
        )
        _require(all(not param.requires_grad and param.grad is None for param in observed),
                 "frozen PLE parameters acquired gradients")
        _require(self.fp32_weight._version == self.fp32_weight_version,
                 "immutable FP32 kv_proj copy was mutated")
        _require(ple.kv_proj.weight.device == self.fp32_weight.device,
                 "PLE device changed after binding")
        self.snapshot.check_intact()


def fixed_runtime(ple) -> FixedSnapshotRuntime:
    binding = current_binding()
    _require(binding["mode"] == "fixed_snapshot", "fixed_runtime requires mode='fixed_snapshot'")
    current = getattr(ple, "_mean_slot_fixed_runtime", None)
    if current is None:
        layout = binding["_layout"]
        validate_vllm_ple_layer(ple, layout)
        weight = ple.kv_proj.weight
        snapshot = load_vllm_snapshot(
            binding["snapshot_path"],
            expected_sha256=binding["snapshot_sha256"],
            expected_identity=binding.get("identity"),
            expected_layout=layout,
            expected_vocab_size=binding["vocab_size"],
            expected_owner_id=0,
            device=weight.device,
        )
        with torch.inference_mode(False), torch.no_grad():
            fp32_weight = weight.detach().float().clone()
        current = FixedSnapshotRuntime(
            snapshot=snapshot,
            binding_sha256=binding["_binding_sha256"],
            allow_idle_replace=binding["allow_idle_replace"],
            fp32_weight=fp32_weight,
            fp32_weight_version=fp32_weight._version,
            parameters=tuple((param, param._version) for param in ple.parameters()),
            layout=layout,
            vocab_size=binding["vocab_size"],
        )
        ple._mean_slot_fixed_runtime = current
    current.check(ple)
    return current


def replace_fixed_snapshot(
    ple,
    snapshot_path: str | Path,
    *,
    expected_sha256: str,
    expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hot-swap the bound two-bank snapshot when the caller proves engine quiescence."""
    runtime = fixed_runtime(ple)
    _require(runtime.allow_idle_replace,
             "binding has allow_idle_replace=False; snapshot replacement is forbidden")
    new_snapshot = load_vllm_snapshot(
        snapshot_path,
        expected_sha256=expected_sha256,
        expected_identity=expected_identity,
        expected_layout=runtime.layout,
        expected_vocab_size=runtime.vocab_size,
        expected_owner_id=0,
        device=runtime.fp32_weight.device,
    )
    runtime.snapshot = new_snapshot
    runtime.replacement_count += 1
    runtime.check(ple)
    return runtime_identity(ple)


@torch.no_grad()
def split_cached_body(
    ple,
    hidden_states: Tensor,
    base_embeddings: Tensor,
    native_delta: Tensor,
    fp32_weight: Tensor,
    *,
    unigram_delta: Tensor | None = None,
) -> Tensor:
    """Execute BF16 base projection + FP32 native delta + FP32 PLE body + FP32 Unigram fusion."""
    _require(hidden_states.dtype == base_embeddings.dtype == torch.bfloat16,
             "split PLE requires BF16 hidden_states and base_embeddings")
    _require(native_delta.dtype == fp32_weight.dtype == torch.float32,
             "native delta projection requires FP32 delta and FP32 projection copy")
    _require(
        native_delta.shape == base_embeddings.shape
        and hidden_states.ndim == base_embeddings.ndim == 2
        and hidden_states.shape[0] == base_embeddings.shape[0]
        and hidden_states.shape[1] == int(ple.hidden_size) * int(ple.hc_count),
        "split PLE hidden/base/native_delta tensor shapes disagree",
    )
    _require(
        native_delta.device == base_embeddings.device == hidden_states.device == fp32_weight.device,
        "split PLE tensors must share one device",
    )
    if unigram_delta is not None:
        _require(
            isinstance(unigram_delta, Tensor) and unigram_delta.layout == torch.strided
            and unigram_delta.dtype == torch.float32
            and unigram_delta.shape == (hidden_states.shape[0], int(ple.hidden_size))
            and unigram_delta.device == hidden_states.device,
            "unigram_delta must be strided float32 [tokens, 2560] on the PLE device",
        )
    cache = ple.kv_cache[0]
    _require(cache.numel() == 0 or cache.dtype == torch.float32,
             "PLE short-convolution state cache must be allocated in FP32")
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        projected = ple.kv_proj(base_embeddings)
        if isinstance(projected, tuple):
            _require(len(projected) == 2 and projected[1] is None,
                     "native PLE kv_proj must be bias-free")
            projected = projected[0]
        _require(projected.dtype == torch.bfloat16, "base PLE kv_proj must return BF16")
        with _ieee_matmul(hidden_states.device):
            delta_projected = F.linear(native_delta, fp32_weight)
        key, value = (projected.float() + delta_projected).split(ple.kv_proj.output_sizes, dim=-1)
        shape = (int(ple.hc_count), int(ple.hidden_size))
        key = grouped_rms_fp32(key, ple.norm_key).unflatten(-1, shape)
        query = grouped_rms_fp32(hidden_states, ple.norm_query).unflatten(-1, shape)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(int(ple.hidden_size))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        conv_input = grouped_rms_fp32(gated, ple.norm_conv)
        # Delay outer residual addition until after PLE BF16 cast + Unigram FP32 fusion,
        # reproducing ScopedUnigramFusion's exact operator boundary in training.
        ple._short_conv(conv_input, gated, torch.zeros_like(gated))
        ple_bf16 = gated.to(hidden_states.dtype)
        if unigram_delta is not None:
            branch = unigram_delta[:, None, :].expand(-1, int(ple.hc_count), -1).reshape(hidden_states.shape)
            ple_bf16 = (ple_bf16.float() + branch).to(hidden_states.dtype)
        return hidden_states + ple_bf16


@torch.no_grad()
def split_ple_forward(
    ple,
    hidden_states: Tensor,
    input_ids: Tensor,
    query_start_loc: Tensor,
    ngram_context: Tensor,
) -> Tensor:
    """Entry dispatched by the patched vLLM Qwen4ExpPLELayer.forward."""
    binding = current_binding()
    if binding["mode"] == "live":
        from .vllm_live import live_split_ple_forward
        return live_split_ple_forward(ple, hidden_states, input_ids, query_start_loc, ngram_context)
    runtime = fixed_runtime(ple)
    ids = input_ids.reshape(-1)
    _require(ids.shape[0] == hidden_states.shape[0], "PLE input_ids and hidden_states token counts differ")
    base = ple.ple_embedding(hidden_states, ids, query_start_loc, ngram_context)
    base = ple._dequantize_embeddings(base, hidden_states.dtype)
    native_ids = ple.ple_embedding.compute_ngram_ids(ids, query_start_loc, ngram_context)
    native_delta = runtime.snapshot.lookup_native(native_ids, owner_id=0)
    unigram_delta = runtime.snapshot.lookup_unigram(ids, owner_id=0)
    return split_cached_body(
        ple, hidden_states, base, native_delta, runtime.fp32_weight,
        unigram_delta=unigram_delta,
    )


def runtime_identity(ple) -> dict[str, Any]:
    """Return JSON-safe worker inspection metadata for collective_rpc checks."""
    if not split_enabled():
        return {"enabled": False}
    binding = current_binding()
    if binding["mode"] == "live":
        from .vllm_live import live_runtime_identity
        return live_runtime_identity(ple)
    runtime = fixed_runtime(ple)
    from . import vllm_snapshot as snapshot_module

    def src_info(file_path: str) -> dict[str, str]:
        resolved = Path(file_path).resolve()
        return {"path": str(resolved), "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest()}

    cache = ple.kv_cache[0]
    return {
        "enabled": True,
        "mode": "fixed_snapshot",
        "binding_sha256": runtime.binding_sha256,
        "allow_idle_replace": runtime.allow_idle_replace,
        "replacement_count": runtime.replacement_count,
        "snapshot_file_sha256": runtime.snapshot.file_sha256,
        "snapshot_content_sha256": runtime.snapshot.content_sha256,
        "snapshot_identity": runtime.snapshot.identity,
        "native_rows": runtime.snapshot.native_row_count,
        "unigram_rows": runtime.snapshot.unigram_row_count,
        "vocab_size": runtime.vocab_size,
        "owner_id": runtime.snapshot.owner_id,
        "ple_layer_id": runtime.layout.ple_layer_id,
        "precision_protocol": PROTOCOL,
        "native_precision_protocol": NATIVE_PRECISION_PROTOCOL,
        "base_projection_dtype": str(ple.kv_proj.weight.dtype),
        "delta_projection_dtype": str(runtime.fp32_weight.dtype),
        "cache_dtype": str(cache.dtype) if cache.numel() else str(ple.get_state_dtype()[0]),
        "fusion_site": "PLE BF16 cast -> FP32 add broadcast Unigram (1,1,1,1) -> BF16 cast -> add outer residual",
        "helper_source": src_info(__file__),
        "snapshot_helper_source": src_info(snapshot_module.__file__),
    }


def write_vllm_binding(
    path: str | Path,
    *,
    layout: PLELayout | dict[str, Any],
    mode: str = "fixed_snapshot",
    snapshot_path: str | Path | None = None,
    snapshot_sha256: str | None = None,
    identity: dict[str, Any] | None = None,
    allow_idle_replace: bool = False,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    prefix_ids: tuple[int, ...] | list[int] = (248045, 846, 198),
    slots: tuple[str, ...] | list[str] = ("default", "empty"),
) -> dict[str, str]:
    """Write a canonical fixed_snapshot or live binding JSON and return path + SHA256."""
    _require(mode in ("fixed_snapshot", "live"), "mode must be fixed_snapshot or live")
    native_layout = coerce_ple_layout(layout)
    _require(type(vocab_size) is int and vocab_size > 0, "vocab_size must be positive int")
    payload: dict[str, Any] = {
        "schema": 1,
        "mode": mode,
        "layout": layout_to_dict(native_layout),
        "vocab_size": vocab_size,
    }
    if mode == "fixed_snapshot":
        _require(snapshot_path is not None and snapshot_sha256 is not None,
                 "fixed_snapshot binding requires snapshot_path and snapshot_sha256")
        resolved_snap = str(Path(snapshot_path).resolve())
        _sha256_hex(snapshot_sha256, "snapshot_sha256")
        payload.update(
            owner_id=0,
            snapshot_path=resolved_snap,
            snapshot_sha256=snapshot_sha256,
            allow_idle_replace=bool(allow_idle_replace),
        )
        if identity is not None:
            payload["identity"] = identity
    else:
        payload.update(
            protocol="qwen38_mean_slot_vllm_live",
            prefix_ids=[int(t) for t in prefix_ids],
            slots=[str(s) for s in slots],
        )
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if target.exists():
        _require(target.read_text(encoding="utf-8") == text,
                 "binding path already exists with different contents")
    else:
        target.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {"binding_path": str(target), "binding_sha256": digest}


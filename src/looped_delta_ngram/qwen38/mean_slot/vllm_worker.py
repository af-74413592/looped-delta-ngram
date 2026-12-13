"""WorkerExtension RPCs for Tier-A snapshot serving and Tier-B live writing in vLLM 0.30.0.

Register via EngineArgs(worker_extension_cls="looped_delta_ngram.qwen38.mean_slot.vllm_worker.MeanSlotVLLMWorkerExtension").

Capabilities:
  * Tier A (mode="fixed_snapshot"):
      - mean_slot_vllm_identity(): verify worker binding, FP32 PLE conv cache, and active row counts
      - mean_slot_vllm_replace_snapshot(...): idle hot-swap of two-bank snapshots across worlds
  * Tier B (mode="live"):
      - mean_slot_live_initialize(...): bind Qwen4ExpPLELayer, Qwen4ExpModel, and all
        Qwen4ExpQSAAttention layers; load calibrated MeanSlotLiveWriter on Rank 0
      - mean_slot_live_frame_support(...): frame <=128 body tokens with calibrated prefix_ids
      - mean_slot_live_begin(...) / mean_slot_live_finish() / mean_slot_live_commit():
        execute memory-aware support forward + collective VocabParallelEmbedding E[next] +
        exact head-ordered TP QSA attention sum + Rank-0 TwoBankWriter/OnlineMemory update +
        TP broadcast of the new FrozenMeanSlotVLLMSnapshot
      - mean_slot_live_reset_slot(...) / mean_slot_live_export_snapshot(...) /
        mean_slot_live_load_snapshot(...): manage named conversation trajectories
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
import types
from typing import Any

import torch
from torch import Tensor
import torch.distributed as dist

from .vllm_live import (
    LIVE_PROTOCOL,
    MeanSlotLiveWriter,
    assemble_tp_attention_sum,
    frame_support_block,
    live_runtime,
    qsa_local_head_probabilities,
    require,
)
from .vllm_ple import (
    BINDING_SHA_ENV,
    assert_prefix_caching_disabled,
    replace_fixed_snapshot,
    runtime_identity,
)
from .vllm_snapshot import (
    FrozenMeanSlotVLLMSnapshot,
    _canonical_sha256,
    _file_sha256,
    _tensor_sha256,
    load_vllm_snapshot,
    save_vllm_snapshot,
)


def _try_forward_metadata(prefix: str) -> dict[str, Any] | None:
    try:
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
    except (ImportError, AssertionError):
        return None
    attn_meta = getattr(ctx, "attn_metadata", None)
    if not isinstance(attn_meta, dict) or prefix not in attn_meta:
        return None
    meta = attn_meta[prefix]
    fields = (
        "state_indices_tensor",
        "has_initial_states_p",
        "has_initial_states_d",
        "num_prefills",
        "num_prefill_tokens",
        "num_decodes",
        "num_decode_tokens",
    )
    return {
        name: (val.detach().clone() if isinstance(val, torch.Tensor) else val)
        for name in fields
        for val in (getattr(meta, name, None),)
    }


def _is_single_request_qsl(qsl_tensor: Any, expected_tokens: int) -> bool:
    """Accept [0, m] as well as fixed-capacity zero-length trailing padding [0, m, m, ...]."""
    if not isinstance(qsl_tensor, Tensor) or qsl_tensor.ndim != 1 or qsl_tensor.numel() < 2:
        return False
    qsl = qsl_tensor.detach().cpu().tolist()
    return qsl[0] == 0 and all(val == expected_tokens for val in qsl[1:])


def _matches_contiguous_positions(pos_tensor: Any, start: int, length: int) -> bool:
    """Accept 1D [length] positions as well as 3D M-RoPE [3, length] text positions."""
    if not isinstance(pos_tensor, Tensor):
        return False
    expected = list(range(start, start + length))
    if pos_tensor.ndim == 1:
        return pos_tensor.detach().cpu().tolist() == expected
    if pos_tensor.ndim == 2 and pos_tensor.shape[0] == 3:
        rows = pos_tensor.detach().cpu().tolist()
        return all(row == expected for row in rows)
    return False


class MeanSlotVLLMWorkerExtension:
    """Named worker RPC extension for vLLM 0.30.0 TP=1..8 workers."""

    def _vllm_idle(self) -> bool:
        runner = getattr(self, "model_runner", None)
        require(
            runner is not None
            and hasattr(runner, "req_states")
            and hasattr(runner, "execute_model_state"),
            "worker requires vLLM model_runner with req_states and execute_model_state",
        )
        return runner.req_states.num_reqs == 0 and runner.execute_model_state is None

    def _find_single_ple(self):
        found = [
            module for module in self.get_model().modules()
            if type(module).__name__ == "Qwen4ExpPLELayer"
        ]
        require(len(found) == 1, f"expected one Qwen4ExpPLELayer per worker, found {len(found)}")
        return found[0]

    # ------------------------------------------------------------------
    # Tier-A RPCs: Read-only / Idle-swappable Two-Bank Snapshot Serving
    # ------------------------------------------------------------------

    def mean_slot_vllm_identity(self) -> dict[str, Any]:
        ple = self._find_single_ple()
        assert_prefix_caching_disabled(self, getattr(self, "model_runner", None), ple)
        info = dict(runtime_identity(ple))
        src = Path(__file__).resolve()
        info["rank"] = getattr(self, "rank", 0)
        info["worker_extension_source"] = {
            "path": str(src),
            "sha256": _file_sha256(src),
        }
        return info

    def mean_slot_vllm_replace_snapshot(
        self,
        snapshot_path: str,
        expected_sha256: str,
        expected_identity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        require(self._vllm_idle(), "cannot replace fixed snapshot while vLLM scheduler has active requests")
        ple = self._find_single_ple()
        assert_prefix_caching_disabled(self, getattr(self, "model_runner", None), ple)
        replace_fixed_snapshot(
            ple,
            snapshot_path,
            expected_sha256=expected_sha256,
            expected_identity=expected_identity,
        )
        return self.mean_slot_vllm_identity()

    # ------------------------------------------------------------------
    # Tier-B RPCs: Full Online Mean-Slot Reading + Writing in TP=1..8
    # ------------------------------------------------------------------

    def _resolve_tp_groups(self) -> tuple[int, Any, Any]:
        if hasattr(self, "_injected_tp_world_size"):
            return (
                int(self._injected_tp_world_size),
                getattr(self, "_injected_tp_device_group", None),
                getattr(self, "_injected_tp_control_group", None),
            )
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return 1, None, None
        try:
            from vllm.distributed import get_tp_group
            tp = get_tp_group()
            tp_size = int(tp.world_size)
            require(tp_size == dist.get_world_size(),
                    "live Mean-Slot worker requires pure tensor parallelism (TP == world_size)")
            device_group = tp.device_group
            control_group = getattr(tp, "cpu_group", None) or dist.new_group(backend="gloo")
            return tp_size, device_group, control_group
        except ImportError:
            tp_size = dist.get_world_size()
            return tp_size, dist.group.WORLD, dist.group.WORLD

    def _tp_broadcast_object(self, value: Any) -> Any:
        if self._tp_size == 1:
            return value
        packet = [value if self.rank == 0 else None]
        dist.broadcast_object_list(packet, src=0, group=self._tp_control_group)
        return packet[0]

    def _tp_all_gather_objects(self, value: Any) -> list[Any]:
        if self._tp_size == 1:
            return [value]
        out = [None] * self._tp_size
        dist.all_gather_object(out, value, group=self._tp_control_group)
        return out

    def _tp_broadcast_tensor(self, tensor: Tensor) -> Tensor:
        if self._tp_size == 1:
            return tensor
        dist.broadcast(tensor, src=0, group=self._tp_device_group)
        return tensor

    def _tp_all_gather_qsa_layer(self, local_probs: Tensor) -> list[Tensor]:
        if self._tp_size == 1:
            return [local_probs]
        shards = [torch.empty_like(local_probs) for _ in range(self._tp_size)]
        dist.all_gather(shards, local_probs.contiguous(), group=self._tp_device_group)
        return shards

    def _live_check(self) -> None:
        assert_prefix_caching_disabled(self, getattr(self, "model_runner", None), self._live_ple)
        model = self.get_model()
        current = tuple(model.parameters())
        require(
            len(current) == len(self._live_parameters)
            and not model.training
            and all(
                param is orig and param._version == ver
                and not param.requires_grad and param.grad is None
                for param, (orig, ver) in zip(current, self._live_parameters)
            ),
            "frozen vLLM backbone weights changed during live session",
        )
        self._live_rt.check(self._live_ple)
        if self.rank == 0 and self._live_writer is not None:
            self._live_writer.check()

    def mean_slot_live_status(self) -> dict[str, Any]:
        quiescent = self._vllm_idle()
        if not hasattr(self, "_live_rt"):
            return {"rank": getattr(self, "rank", 0), "initialized": False, "quiescent": quiescent}
        self._live_check()
        store = self._live_rt.store
        return {
            "rank": self.rank,
            "initialized": store.initialized,
            "quiescent": quiescent,
            "active_request": store.active["request_id"] if store.active else None,
            "pending_commit": store.pending["request_id"] if store.pending else None,
            "slots": {
                name: {
                    "epoch": rec.epoch,
                    "identity_sha256": rec.identity_sha256,
                    "content_sha256": rec.snapshot.content_sha256,
                    "native_rows": rec.snapshot.native_row_count,
                    "unigram_rows": rec.snapshot.unigram_row_count,
                    "writable": name not in self._readonly_slots,
                }
                for name, rec in sorted(store.slots.items())
            },
        }

    def mean_slot_live_initialize(
        self,
        writer_spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        require(not hasattr(self, "_live_rt") and self._vllm_idle(),
                "live Mean-Slot worker is already initialized or not idle")
        if not hasattr(self, "rank"):
            self.rank = 0
        if not hasattr(self, "device"):
            first_param = next(self.get_model().parameters())
            self.device = first_param.device
        model = self.get_model()
        model.requires_grad_(False).eval()
        ples = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpPLELayer"]
        backs = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpModel"]
        require(len(ples) == 1 and len(backs) == 1,
                "live Mean-Slot worker requires one Qwen4ExpPLELayer and one Qwen4ExpModel")
        self._live_ple = ples[0]
        self._live_backbone = backs[0]
        require(hasattr(self._live_backbone, "embed_tokens") and callable(self._live_backbone.embed_tokens),
                "Qwen4ExpModel must expose callable embed_tokens")

        decoder_layers = sorted(
            (m for m in model.modules() if type(m).__name__ == "Qwen4ExpDecoderLayer"),
            key=lambda m: int(m.layer_idx),
        )
        if decoder_layers:
            qsa_layers = []
            for idx, layer in enumerate(decoder_layers):
                require(int(layer.layer_idx) == idx, "decoder layer_idx sequence is non-contiguous")
                ltype = getattr(layer, "layer_type", None)
                if ltype == "full_attention":
                    attn = getattr(layer, "self_attn", None)
                    require(attn is not None and type(attn).__name__ == "Qwen4ExpQSAAttention",
                            f"full_attention layer {idx} lacks Qwen4ExpQSAAttention")
                    qsa_layers.append(attn)
                elif ltype == "linear_attention":
                    require(hasattr(layer, "linear_attn"),
                            f"linear_attention layer {idx} lacks GDN linear_attn")
                else:
                    raise ValueError(f"unsupported Qwen4ExpDecoderLayer layer_type: {ltype!r}")
        else:
            qsa_layers = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpQSAAttention"]
        require(bool(qsa_layers), "model must expose at least one Qwen4ExpQSAAttention layer")
        self._qsa_layers = tuple(qsa_layers)

        self._tp_size, self._tp_device_group, self._tp_control_group = self._resolve_tp_groups()
        if getattr(self, "model_runner", None) is not None:
            require(getattr(self.model_runner, "batch_sharder", None) is None,
                    "live Mean-Slot protocol does not permit batch-sharded sampling")

        total_heads_set = set()
        for qsa in self._qsa_layers:
            local_h = int(qsa.num_heads)
            total_h = int(getattr(qsa, "total_num_heads", local_h * self._tp_size))
            require(local_h * self._tp_size == total_h,
                    "Qwen4ExpQSAAttention head partition disagrees with TP world size")
            total_heads_set.add(total_h)
        require(len(total_heads_set) == 1, "Qwen4ExpQSAAttention layers disagree on total_num_heads")
        self._qsa_total_heads = next(iter(total_heads_set))

        self._live_rt = live_runtime(self._live_ple)
        store = self._live_rt.store
        require(not store.initialized, "live store was initialized prematurely")
        store.initialized = True
        self._live_parameters = tuple((p, p._version) for p in model.parameters())
        self._readonly_slots: set[str] = {"empty"} if "empty" in store.slots else set()

        self._live_writer: MeanSlotLiveWriter | None = None
        self._live_memories: dict[str, Any] = {}
        if self.rank == 0:
            injected = getattr(self, "_injected_live_writer", None)
            if injected is not None:
                require(isinstance(injected, MeanSlotLiveWriter),
                        "_injected_live_writer must be a MeanSlotLiveWriter")
                self._live_writer = injected
            else:
                require(isinstance(writer_spec, dict),
                        "Rank 0 initialization requires writer_spec with calibration_dir and checkpoint_path")
                self._live_writer = MeanSlotLiveWriter.from_artifacts(
                    calibration_dir=writer_spec["calibration_dir"],
                    checkpoint_path=writer_spec["checkpoint_path"],
                    online_config=writer_spec.get("online_config"),
                    device=self.device,
                    expected_checkpoint_sha256=writer_spec.get("checkpoint_sha256"),
                )
            require(
                self._live_writer.prefix_ids == store.prefix_ids
                and self._live_writer.vocab_size == store.vocab_size
                and self._live_writer.layout == store.layout,
                "MeanSlotLiveWriter prefix_ids/vocab_size/layout differ from live binding",
            )
            self._live_memories = {
                name: self._live_writer.empty_memory(self.device)
                for name in store.slots
                if name not in self._readonly_slots
            }

        self._live_calls: list[dict[str, Any]] = []
        self._pending_support: dict[str, Any] | None = None
        self._live_handles = []
        self._qsa_restores = []

        backbone_sig = inspect.signature(self._live_backbone.forward)

        def before_backbone(module, args, kwargs):
            active = self._live_rt.store.active
            require(active is not None, "unregistered live vLLM model forward")
            bound = backbone_sig.bind(*args, **kwargs).arguments
            row = {
                key: bound[key].detach().clone()
                for key in ("input_ids", "positions", "query_start_loc", "ngram_context")
            }
            row["qsa_layers"] = []
            self._live_calls.append(row)

        def after_backbone(module, args, kwargs, output):
            active = self._live_rt.store.active
            if active is not None and active["kind"] == "support":
                require(
                    isinstance(output, torch.Tensor) and output.ndim == 2
                    and output.shape[1] == 2560
                    and output.dtype in (torch.bfloat16, torch.float32),
                    "Qwen4ExpModel support output must be [T, 2560] BF16/FP32",
                )
                self._live_calls[-1]["hidden"] = output.detach().clone()

        def observe_ple(ple, ids, native_ids, base, qsl, context):
            row = self._live_calls[-1]
            row["native_ids"] = native_ids.detach().clone()
            active = self._live_rt.store.active
            if active is not None and active["kind"] == "support" and self.rank == 0:
                row["base_embeddings"] = base.detach().clone()
            row["metadata"] = _try_forward_metadata(getattr(ple, "prefix", ""))

        self._live_handles.append(
            self._live_backbone.register_forward_pre_hook(before_backbone, with_kwargs=True)
        )
        self._live_handles.append(
            self._live_backbone.register_forward_hook(after_backbone, with_kwargs=True)
        )
        self._live_rt.observer = observe_ple

        for qsa_idx, qsa_mod in enumerate(self._qsa_layers):
            orig_run_qsa = qsa_mod._run_qsa
            existed = "_run_qsa" in qsa_mod.__dict__
            prior_attr = qsa_mod.__dict__.get("_run_qsa")
            self._qsa_restores.append((qsa_mod, existed, prior_attr))

            def wrapped_run_qsa(
                module,
                projected_qk,
                positions,
                query,
                key,
                value,
                output,
                output_gate,
                *,
                _orig=orig_run_qsa,
                _qsa_idx=qsa_idx,
            ):
                active = self._live_rt.store.active
                result = _orig(projected_qk, positions, query, key, value, output, output_gate)
                if active is not None and active["kind"] == "support":
                    num_tokens = len(active["input_ids"])
                    require(query.shape[0] >= num_tokens and key.shape[0] >= num_tokens,
                            "QSA Q/K token length is shorter than active support block")
                    selected = None
                    topk_buf = getattr(module, "topk_indices_buffer", None)
                    has_sparse_indexer = getattr(module, "indexer", None) is not None
                    has_packed_topk = (
                        isinstance(topk_buf, torch.Tensor)
                        and topk_buf.ndim == 2
                        and topk_buf.numel() > 0
                        and getattr(module, "_topk_populated", True)
                    )
                    if has_sparse_indexer or has_packed_topk:
                        require(
                            isinstance(topk_buf, torch.Tensor)
                            and topk_buf.ndim == 2
                            and topk_buf.shape[0] >= num_tokens
                            and topk_buf.shape[1] >= 2,
                            "sparse QSA layer lacks a valid 2D topk_indices_buffer",
                        )
                        selected = topk_buf[:num_tokens]
                    probs = qsa_local_head_probabilities(
                        query[:num_tokens],
                        key[:num_tokens],
                        scaling=float(module.scaling),
                        selected=selected,
                    )
                    self._live_calls[-1]["qsa_layers"].append((_qsa_idx, probs))
                return result

            qsa_mod._run_qsa = types.MethodType(wrapped_run_qsa, qsa_mod)

        self._live_check()
        return {
            "rank": self.rank,
            "tp_size": self._tp_size,
            "protocol": LIVE_PROTOCOL,
            "binding_sha256": os.environ.get(BINDING_SHA_ENV),
            "qsa_layer_count": len(self._qsa_layers),
            "qsa_total_heads": self._qsa_total_heads,
            "prefix_ids": list(store.prefix_ids),
            "slots": sorted(store.slots),
            "cache_dtype": str(self._live_ple.kv_cache[0].dtype)
            if self._live_ple.kv_cache[0].numel()
            else str(self._live_ple.get_state_dtype()[0]),
            "quiescent": self._vllm_idle(),
        }

    def mean_slot_live_frame_support(self, body_tokens: list[int]) -> dict[str, Any]:
        self._live_check()
        store = self._live_rt.store
        framed = frame_support_block(
            body_tokens,
            prefix_ids=store.prefix_ids,
            vocab_size=store.vocab_size,
        )
        return {
            "prefix_ids": list(framed.prefix_ids),
            "body_tokens": list(framed.body_tokens),
            "input_ids": list(framed.input_ids),
            "prefix_length": framed.prefix_length,
            "body_length": framed.body_length,
            "frame_sha256": framed.frame_sha256,
        }

    def mean_slot_live_begin(
        self,
        slot: str,
        kind: str,
        request_id: str,
        epoch: int,
        input_ids: list[int],
    ) -> dict[str, Any]:
        self._live_check()
        require(
            self._vllm_idle() and not self._live_calls and self._pending_support is None,
            "previous request or pending support commit is still active",
        )
        if kind == "support":
            require(slot not in self._readonly_slots,
                    f"slot {slot!r} is read-only and cannot accept support writes")
        started = self._live_rt.store.begin(slot, kind, request_id, epoch, input_ids)
        return {"rank": self.rank, **started}

    def mean_slot_live_finish(self) -> dict[str, Any]:
        self._live_check()
        require(self._vllm_idle(), "vLLM scheduler has not released the completed request")
        store = self._live_rt.store
        active = store.active
        rows = self._live_calls
        require(active is not None and bool(rows), "active live request produced no model forward")
        first = rows[0]
        n = len(active["input_ids"])
        eos_id = int(self._live_ple.ple_embedding.eos_token_id)
        require(bool(first["ngram_context"].eq(eos_id).all()),
                "fresh request inherited non-EOS PLE n-gram context")
        meta = first.get("metadata")
        if meta is not None:
            require(
                isinstance(meta["has_initial_states_p"], torch.Tensor)
                and not bool(meta["has_initial_states_p"].any()),
                "fresh request reused stale PLE short-conv prefill state",
            )
        if active["kind"] == "support":
            require(len(rows) == 1, "support request must execute exactly one prefill forward and zero decodes")
            ids = first["input_ids"].reshape(-1).detach().cpu().tolist()
            require(
                ids == active["input_ids"]
                and _matches_contiguous_positions(first["positions"], 0, n)
                and _is_single_request_qsl(first["query_start_loc"], n),
                "request did not begin with one complete fresh prefill from position 0",
            )
            if meta is not None:
                require(
                    meta["num_prefills"] == 1
                    and meta["num_prefill_tokens"] == n
                    and meta["num_decodes"] == 0
                    and meta["num_decode_tokens"] == 0,
                    "fresh support request metadata disagrees with single prefill",
                )
            require("hidden" in first and first["hidden"].shape == (n, 2560),
                    "support prefill did not capture [T, 2560] pre-head hidden states")
            seen_qsa = [idx for idx, _ in first["qsa_layers"]]
            require(seen_qsa == list(range(len(self._qsa_layers))),
                    "support prefill did not observe all Qwen4ExpQSAAttention layers in order")
            self._pending_support = {
                "framed": active["framed"],
                "hidden": first["hidden"][None, :, :] if self.rank == 0 else None,
                "native_ids": first["native_ids"][None, :, :],
                "base_embeddings": first["base_embeddings"][None, :, :] if self.rank == 0 else None,
                "qsa_probs": [probs for _, probs in first["qsa_layers"]],
            }
        else:
            cursor = 0
            observed_prompt: list[int] = []
            for call_idx, call in enumerate(rows):
                call_ids = call["input_ids"].reshape(-1).detach().cpu().tolist()
                m = len(call_ids)
                require(
                    m >= 1
                    and _matches_contiguous_positions(call["positions"], cursor, m)
                    and _is_single_request_qsl(call["query_start_loc"], m),
                    "request did not begin with one complete fresh prefill from position 0"
                    if call_idx == 0
                    else "subsequent query forward is not a contiguous step of the active request",
                )
                call_meta = call.get("metadata")
                if cursor < n:
                    require(cursor + m <= n, "query prefill step crossed prompt boundary into decode")
                    observed_prompt.extend(call_ids)
                    if call_meta is not None:
                        require(
                            call_meta["num_prefills"] == 1
                            and call_meta["num_prefill_tokens"] == m
                            and call_meta["num_decodes"] == 0
                            and call_meta["num_decode_tokens"] == 0,
                            "query prefill metadata disagrees with token count",
                        )
                else:
                    require(m == 1, "query decode forward must advance one token per step")
                    if call_meta is not None:
                        require(
                            call_meta["num_prefills"] == 0
                            and call_meta["num_prefill_tokens"] == 0
                            and call_meta["num_decodes"] == 1
                            and call_meta["num_decode_tokens"] == 1,
                            "query decode metadata disagrees with single-token decode step",
                        )
                cursor += m
            require(
                observed_prompt == active["input_ids"],
                "request did not begin with one complete fresh prefill from position 0",
            )
        finished = store.finish()
        self._live_calls = []
        result = {
            "rank": self.rank,
            "forward_calls": len(rows),
            "native_ids_sha256": _tensor_sha256(first["native_ids"]),
            **finished,
        }
        if finished["kind"] == "support" and self.rank == 0:
            result["hidden_sha256"] = _tensor_sha256(self._pending_support["hidden"])
        return result

    def mean_slot_live_commit(self) -> dict[str, Any]:
        self._live_check()
        require(self._vllm_idle(), "cannot commit support write while vLLM scheduler is active")
        store = self._live_rt.store
        require(
            store.active is None and store.pending is not None and self._pending_support is not None,
            "mean_slot_live_commit requires one finished pending support request",
        )
        pending_req = store.pending
        slot = pending_req["slot"]
        support_data = self._pending_support
        framed = support_data["framed"]

        # 1. Collective VocabParallelEmbedding lookup across all TP ranks for E[body_tokens].
        with torch.inference_mode(False), torch.no_grad():
            body_ids_tensor = torch.tensor(
                list(framed.body_tokens), dtype=torch.long, device=self.device,
            )
            body_embeddings = self._live_backbone.embed_tokens(body_ids_tensor).detach().float()
            require(
                body_embeddings.shape == (framed.body_length, 2560)
                and bool(torch.isfinite(body_embeddings).all()),
                "collective embed_tokens returned invalid shape or nonfinite values",
            )

            # 2. Gather per-layer [local_q_heads, T, T] QSA probabilities in exact TP rank/head order.
            per_layer_gathered = [
                self._tp_all_gather_qsa_layer(layer_probs)
                for layer_probs in support_data["qsa_probs"]
            ]

            header: dict[str, Any] | None = None
            tensors: dict[str, Tensor] | None = None
            next_mem: Any = None
            if self.rank == 0:
                per_rank_layers = [
                    [per_layer_gathered[layer_i][r] for layer_i in range(len(self._qsa_layers))]
                    for r in range(self._tp_size)
                ]
                summed_attention = assemble_tp_attention_sum(
                    per_rank_layers,
                    expected_layers=len(self._qsa_layers),
                    expected_total_heads=self._qsa_total_heads,
                    expected_length=framed.total_length,
                    device=self.device,
                )
                assert self._live_writer is not None
                next_mem, snapshot, diag = self._live_writer.apply_support(
                    self._live_memories[slot],
                    framed=framed,
                    hidden=support_data["hidden"],
                    native_ids=support_data["native_ids"],
                    base_embeddings=support_data["base_embeddings"],
                    summed_attention=summed_attention,
                    body_input_embeddings=body_embeddings,
                    slot_name=slot,
                    epoch=pending_req["epoch"],
                )
                tensors = snapshot.export_tensors()
                header = {
                    "slot": slot,
                    "epoch": diag["epoch"],
                    "request_id": pending_req["request_id"],
                    "previous_identity": pending_req["previous_identity"],
                    "content_sha256": snapshot.content_sha256,
                    "identity": snapshot.identity,
                    "diagnostics": diag,
                    "shapes": {name: list(val.shape) for name, val in tensors.items()},
                }

            # 3. Broadcast new effective two-bank snapshot from Rank 0 to all TP ranks.
            header = self._tp_broadcast_object(header)
            assert header is not None
            tensor_order = (
                ("native_rows", torch.int64),
                ("native_values", torch.float32),
                ("unigram_rows", torch.int64),
                ("unigram_values", torch.float32),
            )
            if self.rank != 0:
                tensors = {
                    name: torch.empty(header["shapes"][name], dtype=dtype, device=self.device)
                    for name, dtype in tensor_order
                }
            assert tensors is not None
            for name, _ in tensor_order:
                if tensors[name].numel() > 0:
                    self._tp_broadcast_tensor(tensors[name])

            rebuilt = FrozenMeanSlotVLLMSnapshot.from_tensors(
                native_rows=tensors["native_rows"],
                native_values=tensors["native_values"],
                unigram_rows=tensors["unigram_rows"],
                unigram_values=tensors["unigram_values"],
                layout=store.layout,
                vocab_size=store.vocab_size,
                identity=header["identity"],
                source_kind="online_memory",
                device=self.device,
            )
            require(rebuilt.content_sha256 == header["content_sha256"],
                    "TP worker broadcast corrupted two-bank snapshot tensors")
            rec = store.slots[slot]
            require(
                header["slot"] == slot
                and header["epoch"] == rec.epoch + 1
                and header["request_id"] == pending_req["request_id"]
                and header["previous_identity"] == rec.identity_sha256,
                "broadcast commit header disagrees with local pending support request",
            )
            pre_commit = {
                "slot": header["slot"],
                "epoch": header["epoch"],
                "request_id": header["request_id"],
                "previous_identity": header["previous_identity"],
                "content_sha256": rebuilt.content_sha256,
            }
            pre_reports = self._tp_all_gather_objects(pre_commit)
            require(all(rep == pre_reports[0] for rep in pre_reports),
                    "TP workers diverged before Mean-Slot commit")

            # 4. Publish new slot snapshot and Rank-0 OnlineMemory together after TP verification.
            committed = store.adopt_committed_snapshot(
                slot=header["slot"],
                epoch=header["epoch"],
                request_id=header["request_id"],
                previous_identity=header["previous_identity"],
                snapshot=rebuilt,
            )
            if self.rank == 0:
                assert next_mem is not None
                self._live_memories[slot] = next_mem
            self._pending_support = None

        self._live_check()
        return {"rank": self.rank, "diagnostics": header["diagnostics"], **committed}

    def mean_slot_live_reset_slot(self, slot: str, discard_pending: bool = False) -> dict[str, Any]:
        self._live_check()
        require(self._vllm_idle(), "cannot reset slot while scheduler is active")
        store = self._live_rt.store
        if self._pending_support is not None:
            require(
                discard_pending and store.pending is not None and store.pending.get("slot") == slot,
                "cannot reset slot while pending commit is active",
            )
        if slot == "empty":
            raise ValueError("reserved 'empty' baseline slot cannot be reset or modified")
        status = store.reset_slot(slot, discard_pending=discard_pending)
        if discard_pending:
            self._pending_support = None
        self._readonly_slots.discard(slot)
        if self.rank == 0 and self._live_writer is not None:
            self._live_memories[slot] = self._live_writer.empty_memory(self.device)
        reports = self._tp_all_gather_objects(status)
        require(all(rep == reports[0] for rep in reports), "TP workers diverged after slot reset")
        return {"rank": self.rank, **status}

    def mean_slot_live_export_snapshot(self, slot: str, output_path: str) -> dict[str, Any]:
        self._live_check()
        require(self._vllm_idle() and self._pending_support is None,
                "cannot export snapshot while scheduler or pending commit is active")
        store = self._live_rt.store
        require(slot in store.slots, f"unknown live slot {slot!r}")
        rec = store.slots[slot]
        state_view = {
            "epoch": rec.epoch,
            "identity_sha256": rec.identity_sha256,
            "content_sha256": rec.snapshot.content_sha256,
        }
        reports = self._tp_all_gather_objects(state_view)
        require(all(rep == reports[0] for rep in reports),
                "TP workers disagree on slot state before snapshot export")
        receipt = None
        if self.rank == 0:
            if slot in self._live_memories and slot not in self._readonly_slots:
                receipt = save_vllm_snapshot(
                    output_path,
                    memory=self._live_memories[slot],
                    layout=store.layout,
                    vocab_size=store.vocab_size,
                    identity=rec.snapshot.identity,
                )
            else:
                receipt = save_vllm_snapshot(output_path, snapshot=rec.snapshot)
            require(receipt["content_sha256"] == rec.snapshot.content_sha256,
                    "exported snapshot content_sha256 differs from live GPU snapshot")
        receipt = self._tp_broadcast_object(receipt)
        return {"rank": self.rank, "slot": slot, "epoch": rec.epoch, **receipt}

    def mean_slot_live_load_snapshot(
        self,
        slot: str,
        snapshot_path: str,
        expected_sha256: str,
        epoch: int = 0,
    ) -> dict[str, Any]:
        self._live_check()
        require(self._vllm_idle() and self._pending_support is None,
                "cannot load snapshot while scheduler or pending commit is active")
        require(slot != "empty", "reserved 'empty' baseline slot cannot load a non-empty snapshot")
        store = self._live_rt.store
        snap = load_vllm_snapshot(
            snapshot_path,
            expected_sha256=expected_sha256,
            expected_layout=store.layout,
            expected_vocab_size=store.vocab_size,
            device=self.device,
        )
        status = store.load_external_snapshot(slot, snap, epoch=epoch)
        # Effective snapshots omit exposure ledgers; mark slot read-only until reset_slot().
        self._readonly_slots.add(slot)
        if self.rank == 0:
            self._live_memories.pop(slot, None)
        reports = self._tp_all_gather_objects(status)
        require(all(rep == reports[0] for rep in reports),
                "TP workers diverged after loading external snapshot")
        return {"rank": self.rank, "readonly_until_reset": True, **status}

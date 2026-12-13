"""Live request-bound two-bank Mean-Slot reading and writing inside vLLM 0.30.0.

Architecture:
  * Every TP worker holds identical FrozenMeanSlotVLLMSnapshot tables per named
    trajectory slot so query decoding runs with full KV, GDN, and FP32 PLE
    short-convolution caches and zero per-step cross-rank memory collectives.
  * During a "support" request (framed as prefix_ids + body_tokens, length <= 131):
      - The leading prefix_ids positions use address_mask=False (both native and
        unigram memory reads return 0.0, matching NativeTrainingBackend._source_frame).
      - Each TP worker records its local post-norm, post-RoPE QSA query/key head
        attention probabilities [local_q_heads, T, T] in FP32 without altering the
        vLLM sparse attention kernel.
      - At commit time, TP workers collectively look up unshifted E[body_tokens]
        through VocabParallelEmbedding, gather per-layer head probabilities to
        Rank 0 in exact head order 0..H_q-1 (preserving TP=1 summation order),
        execute SourceFeatures -> CalibratedCaps -> TwoBankWriter -> OnlineMemory,
        and broadcast the new four-tensor effective snapshot to all TP workers.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .array_priors import ArrayPriorArtifact, ArrayPriorMapping
from .calibration import online_settings
from .layout import PLELayout
from .model import MeanSlotAddons
from .native_capture import NativeBaseObservation
from .online import BudgetPopulation, OnlineMemory, OnlinePolicy
from .priors import PriorContract
from .source_features import SourceFeatures
from .state import StateCapConfig, StateCapPolicy
from .successor import InputSuccessorObservation
from .vllm_ple import (
    PROTOCOL as SPLIT_PLE_PROTOCOL,
    assert_prefix_caching_disabled,
    current_binding,
    split_cached_body,
    split_enabled,
    validate_vllm_ple_layer,
)
from .vllm_snapshot import (
    DEFAULT_VOCAB_SIZE,
    FrozenMeanSlotVLLMSnapshot,
    _canonical_json,
    _canonical_sha256,
    _file_sha256,
    _tensor_sha256,
    coerce_ple_layout,
    load_vllm_snapshot,
    save_vllm_snapshot,
)

LIVE_PROTOCOL = "qwen38_mean_slot_vllm_live"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class FramedSupportBlock:
    prefix_ids: tuple[int, ...]
    body_tokens: tuple[int, ...]
    input_ids: tuple[int, ...]
    frame_sha256: str

    @property
    def prefix_length(self) -> int:
        return len(self.prefix_ids)

    @property
    def body_length(self) -> int:
        return len(self.body_tokens)

    @property
    def total_length(self) -> int:
        return len(self.input_ids)

    def masks(self, device: torch.device | str) -> tuple[Tensor, Tensor, Tensor]:
        dev = torch.device(device)
        address = torch.zeros(self.total_length, dtype=torch.bool, device=dev)
        address[self.prefix_length:] = True
        return address, address.clone(), address.clone()


def frame_support_block(
    body_tokens: Sequence[int],
    *,
    prefix_ids: Sequence[int],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_block_tokens: int = 128,
) -> FramedSupportBlock:
    """Prepend the calibrated Mean-Slot template prefix to one <=128-token body block."""
    require(type(vocab_size) is int and vocab_size > 0, "vocab_size must be positive int")
    require(type(max_block_tokens) is int and 1 <= max_block_tokens <= 128,
            "max_block_tokens must lie in [1, 128]")
    prefix = tuple(prefix_ids)
    body = tuple(body_tokens)
    require(len(prefix) >= 1 and all(type(t) is int and 0 <= t < vocab_size for t in prefix),
            "prefix_ids must be nonempty valid token IDs")
    require(1 <= len(body) <= max_block_tokens
            and all(type(t) is int and 0 <= t < vocab_size for t in body),
            f"body_tokens must contain 1..{max_block_tokens} valid token IDs")
    full = prefix + body
    sha = _canonical_sha256({
        "prefix_ids": list(prefix),
        "body_tokens": list(body),
        "vocab_size": vocab_size,
    })
    return FramedSupportBlock(prefix, body, full, sha)


def _blocked_mask_from_qsa_packed(selected: Tensor, length: int, device: torch.device) -> Tensor:
    """Convert vLLM QSA packed top-k buffer [T, W] (trailing column = count) to [T, T] blocked mask."""
    require(
        isinstance(selected, Tensor) and selected.ndim == 2
        and selected.shape[0] == length and selected.shape[1] >= 2
        and selected.dtype in (torch.int32, torch.int64)
        and selected.device == device,
        "QSA packed selection buffer must be int32/int64 [T, W>=2] on the query device",
    )
    width = selected.shape[1] - 1
    counts = selected[:, -1].to(dtype=torch.int64)
    require(bool(((counts >= 1) & (counts <= width)).all()),
            "QSA packed selection row counts must lie in [1, W-1]")
    indices = selected[:, :-1].to(dtype=torch.int64)
    valid_entries = torch.arange(width, device=device)[None, :] < counts[:, None]
    active_indices = indices[valid_entries]
    require(bool(((active_indices >= 0) & (active_indices < length)).all()),
            "QSA selected key index lies outside [0, T)")
    blocked = torch.ones((length, length), dtype=torch.bool, device=device)
    safe_indices = torch.where(valid_entries, indices.clamp(0, length - 1), 0)
    row_ids = torch.arange(length, device=device)[:, None].expand(length, width)
    blocked[row_ids[valid_entries], safe_indices[valid_entries]] = False
    causal = torch.ones((length, length), dtype=torch.bool, device=device).triu(1)
    require(not bool((~blocked & causal).any()),
            "QSA selection mask included a future non-causal key")
    require(bool((~blocked).any(dim=-1).all()),
            "QSA selection mask left an empty attention row")
    return blocked


@torch.no_grad()
def qsa_local_head_probabilities(
    query: Tensor,
    key: Tensor,
    *,
    scaling: float,
    selected: Tensor | None = None,
) -> Tensor:
    """Compute [local_q_heads, T, T] FP32 softmax probabilities from post-RoPE Q/K."""
    require(
        isinstance(query, Tensor) and isinstance(key, Tensor)
        and query.layout == torch.strided and key.layout == torch.strided
        and query.ndim == 3 and key.ndim == 3
        and query.shape[0] == key.shape[0] and query.shape[0] >= 1
        and query.shape[2] == key.shape[2] and query.shape[2] >= 1
        and query.device == key.device
        and query.dtype == key.dtype
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32),
        "QSA capture requires aligned floating [T, H, D] query and key",
    )
    length, q_heads, _ = query.shape
    kv_heads = key.shape[1]
    require(q_heads >= 1 and kv_heads >= 1 and q_heads % kv_heads == 0,
            "local query heads must be a positive multiple of local KV heads")
    require(type(scaling) in (int, float) and math.isfinite(scaling) and scaling > 0,
            "scaling must be positive finite")
    require(bool(torch.isfinite(query).all()) and bool(torch.isfinite(key).all()),
            "QSA Q/K contains nonfinite values")
    device = query.device
    if selected is None:
        blocked = torch.ones((length, length), dtype=torch.bool, device=device).triu(1)
    else:
        blocked = _blocked_mask_from_qsa_packed(selected, length, device)
    with torch.autocast(device_type=device.type, enabled=False):
        q = query.detach().permute(1, 0, 2)
        k = key.detach().permute(1, 0, 2).repeat_interleave(q_heads // kv_heads, dim=0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * float(scaling)
        scores = scores.masked_fill(blocked[None, :, :], -torch.inf)
        probs = scores.softmax(dim=-1, dtype=torch.float32)
    require(bool(torch.isfinite(probs).all()), "QSA probability matrix is nonfinite")
    return probs


@torch.no_grad()
def assemble_tp_attention_sum(
    per_rank_layers: Sequence[Sequence[Tensor]],
    *,
    expected_layers: int,
    expected_total_heads: int,
    expected_length: int,
    device: torch.device | str,
) -> Tensor:
    """Reconstruct exact head-major, layer-ordered [1, T, T] FP32 summed attention."""
    require(len(per_rank_layers) >= 1, "at least one TP rank observation is required")
    require(all(len(rank_obs) == expected_layers for rank_obs in per_rank_layers),
            "TP ranks observed different QSA layer counts")
    target = torch.device(device)
    total: Tensor | None = None
    for layer_idx in range(expected_layers):
        shards = [rank_obs[layer_idx].to(device=target, dtype=torch.float32)
                  for rank_obs in per_rank_layers]
        for shard in shards:
            require(shard.ndim == 3 and shard.shape[1:] == (expected_length, expected_length),
                    "QSA layer shard shape disagrees with support frame length")
        full_heads = torch.cat(shards, dim=0)
        require(full_heads.shape[0] == expected_total_heads,
                "concatenated TP attention heads differ from expected_total_heads")
        layer_sum = full_heads.sum(dim=0, keepdim=True)
        total = layer_sum if total is None else total + layer_sum
    require(total is not None and bool(torch.isfinite(total).all()),
            "assembled attention sum is empty or nonfinite")
    return total


class TokenUnigramCaps:
    """Direct token-ID equivalent of calibration.CalibratedCaps without EncodedSource wrapper."""

    def __init__(self, prior: ArrayPriorArtifact | Mapping[Any, float], c_max: float, epsilon: float):
        self.prior = prior
        self.c_max = float(c_max)
        self.epsilon = float(epsilon)
        require(math.isfinite(self.c_max) and self.c_max > 0
                and math.isfinite(self.epsilon) and self.epsilon > 0,
                "c_max and epsilon must be positive finite")

    def __call__(self, write_token_ids: Tensor) -> dict[str, Tensor | None]:
        require(write_token_ids.ndim == 1 and write_token_ids.dtype == torch.long,
                "write_token_ids must be 1D int64")
        if hasattr(self.prior, "lookup_batch"):
            probs = self.prior.lookup_batch("unigram", write_token_ids.detach().cpu().numpy())
            prob = torch.as_tensor(np.asarray(probs).copy(), dtype=torch.float64, device=write_token_ids.device)
        else:
            vals = [float(self.prior["unigram", int(tok)]) for tok in write_token_ids.detach().cpu().tolist()]
            prob = torch.tensor(vals, dtype=torch.float64, device=write_token_ids.device)
        full_c = torch.full_like(prob, self.c_max)
        cap = torch.minimum(full_c, torch.where(prob > 0, self.epsilon / prob, full_c))
        return {"native_caps": None, "unigram_caps": cap.float()}


class MeanSlotLiveWriter:
    """Rank-0 frozen Mean-Slot writer, pooling, priors, and OnlinePolicy execution."""

    def __init__(
        self,
        *,
        addons: MeanSlotAddons,
        policy: OnlinePolicy,
        prior_probabilities: Mapping[Any, float],
        prior_contract_sha256: str,
        caps_provider: Callable[[Tensor], Mapping[str, Tensor | None]] | None,
        prefix_ids: Sequence[int],
        layout: PLELayout,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        prior_resource: Any = None,
        checkpoint_sha256: str | None = None,
    ) -> None:
        require(isinstance(addons, MeanSlotAddons) and not addons.training,
                "MeanSlotLiveWriter requires MeanSlotAddons in eval mode")
        require(not any(p.requires_grad for p in addons.parameters()),
                "MeanSlotLiveWriter requires frozen MeanSlotAddons parameters")
        require(isinstance(policy, OnlinePolicy) and policy.readout == "mean_slot"
                and policy.kappa == 1024.0
                and policy.frequency_contract_sha256 == prior_contract_sha256,
                "online policy contract does not match priors")
        self.addons = addons
        self.policy = policy
        self.priors = prior_probabilities
        self.prior_contract_sha256 = prior_contract_sha256
        self.caps_provider = caps_provider
        self.prefix_ids = tuple(int(t) for t in prefix_ids)
        self.layout = coerce_ple_layout(layout)
        self.vocab_size = int(vocab_size)
        self._prior_resource = prior_resource
        self.checkpoint_sha256 = checkpoint_sha256
        self._param_guard = tuple((p, p._version) for p in addons.parameters())

    def check(self) -> None:
        require(
            not self.addons.training
            and all(p._version == ver and not p.requires_grad and p.grad is None
                    for p, ver in self._param_guard),
            "frozen MeanSlotAddons parameters changed",
        )

    def close(self) -> None:
        if self._prior_resource is not None and callable(getattr(self._prior_resource, "close", None)):
            self._prior_resource.close()

    def empty_memory(self, device: torch.device | str) -> OnlineMemory:
        return OnlineMemory.empty(self.policy, device=device)

    @classmethod
    def from_artifacts(
        cls,
        *,
        calibration_dir: str | Path,
        checkpoint_path: str | Path,
        online_config: Mapping[str, Any] | None = None,
        device: torch.device | str = "cpu",
        expected_checkpoint_sha256: str | None = None,
    ) -> MeanSlotLiveWriter:
        """Load calibrated priors/pool.pt and trained MeanSlotAddons from final.pt or state_dict."""
        cal_root = Path(calibration_dir).resolve()
        ckpt_file = Path(checkpoint_path).resolve()
        require(cal_root.is_dir() and ckpt_file.is_file() and not ckpt_file.is_symlink(),
                "calibration_dir and checkpoint_path must exist")
        ckpt_sha = _file_sha256(ckpt_file)
        if expected_checkpoint_sha256 is not None:
            require(ckpt_sha == expected_checkpoint_sha256.lower(),
                    "writer checkpoint SHA256 mismatch")
        manifest = json.loads((cal_root / "calibration.json").read_bytes())
        require(manifest.get("schema") == "qwen38_native_calibration"
                and manifest.get("status") == "complete",
                "incomplete native calibration.json")
        pool_path = cal_root / "pool.pt"
        require(_file_sha256(pool_path) == manifest["files"]["pool.pt"],
                "calibration pool.pt SHA256 mismatch")
        pool_payload = torch.load(pool_path, map_location="cpu", weights_only=True)
        require(pool_payload["contract_sha256"] == manifest["pool_contract_sha256"],
                "pool.pt contract_sha256 mismatch")
        prior_info = manifest["prior"]
        prior_contract = PriorContract.from_state_dict(prior_info["contract"])
        prior_artifact = ArrayPriorArtifact.load(
            cal_root / "priors",
            expected_contract=prior_contract,
            expected_artifact_sha256=prior_info["sha256"],
        )
        try:
            saved = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            if isinstance(saved, dict) and saved.get("schema") == "native_collective_training":
                rank_payloads = saved.get("rank_payloads", [])
                require(len(rank_payloads) == 4, "collective checkpoint requires 4 rank_payloads")
                state_dict = rank_payloads[0]["module"]
                for peer in rank_payloads[1:]:
                    require(
                        peer["module"].keys() == state_dict.keys()
                        and all(torch.equal(peer["module"][k], state_dict[k]) for k in state_dict),
                        "collective checkpoint ranks disagree on MeanSlotAddons weights",
                    )
                resolved_online = online_settings(
                    online_config if online_config is not None else saved["config"]
                )
            elif isinstance(saved, dict):
                state_dict = saved.get("module", saved)
                require(online_config is not None,
                        "standalone state_dict checkpoint requires explicit online_config")
                resolved_online = online_settings(online_config)
            else:
                raise ValueError("unsupported checkpoint payload type")
            target_device = torch.device(device)
            contract = pool_payload["contract"]
            with torch.inference_mode(False), torch.no_grad():
                features = SourceFeatures(
                    pool_payload["baseline"],
                    pool_payload["kappa_forward_init"],
                    pool_payload["kappa_backward_init"],
                    calibration_identity_sha256=pool_payload["contract_sha256"],
                    capture_identity_sha256=contract.get("capture_identity_sha256"),
                )
                addons = MeanSlotAddons(
                    features,
                    vocab_size=prior_contract.vocab_size,
                    accumulation=resolved_online["accumulation"],
                    seed=17,
                )
                addons.load_state_dict(state_dict, strict=True)
                addons = addons.to(device=target_device, dtype=torch.float32)
                addons.requires_grad_(False).eval()
            policy = OnlinePolicy(
                prior_artifact.sha256,
                (BudgetPopulation("shared", ("native", "unigram"), resolved_online["budget"]),),
                state_caps=StateCapPolicy(
                    native=StateCapConfig("native_relative", resolved_online["native_state_cap"]),
                ),
                readout="mean_slot",
            )
            layout = PLELayout(
                tuple(prior_contract.head_offsets),
                tuple(prior_contract.head_vocab_sizes),
            )
            caps_provider = TokenUnigramCaps(
                prior_artifact,
                c_max=contract["caps"]["c_max"],
                epsilon=contract["caps"]["epsilon"],
            )
            return cls(
                addons=addons,
                policy=policy,
                prior_probabilities=ArrayPriorMapping(prior_artifact),
                prior_contract_sha256=prior_artifact.sha256,
                caps_provider=caps_provider,
                prefix_ids=contract["prefix_ids"],
                layout=layout,
                vocab_size=prior_contract.vocab_size,
                prior_resource=prior_artifact,
                checkpoint_sha256=ckpt_sha,
            )
        except BaseException:
            prior_artifact.close()
            raise

    @torch.no_grad()
    def apply_support(
        self,
        memory: OnlineMemory,
        *,
        framed: FramedSupportBlock,
        hidden: Tensor,
        native_ids: Tensor,
        base_embeddings: Tensor,
        summed_attention: Tensor,
        body_input_embeddings: Tensor,
        slot_name: str = "default",
        epoch: int = 0,
    ) -> tuple[OnlineMemory, FrozenMeanSlotVLLMSnapshot, dict[str, Any]]:
        """Execute one exact Mean-Slot block update and materialize its vLLM snapshot."""
        self.check()
        require(framed.prefix_ids == self.prefix_ids,
                "framed support prefix_ids differ from calibrated writer prefix_ids")
        total_len = framed.total_length
        body_len = framed.body_length
        device = hidden.device
        require(hidden.ndim == 3 and hidden.shape == (1, total_len, 2560)
                and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32),
                "support hidden must be [1, T, 2560]")
        require(native_ids.shape == (1, total_len, 16) and native_ids.device == device,
                "support native_ids must be [1, T, 16] on hidden device")
        require(base_embeddings.shape == (1, total_len, 2560) and base_embeddings.device == device,
                "support base_embeddings must be [1, T, 2560] on hidden device")
        require(summed_attention.shape == (1, total_len, total_len)
                and summed_attention.dtype == torch.float32 and summed_attention.device == device,
                "support summed_attention must be FP32 [1, T, T] on hidden device")
        require(body_input_embeddings.shape == (body_len, 2560)
                and body_input_embeddings.device == device,
                "body_input_embeddings must be [B_len, 2560] on hidden device")
        with torch.inference_mode(False), torch.no_grad():
            ids_2d = torch.tensor([list(framed.input_ids)], dtype=torch.long, device=device)
            addr_1d, write_1d, feat_1d = framed.masks(device)
            address_mask = addr_1d[None, :]
            write_mask = write_1d[None, :]
            feature_mask = feat_1d[None, :]

            nat_ids_i64 = native_ids.to(dtype=torch.int64)
            physical_rows = self.layout.physical_rows(nat_ids_i64, address_mask)
            masked_native_ids = torch.where(address_mask[..., None], nat_ids_i64, 0)
            raw_base = base_embeddings.reshape(1, total_len, 16, 160).float()
            masked_base = torch.where(address_mask[..., None, None], raw_base, 0.0)
            owner_zero = torch.zeros(1, dtype=torch.long, device=device)
            base_obs = NativeBaseObservation(
                base_rows=masked_base,
                native_ids=masked_native_ids,
                physical_rows=physical_rows,
                owner_ids=owner_zero,
                valid_mask=address_mask,
                write_mask=write_mask,
                native_dtype=str(base_embeddings.dtype).removeprefix("torch."),
                lookup_backend="vllm_native_ple",
                mode="evidence",
            )

            emb_full = torch.zeros((1, total_len, 2560), dtype=torch.float32, device=device)
            emb_full[0, framed.prefix_length:] = body_input_embeddings.float()
            successor = InputSuccessorObservation(emb_full, write_mask)

            features = self.addons.features(hidden, feature_mask, summed_attention=summed_attention)
            caps = {"native_caps": None, "unigram_caps": None}
            if self.caps_provider is not None:
                caps = dict(self.caps_provider(ids_2d[write_mask]))
            events = self.addons.writer(
                features, base_obs, ids_2d, memory.memory,
                owner_ids=owner_zero, successor=successor, **caps,
            )
            pop_name = self.policy.populations[0].name
            controller = memory.controllers.get((0, pop_name))
            block_index = controller.ledger.block_count if controller is not None else 0
            require(block_index == epoch, "OnlineMemory block clock differs from live slot epoch")
            applied = memory.apply_block(
                events,
                block_indices={0: block_index},
                prior_probabilities=self.priors,
                prior_contract_sha256=self.prior_contract_sha256,
            )
            next_memory = applied.state
            next_epoch = epoch + 1
            snapshot = FrozenMeanSlotVLLMSnapshot.from_online_memory(
                next_memory,
                layout=self.layout,
                vocab_size=self.vocab_size,
                source_owner_id=0,
                identity={
                    "protocol": LIVE_PROTOCOL,
                    "slot": slot_name,
                    "epoch": next_epoch,
                    "checkpoint_sha256": self.checkpoint_sha256,
                },
                device=device,
            )
            budget_app = applied.budgets[(0, pop_name)]
            diagnostics = {
                "epoch": next_epoch,
                "active_native_rows": len(next_memory.native.rows),
                "active_unigram_rows": len(next_memory.unigram.rows),
                "effective_native_rows": snapshot.native_row_count,
                "effective_unigram_rows": snapshot.unigram_row_count,
                "budget_price_q": float(budget_app.projection.q.detach().cpu()),
                "snapshot_content_sha256": snapshot.content_sha256,
            }
            return next_memory, snapshot, diagnostics


@dataclass
class LiveSlotRecord:
    slot: str
    epoch: int
    snapshot: FrozenMeanSlotVLLMSnapshot
    identity_sha256: str


class MeanSlotLiveStore:
    """Per-worker live slot table enforcing quiescence and read-only query guards."""

    def __init__(
        self,
        layout: PLELayout,
        device: torch.device | str,
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        prefix_ids: Sequence[int] = (248045, 846, 198),
        slots: Sequence[str] = ("default", "empty"),
    ) -> None:
        self.layout = coerce_ple_layout(layout)
        self.device = torch.device(device)
        self.vocab_size = int(vocab_size)
        self.prefix_ids = tuple(int(t) for t in prefix_ids)
        require(bool(slots) and len(set(slots)) == len(slots), "slot names must be nonempty and unique")
        self.slots: dict[str, LiveSlotRecord] = {}
        self.active: dict[str, Any] | None = None
        self.pending: dict[str, Any] | None = None
        self.initialized = False
        for name in slots:
            self._init_empty_slot(name)

    def _slot_identity(self, slot: str, epoch: int, content_sha256: str) -> str:
        return _canonical_sha256({
            "protocol": LIVE_PROTOCOL,
            "slot": slot,
            "epoch": epoch,
            "content_sha256": content_sha256,
        })

    def _init_empty_slot(self, slot: str) -> LiveSlotRecord:
        require(isinstance(slot, str) and bool(slot.strip()), "slot name must be nonblank")
        snap = FrozenMeanSlotVLLMSnapshot.empty(
            layout=self.layout,
            vocab_size=self.vocab_size,
            identity={"protocol": LIVE_PROTOCOL, "slot": slot, "epoch": 0},
            device=self.device,
        )
        rec = LiveSlotRecord(
            slot=slot,
            epoch=0,
            snapshot=snap,
            identity_sha256=self._slot_identity(slot, 0, snap.content_sha256),
        )
        self.slots[slot] = rec
        return rec

    def reset_slot(self, slot: str, *, discard_pending: bool = False) -> dict[str, Any]:
        require(self.initialized and self.active is None,
                "cannot reset slot during an active request")
        if self.pending is not None:
            require(
                discard_pending and self.pending.get("slot") == slot,
                "cannot reset slot while an uncommitted support request is pending",
            )
            self.pending = None
        rec = self._init_empty_slot(slot)
        return {
            "slot": slot,
            "epoch": rec.epoch,
            "identity_sha256": rec.identity_sha256,
            "content_sha256": rec.snapshot.content_sha256,
            "native_rows": 0,
            "unigram_rows": 0,
        }

    def load_external_snapshot(
        self,
        slot: str,
        snapshot: FrozenMeanSlotVLLMSnapshot,
        *,
        epoch: int = 0,
    ) -> dict[str, Any]:
        require(self.initialized and self.active is None and self.pending is None,
                "cannot load snapshot during an active or uncommitted request")
        require(type(epoch) is int and epoch >= 0, "epoch must be nonnegative int")
        require(snapshot.layout == self.layout and snapshot.vocab_size == self.vocab_size,
                "loaded snapshot layout or vocab_size differs from live store")
        placed = snapshot.to(self.device)
        rec = LiveSlotRecord(
            slot=slot,
            epoch=epoch,
            snapshot=placed,
            identity_sha256=self._slot_identity(slot, epoch, placed.content_sha256),
        )
        self.slots[slot] = rec
        return {
            "slot": slot,
            "epoch": rec.epoch,
            "identity_sha256": rec.identity_sha256,
            "content_sha256": placed.content_sha256,
            "native_rows": placed.native_row_count,
            "unigram_rows": placed.unigram_row_count,
        }

    def begin(
        self,
        slot: str,
        kind: str,
        request_id: str,
        expected_epoch: int,
        input_ids: Sequence[int],
    ) -> dict[str, Any]:
        require(self.initialized and self.active is None and self.pending is None,
                "live store is not idle")
        require(slot in self.slots and kind in ("support", "query"),
                "unknown live slot or invalid request kind")
        rec = self.slots[slot]
        require(expected_epoch == rec.epoch, "request expected_epoch differs from slot epoch")
        tokens = [int(x) for x in input_ids]
        require(
            bool(tokens)
            and all(type(orig) is int and 0 <= orig < self.vocab_size for orig in input_ids),
            "request input_ids must be nonempty valid token IDs",
        )
        rec.snapshot.check_intact()
        framed = None
        support_mask = None
        if kind == "support":
            plen = len(self.prefix_ids)
            require(
                len(tokens) > plen and tuple(tokens[:plen]) == self.prefix_ids,
                "support input_ids must begin with the calibrated source prefix_ids",
            )
            framed = frame_support_block(
                tokens[plen:], prefix_ids=self.prefix_ids, vocab_size=self.vocab_size,
            )
            support_mask, _, _ = framed.masks(self.device)
        self.active = {
            "slot": slot,
            "kind": kind,
            "request_id": request_id,
            "epoch": expected_epoch,
            "previous_identity": rec.identity_sha256,
            "input_ids": tokens,
            "input_sha256": _canonical_sha256(tokens),
            "snapshot": rec.snapshot,
            "framed": framed,
            "support_address_mask": support_mask,
        }
        return {
            "slot": slot,
            "kind": kind,
            "request_id": request_id,
            "epoch": expected_epoch,
            "identity_sha256": rec.identity_sha256,
        }

    def lookup(self, input_ids: Tensor, native_ids: Tensor) -> tuple[Tensor, Tensor]:
        require(native_ids.ndim == 2 and native_ids.shape[1] == 16
                and input_ids.ndim == 1 and input_ids.shape[0] == native_ids.shape[0],
                "PLE lookup requires aligned [tokens] input_ids and [tokens, 16] native_ids")
        if not self.initialized:
            zeros = torch.zeros((input_ids.shape[0], 2560), dtype=torch.float32, device=input_ids.device)
            return zeros, zeros.clone()
        require(self.active is not None, "vLLM forward executed without a registered live request")
        current = self.active
        snap: FrozenMeanSlotVLLMSnapshot = current["snapshot"]
        snap.check_intact()
        valid_mask = None
        if current["kind"] == "support":
            mask = current["support_address_mask"]
            require(mask is not None and mask.shape == (input_ids.shape[0],),
                    "support forward token length differs from registered framed block")
            valid_mask = mask
        return (
            snap.lookup_native(native_ids, owner_id=0, valid_mask=valid_mask),
            snap.lookup_unigram(input_ids, owner_id=0, valid_mask=valid_mask),
        )

    def finish(self) -> dict[str, Any]:
        require(self.active is not None, "no active live request to finish")
        current = self.active
        rec = self.slots[current["slot"]]
        rec.snapshot.check_intact()
        require(rec.snapshot is current["snapshot"] and rec.epoch == current["epoch"],
                "live slot mutated during request execution")
        self.active = None
        if current["kind"] == "support":
            self.pending = current
        return {
            key: current[key]
            for key in ("slot", "kind", "request_id", "epoch", "input_sha256", "previous_identity")
        }

    def adopt_committed_snapshot(
        self,
        *,
        slot: str,
        epoch: int,
        request_id: str,
        previous_identity: str,
        snapshot: FrozenMeanSlotVLLMSnapshot,
    ) -> dict[str, Any]:
        require(self.active is None and self.pending is not None,
                "commit requires one finished pending support request")
        current = self.pending
        rec = self.slots[slot]
        require(
            current["slot"] == slot
            and epoch == rec.epoch + 1
            and request_id == current["request_id"]
            and previous_identity == rec.identity_sha256,
            "committed snapshot metadata disagrees with pending support request",
        )
        placed = snapshot.to(self.device)
        placed.check_intact()
        new_identity = self._slot_identity(slot, epoch, placed.content_sha256)
        self.slots[slot] = LiveSlotRecord(
            slot=slot,
            epoch=epoch,
            snapshot=placed,
            identity_sha256=new_identity,
        )
        self.pending = None
        return {
            "slot": slot,
            "epoch": epoch,
            "identity_sha256": new_identity,
            "content_sha256": placed.content_sha256,
            "native_rows": placed.native_row_count,
            "unigram_rows": placed.unigram_row_count,
        }


@dataclass
class MeanSlotLiveRuntime:
    store: MeanSlotLiveStore
    binding_sha256: str
    fp32_weight: Tensor
    fp32_weight_version: int
    parameters: tuple[tuple[Tensor, int], ...]
    layout: PLELayout
    observer: Callable[..., None] | None = None

    def check(self, ple) -> None:
        assert_prefix_caching_disabled(ple)
        require(split_enabled() and current_binding()["mode"] == "live",
                "live Mean-Slot binding is not active")
        require(self.binding_sha256 == current_binding()["_binding_sha256"],
                "live binding SHA256 changed")
        observed = tuple(ple.parameters())
        require(
            len(observed) == len(self.parameters)
            and all(actual is param and param._version == ver
                    for actual, (param, ver) in zip(observed, self.parameters)),
            "frozen live PLE weights changed",
        )
        require(all(not param.requires_grad and param.grad is None for param in observed),
                "frozen live PLE acquired gradients")
        require(self.fp32_weight._version == self.fp32_weight_version,
                "immutable FP32 kv_proj copy changed")
        for rec in self.store.slots.values():
            rec.snapshot.check_intact()


def live_runtime(ple) -> MeanSlotLiveRuntime:
    binding = current_binding()
    require(binding["mode"] == "live", "live_runtime requires mode='live'")
    current = getattr(ple, "_mean_slot_live_runtime", None)
    if current is None:
        layout = binding["_layout"]
        validate_vllm_ple_layer(ple, layout)
        weight = ple.kv_proj.weight
        prefix_ids = tuple(binding.get("prefix_ids", (248045, 846, 198)))
        slots = tuple(binding.get("slots", ("default", "empty")))
        with torch.inference_mode(False), torch.no_grad():
            fp32_weight = weight.detach().float().clone()
            store = MeanSlotLiveStore(
                layout,
                weight.device,
                vocab_size=binding["vocab_size"],
                prefix_ids=prefix_ids,
                slots=slots,
            )
        current = MeanSlotLiveRuntime(
            store=store,
            binding_sha256=binding["_binding_sha256"],
            fp32_weight=fp32_weight,
            fp32_weight_version=fp32_weight._version,
            parameters=tuple((param, param._version) for param in ple.parameters()),
            layout=layout,
        )
        ple._mean_slot_live_runtime = current
    current.check(ple)
    return current


@torch.no_grad()
def live_split_ple_forward(
    ple,
    hidden_states: Tensor,
    input_ids: Tensor,
    query_start_loc: Tensor,
    ngram_context: Tensor,
) -> Tensor:
    rt = live_runtime(ple)
    ids = input_ids.reshape(-1)
    require(ids.shape[0] == hidden_states.shape[0], "live PLE token count mismatch")
    base = ple._dequantize_embeddings(
        ple.ple_embedding(hidden_states, ids, query_start_loc, ngram_context),
        hidden_states.dtype,
    )
    native_ids = ple.ple_embedding.compute_ngram_ids(ids, query_start_loc, ngram_context)
    if rt.observer is not None:
        rt.observer(ple, ids, native_ids, base, query_start_loc, ngram_context)
    native_delta, unigram_delta = rt.store.lookup(ids, native_ids)
    return split_cached_body(
        ple, hidden_states, base, native_delta, rt.fp32_weight,
        unigram_delta=unigram_delta,
    )


def live_runtime_identity(ple) -> dict[str, Any]:
    rt = live_runtime(ple)
    cache = ple.kv_cache[0]
    return {
        "enabled": True,
        "mode": "live",
        "protocol": LIVE_PROTOCOL,
        "precision_protocol": SPLIT_PLE_PROTOCOL,
        "binding_sha256": rt.binding_sha256,
        "initialized": rt.store.initialized,
        "cache_dtype": str(cache.dtype) if cache.numel() else str(ple.get_state_dtype()[0]),
        "slots": {
            name: {
                "epoch": rec.epoch,
                "identity_sha256": rec.identity_sha256,
                "content_sha256": rec.snapshot.content_sha256,
                "native_rows": rec.snapshot.native_row_count,
                "unigram_rows": rec.snapshot.unigram_row_count,
            }
            for name, rec in sorted(rt.store.slots.items())
        },
    }

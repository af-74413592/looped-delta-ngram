"""Source-only successor observations for the Qwen3.8 two-layer writer.

The V7.5 feature rule is reused, but the count namespace is deliberately not
called exact-key equivalent: native counts belong to physical PLE buckets;
unigram counts belong to token IDs. E/U are detached observations, never an
embedding prior in either memory bank and never registered backbone tables.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import torch
from torch import Tensor


@dataclass(frozen=True)
class SuccessorConfig:
    mode: str = "none"
    embedding_width: int = 2560
    unigram_direct_bypass: bool = False

    def __post_init__(self):
        if self.mode not in ("none", "v75_hidden", "input_embedding"):
            raise ValueError("successor mode must be none, v75_hidden or input_embedding")
        if type(self.embedding_width) is not int or self.embedding_width != 2560:
            raise ValueError("native successor embedding_width must be 2560")
        if type(self.unigram_direct_bypass) is not bool:
            raise ValueError("unigram_direct_bypass must be a boolean")
        if self.unigram_direct_bypass and self.mode == "none":
            raise ValueError("unigram direct bypass requires successor observations")

    def contract(self) -> dict:
        if self.mode == "input_embedding":
            return {"schema": "qwen38_input_successor_v1", **asdict(self),
                    "selection": "frozen E[next] for every valid adjacent source token",
                    "feature": "2560-dimensional FP32 input embedding for both banks",
                    "missing_next": "zero across source-mask gaps and block ends",
                    "projection": "zero-initialized bias-free 2560-to-target-hidden before SiLU",
                    "embedding_tables_registered": False, "embedding_memory_prior": False,
                    "direct_target_bypass": self.unigram_direct_bypass,
                    "direct_target_rule": ("unigram target += g * E[next] before the target cap"
                                           if self.unigram_direct_bypass else "none")}
        return {"schema": "qwen38_source_successor_v2", **asdict(self),
                "selection": "E[next] when pre-block bank row count is zero; U[next] otherwise",
                "feature": "one selected 2560-vector plus first-write bit; raw FP32 observations",
                "alignment": "adjacent t+1 within this lane's current source write block only",
                "missing_next": "zero vector and zero first-write bit; no cross-block lookahead",
                "native_count_namespace": "owner and observed physical PLE bucket, not collision-resolved exact key",
                "unigram_count_namespace": "owner and unigram token ID including token zero",
                "same_block": "all events use unchanged pre-block active-row counts",
                "pruning": "first-write follows the active bank count, not the independent exposure ledger",
                "native_path": "none" if self.mode == "none" else "zero bias-free 2561-to-target-hidden before SiLU",
                "unigram_path": ("none" if self.mode == "none" else
                    "zero bias-free 2561-to-target-hidden before SiLU"),
                "score": "no extra feature; indirect effect through capped target minus old row",
                "gradient": "E/U observations detached; successor projection, enabled direct scalar and original writer trainable",
                "embedding_tables_registered": False, "embedding_memory_prior": False,
                "exact_v75_isomorphism": False, "direct_target_bypass": self.unigram_direct_bypass,
                "direct_target_rule": ("unigram only: shared unconstrained FP32 scalar initialized zero times selected E/U[next], before target cap; first-write bit excluded"
                                       if self.unigram_direct_bypass else "none")}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class InputSuccessorObservation:
    """Frozen source-only E[input_ids] for the single-card writer."""
    input_embeddings: Tensor
    source_mask: Tensor

    def __post_init__(self):
        values, mask = self.input_embeddings, self.source_mask
        if (not isinstance(values, Tensor) or values.layout != torch.strided
                or values.ndim != 3 or values.shape[0] < 1 or values.shape[-1] != 2560
                or values.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("input embeddings must be FP16/BF16/FP32 [B,T,2560]")
        if (not isinstance(mask, Tensor) or mask.layout != torch.strided or mask.dtype != torch.bool
                or mask.shape != values.shape[:2] or mask.device != values.device):
            raise ValueError("source_mask must be boolean [B,T] on the embedding device")
        if not bool(torch.isfinite(values.detach()[mask]).all()):
            raise ValueError("input_embeddings contains nonfinite source observations")
        object.__setattr__(self, "input_embeddings", torch.where(mask[..., None], values.detach().float(), 0.))
        object.__setattr__(self, "source_mask", mask.detach().clone())

    def next_embeddings(self) -> Tensor:
        values, mask = self.input_embeddings.detach(), self.source_mask
        following = torch.zeros_like(values)
        adjacent = mask[:, :-1] & mask[:, 1:]
        following[:, :-1] = torch.where(adjacent[..., None], values[:, 1:], 0.)
        return following


@dataclass(frozen=True)
class SourceSuccessorObservation:
    """Independent snapshots of unshifted E/U[input_ids], each [B,T,2560].

    ``source_mask`` must equal the writer's current new-token write mask. It
    excludes history, templates, query and answer tokens. The caller owns the
    native embedding lookup and source provenance; this class cannot infer
    those from vectors. Only adjacent masked-in positions can form a successor.
    Constructing the observation detaches, masks and copies both arrays into
    FP32, so a later source workspace reuse cannot change the writer feature.
    """
    input_embeddings: Tensor
    output_embeddings: Tensor
    source_mask: Tensor

    def __post_init__(self):
        inputs, outputs, mask = self.input_embeddings, self.output_embeddings, self.source_mask
        if (not isinstance(inputs, Tensor) or inputs.layout != torch.strided
                or inputs.ndim != 3 or inputs.shape[0] < 1 or inputs.shape[-1] != 2560
                or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("input embeddings must be FP16/BF16/FP32 [B,T,2560]")
        if (not isinstance(outputs, Tensor) or outputs.layout != torch.strided
                or outputs.shape != inputs.shape or outputs.device != inputs.device
                or outputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("output embeddings must align with unshifted input embeddings")
        if (not isinstance(mask, Tensor) or mask.layout != torch.strided or mask.dtype != torch.bool
                or mask.shape != inputs.shape[:2] or mask.device != inputs.device):
            raise ValueError("source_mask must be boolean [B,T] on the embedding device")
        for name, value in (("input_embeddings", inputs), ("output_embeddings", outputs)):
            if not bool(torch.isfinite(value.detach()[mask]).all()):
                raise ValueError(f"{name} contains nonfinite source observations")
            snapshot = torch.where(mask[..., None], value.detach().float(), 0.).clone()
            object.__setattr__(self, name, snapshot)
        object.__setattr__(self, "source_mask", mask.detach().clone())


def event_successor_features(observation: SourceSuccessorObservation, batch: Tensor,
                             positions: Tensor, pre_counts: Tensor) -> Tensor:
    """Return detached [events,2561] E/U-next + first-bit in event order.

    The writer supplies each bank's own pre-block counts after its exact
    owner/row lookup. Same-block repeats and native bucket collisions therefore
    do not acquire artificial within-block count increments.
    """
    if not isinstance(observation, SourceSuccessorObservation):
        raise TypeError("successor features require SourceSuccessorObservation")
    inputs, outputs, mask = (observation.input_embeddings, observation.output_embeddings,
                             observation.source_mask)
    if not isinstance(batch, Tensor) or batch.ndim != 1:
        raise ValueError("successor batch indices must be a vector")
    for name, value in (("batch", batch), ("positions", positions), ("pre_counts", pre_counts)):
        if (not isinstance(value, Tensor) or value.layout != torch.strided or value.dtype != torch.long
                or value.shape != batch.shape or value.device != inputs.device or bool((value < 0).any())):
            raise ValueError(f"{name} must be nonnegative int64 [events] on the observation device")
    if not batch.numel():
        return inputs.new_empty((0, 2561))
    if bool(((batch >= mask.shape[0]) | (positions >= mask.shape[1])).any()):
        raise ValueError("successor event position is outside the source observation")
    if not bool(mask[batch, positions].all()):
        raise ValueError("successor events must address current source write positions")
    following = (positions + 1).clamp_max(mask.shape[1] - 1)
    valid = (positions + 1 < mask.shape[1]) & mask[batch, following]
    first = pre_counts == 0
    selected = torch.where(first[:, None], inputs.detach()[batch, following],
                           outputs.detach()[batch, following])
    selected = torch.where(valid[:, None], selected, 0.)
    bit = (first & valid).to(selected.dtype)[:, None]
    return torch.cat((selected, bit), -1)


def project_headed_successors(observation: SourceSuccessorObservation, projection,
                             batch: Tensor, positions: Tensor, pre_counts: Tensor) -> Tensor:
    """Project E/U once per token, then select each native head's hidden vector.

    A native block has sixteen events per source position. Gathering the raw
    2561-wide successor for all of them makes Linear save sixteen repeated
    copies for weight gradients. Two token-level projections preserve the
    exact feature rule while bounding saved inputs to two copies per token.
    The selected hidden vectors and projection weights remain differentiable.
    """
    if not isinstance(observation, SourceSuccessorObservation):
        raise TypeError("successor projection requires source observations")
    inputs, outputs, mask = observation.input_embeddings, observation.output_embeddings, observation.source_mask
    if (not isinstance(projection, torch.nn.Linear) or projection.bias is not None
            or projection.in_features != 2561 or projection.weight.dtype != torch.float32
            or projection.weight.device != inputs.device):
        raise ValueError("successor projection must be the bias-free FP32 2561-to-hidden layer")
    if not isinstance(batch, Tensor) or batch.ndim != 1:
        raise ValueError("successor batch indices must be a vector")
    for name, value in (("batch", batch), ("positions", positions), ("pre_counts", pre_counts)):
        if (not isinstance(value, Tensor) or value.layout != torch.strided or value.dtype != torch.long
                or value.shape != batch.shape or value.device != inputs.device or bool((value < 0).any())):
            raise ValueError(f"{name} must be nonnegative int64 [events] on the observation device")
    if bool(((batch >= mask.shape[0]) | (positions >= mask.shape[1])).any()):
        raise ValueError("successor event position is outside the source observation")
    if not bool(mask[batch, positions].all()):
        raise ValueError("successor events must address current source write positions")
    first = inputs.new_zeros((*mask.shape, 2561))
    repeated = torch.zeros_like(first)
    adjacent = mask[:, :-1] & mask[:, 1:]
    first[:, :-1, :-1] = torch.where(adjacent[..., None], inputs.detach()[:, 1:], 0.)
    first[:, :-1, -1] = adjacent
    repeated[:, :-1, :-1] = torch.where(adjacent[..., None], outputs.detach()[:, 1:], 0.)
    projected_first, projected_repeated = projection(first), projection(repeated)
    return torch.where((pre_counts == 0)[:, None], projected_first[batch, positions],
                       projected_repeated[batch, positions])

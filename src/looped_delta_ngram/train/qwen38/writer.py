"""Two-bank target/score writer with explicit architecture and cap choices.

This is a configurable training component, not a frozen Qwen3.8 recipe. A
native writer emits a complete 160-dimensional target, either directly or as
frozen T0 plus a learned residual; a unigram writer emits a 2560-dimensional
zero-base target. There is no learned EMA/beta output.
Feature width, hidden widths, initialization and cap placement are required
constructor arguments. No old patch-target checkpoint is migrated implicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...memory.next_token import zero_projection
from ...memory.v4 import smooth_target_cap
from .memory import NATIVE_ROW_WIDTH, UNIGRAM_ROW_WIDTH, Qwen38TrainingMemory
from .native_capture import NativeBaseObservation
from .successor import (InputSuccessorObservation, SuccessorConfig, SourceSuccessorObservation,
                        event_successor_features, project_headed_successors)


def _positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite(name, value, *, nonnegative=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and (not nonnegative or value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))


def _tensor(name, value, shape, device, dtype):
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or tuple(value.shape) != tuple(shape) or value.device != device
            or value.dtype != dtype):
        raise ValueError(f"{name} has the wrong shape, device or dtype")
    if value.is_floating_point() and not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class BankWriterConfig:
    hidden_dim: int
    score_hidden_dim: int
    target_output_std: float
    score_output_std: float
    score_output_bias: float
    cap_mode: str
    cap_shape: str = "hypot"
    target_parameterization: str = "complete_target"

    def __post_init__(self):
        _positive_int("hidden_dim", self.hidden_dim)
        _positive_int("score_hidden_dim", self.score_hidden_dim)
        _finite("target_output_std", self.target_output_std, nonnegative=True)
        _finite("score_output_std", self.score_output_std, nonnegative=True)
        _finite("score_output_bias", self.score_output_bias)
        if self.cap_mode not in ("none", "complete_target", "residual_target"):
            raise ValueError("cap_mode must be none, complete_target or residual_target")
        if self.cap_shape not in ("hypot", "tanh"):
            raise ValueError("cap_shape must explicitly be hypot or tanh")
        if self.target_parameterization not in ("complete_target", "base_plus_residual"):
            raise ValueError("target_parameterization must be complete_target or base_plus_residual")


@dataclass(frozen=True)
class WriterFeatures:
    values: Tensor  # [B,T,F]; may contain gradients to trainable feature pooling
    context_mask: Tensor  # [B,T], arrived/readable source positions only


class SourceContextFeatures(nn.Module):
    """Optional historical-native feature recipe, selected explicitly by caller.

    Concatenate current H, the masked right-window mean and a learned block
    attention pool. H is always detached; pool parameters still learn. The
    supplied context mask must contain source positions only, never query or
    answer tokens. This helper does not choose framing or make this recipe the
    official 3.8 default; other feature producers can return WriterFeatures.
    """
    def __init__(self, *, input_dim: int, right_window: int):
        super().__init__()
        _positive_int("input_dim", input_dim)
        if type(right_window) is not int or right_window < 0:
            raise ValueError("right_window must be a nonnegative integer")
        self.input_dim, self.right_window = input_dim, right_window
        self.pool_score = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.pool_score.weight)

    @property
    def feature_dim(self):
        return 3 * self.input_dim

    def forward(self, hidden: Tensor, context_mask: Tensor) -> WriterFeatures:
        if (not isinstance(hidden, Tensor) or hidden.ndim != 3
                or hidden.shape[-1] != self.input_dim or hidden.shape[1] < 1
                or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("hidden must be a nonempty FP16/BF16/FP32 [B,T,input_dim] tensor")
        _tensor("context_mask", context_mask, hidden.shape[:2], hidden.device, torch.bool)
        if self.pool_score.weight.device != hidden.device or self.pool_score.weight.dtype != torch.float32:
            raise ValueError("source pooling must use FP32 on the source device")
        x = hidden.detach().float()
        if not bool(torch.isfinite(x[context_mask]).all()):
            raise ValueError("source hidden features must be finite at readable positions")
        # Mask before arithmetic, so padded NaNs cannot poison an empty lane.
        x = torch.where(context_mask[..., None], x, torch.zeros_like(x))
        logits = self.pool_score(x).squeeze(-1).masked_fill(~context_mask, torch.finfo(x.dtype).min)
        weights = logits.softmax(-1) * context_mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
        pooled = (weights[..., None] * x).sum(1)
        right = torch.zeros_like(x)
        count = x.new_zeros(x.shape[:2])
        for offset in range(1, min(self.right_window, x.shape[1] - 1) + 1):
            right[:, :-offset] = right[:, :-offset] + x[:, offset:]
            count[:, :-offset] = count[:, :-offset] + context_mask[:, offset:]
        right = right / count.clamp_min(1)[..., None]
        values = torch.cat((x, right, pooled[:, None].expand_as(x)), -1)
        values = torch.where(context_mask[..., None], values, torch.zeros_like(values))
        return WriterFeatures(values, context_mask.detach().clone())


@dataclass(frozen=True)
class BankWriteEvents:
    bank: str
    owner_ids: Tensor
    row_ids: Tensor
    targets: Tensor
    scores: Tensor
    base_rows: Tensor

    def __post_init__(self):
        if self.bank not in ("native", "unigram"):
            raise ValueError("bank must be native or unigram")
        if not isinstance(self.row_ids, Tensor) or self.row_ids.ndim != 1:
            raise ValueError("row_ids must be a vector")
        n, device = len(self.row_ids), self.row_ids.device
        width = NATIVE_ROW_WIDTH if self.bank == "native" else UNIGRAM_ROW_WIDTH
        _tensor("row_ids", self.row_ids, (n,), device, torch.int64)
        _tensor("owner_ids", self.owner_ids, (n,), device, torch.int64)
        _tensor("targets", self.targets, (n, width), device, torch.float32)
        _tensor("scores", self.scores, (n,), device, torch.float32)
        _tensor("base_rows", self.base_rows, (n, width), device, torch.float32)
        if bool((self.owner_ids < 0).any()) or bool((self.row_ids < (1 if self.bank == "native" else 0)).any()):
            raise ValueError("native rows use positive physical IDs; owners/unigram IDs are nonnegative")
        if self.base_rows.requires_grad:
            raise ValueError("base rows must be frozen")
        if self.bank == "unigram" and bool(self.base_rows.count_nonzero()):
            raise ValueError("the new unigram bank has a zero base")


@dataclass(frozen=True)
class TwoBankWriteEvents:
    owner_ids: Tensor  # one unique owner per source lane, including empty lanes
    native: BankWriteEvents
    unigram: BankWriteEvents

    def __post_init__(self):
        if not isinstance(self.owner_ids, Tensor) or self.owner_ids.ndim != 1:
            raise ValueError("source owners must be a vector")
        _tensor("owner_ids", self.owner_ids, self.owner_ids.shape, self.native.row_ids.device, torch.int64)
        if bool((self.owner_ids < 0).any()) or len(self.owner_ids.unique()) != len(self.owner_ids):
            raise ValueError("one source write batch must have distinct nonnegative owners")
        if self.native.bank != "native" or self.unigram.bank != "unigram":
            raise ValueError("two-bank event order is native then unigram")
        for events in (self.native, self.unigram):
            if events.row_ids.device != self.owner_ids.device or not bool(torch.isin(events.owner_ids, self.owner_ids).all()):
                raise ValueError("event owners must belong to the current source batch")


def _smooth_cap(target: Tensor, caps: Tensor) -> Tensor:
    # caps * target / hypot(norm(target), caps), in FP64 to avoid overflow.
    t, c = target.double(), caps.double()
    norm = torch.linalg.vector_norm(t, dim=-1)
    scale = c / torch.hypot(norm, c)
    return (t * scale[:, None]).to(target.dtype)


class _BankHead(nn.Module):
    def __init__(self, feature_dim, head_dim, width, config, *, target_semantics_version):
        super().__init__()
        self.feature_dim, self.head_dim, self.width, self.config = feature_dim, head_dim, width, config
        # A tensor-only marker also protects bare state_dict loads, which do
        # not pass through the checkpoint manifest's method identity check.
        self.target_semantics_version = target_semantics_version
        self.register_buffer("_target_semantics", torch.tensor(
            (target_semantics_version, int(config.target_parameterization == "base_plus_residual")), dtype=torch.int64))
        self.target = nn.Sequential(nn.Linear(feature_dim + head_dim, config.hidden_dim, dtype=torch.float32),
                                   nn.SiLU(), nn.Linear(config.hidden_dim, width, dtype=torch.float32))
        self.score = nn.Sequential(nn.Linear(feature_dim + head_dim + 2 * width + 1, config.score_hidden_dim, dtype=torch.float32),
                                  nn.SiLU(), nn.Linear(config.score_hidden_dim, 1, dtype=torch.float32))
        nn.init.normal_(self.target[-1].weight, std=config.target_output_std)
        nn.init.zeros_(self.target[-1].bias)
        nn.init.normal_(self.score[-1].weight, std=config.score_output_std)
        nn.init.constant_(self.score[-1].bias, config.score_output_bias)
        self.successor_projection = None
        self.successor_path = "none"
        self.register_parameter("direct_coefficient", None)

    def _validate_target_semantics(self, state_dict, prefix):
        key = prefix + "_target_semantics"
        marker = state_dict.get(key)
        expected = torch.tensor((self.target_semantics_version, int(self.config.target_parameterization == "base_plus_residual")),
                                dtype=torch.int64, device="cpu")
        if (not isinstance(marker, Tensor) or marker.layout != torch.strided
                or marker.dtype != expected.dtype or marker.shape != expected.shape
                or marker.device.type == "meta" or not torch.equal(marker.detach().cpu(), expected)):
            raise RuntimeError(f"{key}: missing or incompatible target semantics; "
                               "legacy or different-parameterization writer checkpoints cannot be loaded implicitly")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._validate_target_semantics(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def configure_successor(self, config, *, direct_bypass=False):
        if self.successor_projection is not None:
            raise ValueError("successor projection must be configured exactly once")
        if direct_bypass and self.width != config.embedding_width:
            raise ValueError("direct successor bypass requires matching target and embedding widths")
        width = self.config.hidden_dim
        device = self.target[0].weight.device
        if config.mode == "input_embedding":
            with torch.random.fork_rng(devices=[]):
                projection = nn.Linear(config.embedding_width, width, bias=False, device="cpu", dtype=torch.float32)
                nn.init.zeros_(projection.weight)
            self.successor_projection = projection.to(device)
        else:
            self.successor_projection = zero_projection(config.embedding_width, width, device=device, dtype=torch.float32)
        self.successor_path = "hidden"
        if direct_bypass:
            # A linear zero-initialized scalar keeps the narrow writer's
            # initial function and caller RNG unchanged, but learns at zero.
            self.direct_coefficient = nn.Parameter(torch.zeros((),
                device=self.target[0].weight.device, dtype=torch.float32))

    def forward(self, features, batch, token, head_features, base, old_delta, counts, caps,
                successor_features=None, successor_hidden=None):
        f = self.feature_dim
        first = self.target[0]
        shared = F.linear(features, first.weight[:, :f], first.bias)
        h = shared[batch, token] + F.linear(head_features, first.weight[:, f:])
        if self.successor_projection is None:
            if successor_features is not None or successor_hidden is not None:
                raise ValueError("successor features require an explicitly enabled projection")
        elif successor_hidden is not None:
            if (successor_features is not None or successor_hidden.shape != (len(batch), self.config.hidden_dim)
                    or successor_hidden.dtype != torch.float32 or successor_hidden.device != h.device):
                raise ValueError("preprojected successors must align with the target hidden states")
            h = h + successor_hidden
        elif successor_features is None:
            raise ValueError("enabled successor projection requires source observations")
        elif self.successor_path == "hidden":
            h = h + self.successor_projection(successor_features)
        target = self.target[2](self.target[1](h)).float()
        if self.direct_coefficient is not None:
            if successor_features is None or successor_hidden is not None:
                raise ValueError("direct bypass requires the selected raw successor observation")
            # Historical features append a type bit. The bypass always uses the embedding alone.
            target = target + self.direct_coefficient * successor_features[:, :self.width]
        if self.config.target_parameterization == "base_plus_residual":
            # Complete rows remain the sole score/EMA/occurrence interface.
            # In the native V7.5 recipe the output layer starts exactly zero,
            # so every initial complete target is the observed frozen T0.
            target = base + target
        mode = self.config.cap_mode
        if mode == "none":
            if caps is not None:
                raise ValueError("uncapped writer must not receive caps")
        else:
            if caps is None:
                raise ValueError("selected cap policy requires explicit per-event caps")
            _tensor("caps", caps, (len(batch),), base.device, torch.float32)
            if bool((caps <= 0).any()) or caps.requires_grad:
                raise ValueError("caps must be fixed positive finite values")
            cap = smooth_target_cap if self.config.cap_shape == "tanh" else _smooth_cap
            target = (cap(target, caps) if mode == "complete_target"
                      else base + cap(target - base, caps))
        old = (base + old_delta).detach()
        state = torch.cat((old, target - old, counts.float().log1p()[:, None]), -1)
        first = self.score[0]
        shared = F.linear(features, first.weight[:, :f], first.bias)
        head_end = f + self.head_dim
        h = (shared[batch, token] + F.linear(head_features, first.weight[:, f:head_end])
             + F.linear(state, first.weight[:, head_end:]))
        scores = self.score[2](self.score[1](h)).squeeze(-1).float()
        return target, scores


class TwoBankWriter(nn.Module):
    """Factor shared token projections before gathering sixteen native heads.

    Inputs contain only already observed source features and a complete T0
    observation. The old complete row and write count condition the score;
    the old row is detached there, while target->score->q remains trainable.
    Supplied features may carry gradients to their own learned source pool.
    """
    def __init__(self, *, feature_dim: int, native_head_dim: int, vocab_size: int,
                 native: BankWriterConfig, unigram: BankWriterConfig,
                 successor: SuccessorConfig | None = None, unigram_head_dim: int = 0):
        super().__init__()
        for name, value in (("feature_dim", feature_dim), ("native_head_dim", native_head_dim), ("vocab_size", vocab_size)):
            _positive_int(name, value)
        if not isinstance(native, BankWriterConfig) or not isinstance(unigram, BankWriterConfig):
            raise ValueError("both banks require explicit writer configurations")
        if unigram.cap_mode == "residual_target":
            raise ValueError("select complete_target or none for the zero-base unigram bank")
        if type(unigram_head_dim) is not int or unigram_head_dim < 0:
            raise ValueError("unigram_head_dim must be a nonnegative integer")
        if successor is None:
            successor = SuccessorConfig()
        if not isinstance(successor, SuccessorConfig):
            raise TypeError("successor must be an explicit SuccessorConfig")
        self.feature_dim, self.vocab_size = feature_dim, vocab_size
        self.successor_config = successor
        self.head_embedding = nn.Embedding(16, native_head_dim, dtype=torch.float32)
        nn.init.normal_(self.head_embedding.weight, std=.02)
        version = 3 if successor.mode == "input_embedding" else 2
        self.native = _BankHead(feature_dim, native_head_dim, NATIVE_ROW_WIDTH, native, target_semantics_version=version)
        self.unigram = _BankHead(feature_dim, unigram_head_dim, UNIGRAM_ROW_WIDTH, unigram, target_semantics_version=version)
        self.unigram_head_embedding = None
        if unigram_head_dim:
            self.unigram_head_embedding = nn.Embedding(1, unigram_head_dim, dtype=torch.float32)
            nn.init.normal_(self.unigram_head_embedding.weight, std=.02)
        if successor.mode != "none":
            self.native.configure_successor(successor)
            self.unigram.configure_successor(successor, direct_bypass=successor.unigram_direct_bypass)

    def _validate_target_semantics(self, state_dict, prefix=""):
        # Check both banks before PyTorch starts copying child parameters.
        # Raising here (rather than appending error_msgs) also fails closed
        # with strict=False and leaves a rejected standalone writer unchanged.
        self.native._validate_target_semantics(state_dict, prefix + "native.")
        self.unigram._validate_target_semantics(state_dict, prefix + "unigram.")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._validate_target_semantics(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def contract(self):
        return {"schema": "qwen38_two_bank_target_writer_v2", "feature_dim": self.feature_dim,
                "native_head_dim": self.head_embedding.embedding_dim, "vocab_size": self.vocab_size,
                "unigram_head_dim": self.unigram.head_dim,
                "head_namespaces": "sixteen native order-major heads; one explicitly configured unigram head",
                "native": asdict(self.native.config), "unigram": asdict(self.unigram.config),
                "successor": self.successor_config.contract(),
                "native_rows": "observed physical IDs; native global ID plus one; no rehash",
                "unigram_rows": "token IDs including zero; no embedding prior",
                "target_interface": "complete rows; base_plus_residual adds frozen base before cap and score",
                "state_dict_semantics": "required per-bank tensor markers; reject missing or incompatible markers even with strict=False",
                "score_state": "detached old complete row, target-old, log1p write count",
                "head_embedding_init_std": .02, "ema_output": False}

    @property
    def contract_sha256(self):
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("utf-8")).hexdigest()

    def _feature_indices(self, features, observation, *, headed):
        if not isinstance(features, WriterFeatures) or not isinstance(observation, NativeBaseObservation):
            raise ValueError("event features require source features and a native observation")
        shape, device = observation.write_mask.shape, observation.write_mask.device
        if len(shape) != 2:
            raise ValueError("source write mask must be [B,T]")
        _tensor("features", features.values, (*shape, self.feature_dim), device, torch.float32)
        _tensor("context_mask", features.context_mask, shape, device, torch.bool)
        _tensor("write_mask", observation.write_mask, shape, device, torch.bool)
        _tensor("valid_mask", observation.valid_mask, shape, device, torch.bool)
        if (bool((observation.write_mask & ~features.context_mask).any())
                or bool((features.context_mask & ~observation.valid_mask).any())):
            raise ValueError("event features must use the declared readable source context")
        mask = observation.write_mask
        return (mask[..., None].expand(*shape, 16) if headed else mask).nonzero().unbind(1)

    def native_event_features(self, features: WriterFeatures, observation: NativeBaseObservation) -> Tensor:
        """Differentiable [events,F+head_dim] in native BankWriteEvents order."""
        b, t, h = self._feature_indices(features, observation, headed=True)
        return torch.cat((features.values[b, t], self.head_embedding(h)), -1)

    def unigram_event_features(self, features: WriterFeatures, observation: NativeBaseObservation) -> Tensor:
        """Differentiable [events,F+unigram_head_dim] in unigram event order."""
        b, t = self._feature_indices(features, observation, headed=False)
        head = self._unigram_heads(b, features.values)
        return torch.cat((features.values[b, t], head), -1)

    def event_code_inputs(self, features: WriterFeatures, observation: NativeBaseObservation,
                          *, bank: str):
        """Factorized code inputs without repeating the wide features per head."""
        if bank == "native":
            b, t, h = self._feature_indices(features, observation, headed=True)
            head = self.head_embedding(h)
        elif bank == "unigram":
            b, t = self._feature_indices(features, observation, headed=False)
            head = self._unigram_heads(b, features.values)
        else:
            raise ValueError("unknown bank for routing features")
        return features.values, b, t, head

    def _unigram_heads(self, batch: Tensor, reference: Tensor) -> Tensor:
        return (reference.new_empty((len(batch), 0)) if self.unigram_head_embedding is None else
                self.unigram_head_embedding(torch.zeros_like(batch)))

    def forward(self, features: WriterFeatures, observation: NativeBaseObservation,
                input_ids: Tensor, memory: Qwen38TrainingMemory, *, owner_ids: Tensor,
                native_caps: Tensor | None = None, unigram_caps: Tensor | None = None,
                successor: SourceSuccessorObservation | InputSuccessorObservation | None = None) -> TwoBankWriteEvents:
        if not isinstance(features, WriterFeatures) or not isinstance(observation, NativeBaseObservation):
            raise ValueError("writer requires explicit source features and native T0 observation")
        shape, device = observation.write_mask.shape, observation.write_mask.device
        if len(shape) != 2:
            raise ValueError("source write mask must be [B,T]")
        _tensor("features", features.values, (*shape, self.feature_dim), device, torch.float32)
        _tensor("context_mask", features.context_mask, shape, device, torch.bool)
        _tensor("write_mask", observation.write_mask, shape, device, torch.bool)
        _tensor("valid_mask", observation.valid_mask, shape, device, torch.bool)
        _tensor("physical_rows", observation.physical_rows, (*shape, 16), device, torch.int64)
        _tensor("base_rows", observation.base_rows, (*shape, 16, 160), device, torch.float32)
        _tensor("input_ids", input_ids, shape, device, torch.int64)
        _tensor("owner_ids", owner_ids, (shape[0],), device, torch.int64)
        _tensor("observation.owner_ids", observation.owner_ids, (shape[0],), device, torch.int64)
        if not torch.equal(owner_ids, observation.owner_ids):
            raise ValueError("writer owners must match the source observation's bound owner order")
        if (bool((observation.write_mask & ~features.context_mask).any())
                or bool((features.context_mask & ~observation.valid_mask).any())):
            raise ValueError("write positions must be contained in the declared readable source context")
        if len(owner_ids.unique()) != len(owner_ids) or bool((owner_ids < 0).any()):
            raise ValueError("source lanes must have unique nonnegative owners")
        if (memory.native.device != device or self.head_embedding.weight.device != device
                or any(p.dtype != torch.float32 for p in self.parameters())):
            raise ValueError("memory and FP32 writer must share the source device")
        valid_tokens = input_ids[observation.write_mask]
        if bool(((valid_tokens < 0) | (valid_tokens >= self.vocab_size)).any()):
            raise ValueError("written unigram token IDs are outside the bound vocabulary")
        if bool((observation.physical_rows[observation.write_mask] <= 0).any()):
            raise ValueError("written native rows must be positive observed physical IDs")
        if observation.base_rows.requires_grad:
            raise ValueError("native T0 observations must be detached")
        is_input_only = self.successor_config.mode == "input_embedding"
        expected_observation = InputSuccessorObservation if is_input_only else SourceSuccessorObservation
        if self.successor_config.mode == "none":
            if successor is not None:
                raise ValueError("source successor observations require an enabled successor mode")
        elif (not isinstance(successor, expected_observation)
              or successor.source_mask.device != device or successor.source_mask.shape != shape
              or not torch.equal(successor.source_mask, observation.write_mask)):
            raise ValueError("successor observation type must match the configured mode and source_mask must equal this block's write_mask")
        indices = observation.write_mask[:, :, None].expand(*shape, 16).nonzero()
        b, t, h = indices.unbind(1)
        native_rows, native_owners = observation.physical_rows[b, t, h], owner_ids[b]
        base = observation.base_rows[b, t, h]
        old = memory.native.lookup(native_owners, native_rows)
        next_embeddings = successor.next_embeddings() if is_input_only else None
        extra_hidden = None
        if next_embeddings is not None:
            # One projection per source token serves all sixteen PLE head events.
            extra_hidden = self.native.successor_projection(next_embeddings)[b, t]
        elif successor is not None:
            extra_hidden = project_headed_successors(successor, self.native.successor_projection, b, t, old.counts)
        targets, scores = self.native(features.values, b, t, self.head_embedding(h), base,
                                      old.delta, old.counts, native_caps, successor_hidden=extra_hidden)
        native_events = BankWriteEvents("native", native_owners, native_rows, targets, scores, base)
        indices = observation.write_mask.nonzero()
        b, t = indices.unbind(1)
        rows, owners = input_ids[b, t], owner_ids[b]
        old = memory.unigram.lookup(owners, rows)
        base = features.values.new_zeros((len(b), UNIGRAM_ROW_WIDTH))
        extra = None
        if next_embeddings is not None:
            extra = next_embeddings[b, t]
        elif successor is not None:
            extra = event_successor_features(successor, b, t, old.counts)
        targets, scores = self.unigram(features.values, b, t, self._unigram_heads(b, features.values),
                                       base, old.delta, old.counts, unigram_caps, extra)
        return TwoBankWriteEvents(owner_ids, native_events,
            BankWriteEvents("unigram", owners, rows, targets, scores, base))

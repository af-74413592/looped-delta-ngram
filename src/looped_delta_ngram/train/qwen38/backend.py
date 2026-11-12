"""Concrete, single-process native training backend with explicit model callbacks.

The backend owns source framing, old-memory reads, writing, and query label
alignment. A model binding must implement both callbacks and consume the
supplied zero-base unigram read at its explicitly selected fusion point.
No fusion architecture, distributed collective schedule or model is guessed.
Runtime lanes are executed serially; the scheduler still owns update boundaries.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
from types import MappingProxyType

import torch
from torch import Tensor
from torch.nn import functional as F

from .adjoint import MultiTensorAdjointBridge
from .native_bridge import NativeSourceEncoder, NativeSourceObservation, build_native_read_batch
from .online import OnlineMemory, OnlinePolicy
from .priors import SparsePriorMapping
from .schedule import QueryResult, _tokens
from .writer import TwoBankWriter


@dataclass(frozen=True)
class SourceFraming:
    prefix_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]
    history_tokens: int
    features_include_history: bool

    def __post_init__(self):
        for name in ("prefix_ids", "suffix_ids"):
            object.__setattr__(self, name, _tokens(getattr(self, name), allow_empty=True))
        if type(self.history_tokens) is not int or self.history_tokens < 0:
            raise ValueError("history_tokens must be an explicit nonnegative integer")
        if type(self.features_include_history) is not bool:
            raise ValueError("features_include_history must explicitly be boolean")

    def contract(self):
        return {**asdict(self), "template_addressing": "excluded", "template_writes": "excluded",
                "history": "previous source tokens only, bounded suffix"}

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=True).encode("ascii")).hexdigest()

    @property
    def write_mask_sha256(self):
        contract = {"schema": "qwen38_new_source_write_mask_v1", "framing_sha256": self.sha256,
                    "write_block_max_tokens": 128, "selection": "new tokens only; no template or history"}
        return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class NativeForwardFrame:
    """All tensors are batch-major, one unpadded lane.

    attention_mask is token validity (True=present), including templates; the
    callback must translate it to its model's causal/blocked-mask convention.
    address_mask
    controls native/unigram memory reads: templates are excluded. labels are
    already shifted once, or None for a source call that stops before the head.
    The native model binding must not perform another shift or loss reduction.
    """
    input_ids: Tensor
    attention_mask: Tensor
    address_mask: Tensor
    labels: Tensor | None
    write_mask: Tensor
    feature_mask: Tensor
    owner_id: int


@dataclass(frozen=True)
class NativeTrajectoryState:
    owner_name: str
    owner_id: int
    memory: OnlineMemory
    source_history: tuple[int, ...]
    _binding: object


@dataclass(frozen=True)
class EncodedSource:
    state: NativeTrajectoryState
    block_tokens: tuple[int, ...]
    frame: NativeForwardFrame
    observation: NativeSourceObservation


def pre_shifted_token_losses(logits: Tensor, frame: NativeForwardFrame, *, sequence_major: bool) -> Tensor:
    """Convert full-vocabulary logits to [B,T] CE, with no shift or normalization.

    Tensor-parallel/vocabulary-sharded logits need their native CE callback;
    concatenating or locally scoring a vocabulary shard here is unsupported.
    """
    if type(sequence_major) is not bool or frame.labels is None:
        raise ValueError("query labels and an explicit logits layout are required")
    if not isinstance(logits, Tensor) or logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("logits must be floating [B,T,V] or [T,B,V]")
    if sequence_major:
        logits = logits.transpose(0, 1)
    if logits.shape[:2] != frame.labels.shape or logits.device != frame.labels.device:
        raise ValueError("logits and already-shifted labels must align")
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), frame.labels.reshape(-1),
                           ignore_index=-100, reduction="none").reshape_as(frame.labels)


class NativeTrainingBackend:
    """Bind the real adapter/source encoder/writer/budget chain to the scheduler.

    source_forward(frame, unigram_read) must reach the bound output layer.
    query_forward(frame, unigram_read) returns unreduced [1,T] token losses.
    Both receive the current token-addressed unigram contribution [1,T,2560],
    with masks already applied, templates excluded, and no embedding prior.
    Query gating/fusion remains the explicit model binding's responsibility.
    Neither callback may backward, normalize by an update, write online state,
    cache query graphs, or change the passed inputs. Native callbacks execute
    inside adapter.run_native; they must not call that adapter recursively.

    Each instance is for exactly one optimizer update. No trajectory survives
    into the next update. Fresh owner states also apply to repeated world IDs.
    """
    def __init__(self, *, adapter, output_layer, writer: TwoBankWriter,
                 feature_producer: Callable, policy: OnlinePolicy,
                 prior_probabilities: Mapping, prior_contract_sha256: str,
                 framing: SourceFraming, source_forward: Callable, query_forward: Callable,
                 fusion_identity: str, execution_topology: str,
                 bridge: MultiTensorAdjointBridge | None = None, caps_provider: Callable | None = None):
        if execution_topology != "single_process":
            raise ValueError("this backend has no distributed collective implementation")
        if not isinstance(fusion_identity, str) or not fusion_identity.strip():
            raise ValueError("an explicit model unigram-fusion binding identity is required")
        if not isinstance(writer, TwoBankWriter) or not isinstance(policy, OnlinePolicy):
            raise TypeError("writer and policy must use the two-bank training interfaces")
        if not isinstance(framing, SourceFraming):
            raise TypeError("source framing must be explicit")
        if any(not callable(fn) for fn in (feature_producer, source_forward, query_forward)):
            raise TypeError("feature producer and both model callbacks must be callable")
        if caps_provider is not None and not callable(caps_provider):
            raise TypeError("caps_provider must be callable when supplied")
        if bridge is not None and not isinstance(bridge, MultiTensorAdjointBridge):
            raise TypeError("bridge must be the scheduler's registered adjoint bridge")
        if prior_contract_sha256 != policy.frequency_contract_sha256:
            raise ValueError("prior contract differs from the online policy")
        if not isinstance(prior_probabilities, Mapping):
            raise TypeError("prior probabilities must be a frozen mapping")
        self.adapter, self.writer, self.feature_producer = adapter, writer, feature_producer
        self.encoder = NativeSourceEncoder(adapter, output_layer)
        self.policy, self.framing, self.bridge = policy, framing, bridge
        if isinstance(prior_probabilities, SparsePriorMapping):
            # This namespace can contain hundreds of millions of rows. Its
            # validated immutable lookup includes unseen rows without enumeration.
            contract = prior_probabilities.artifact.contract
            layout = adapter.layout
            if prior_probabilities.artifact_sha256 != prior_contract_sha256:
                raise ValueError("online frequency identity must bind the complete prior artifact")
            if (contract.native_capacity != layout.row_capacity
                    or contract.head_offsets != layout.head_offsets
                    or contract.head_vocab_sizes != layout.head_vocab_sizes
                    or contract.vocab_size != writer.vocab_size):
                raise ValueError("prior artifact layout/vocabulary differs from the bound runtime")
            if (contract.framing_sha256 != framing.sha256
                    or contract.write_mask_sha256 != framing.write_mask_sha256
                    or contract.block_size != 128):
                raise ValueError("prior artifact source framing/write-block contract differs")
            if contract.tail_policy == "drop":
                raise ValueError("this backend counts every written block; tail_policy=drop is unsupported")
            self.priors = prior_probabilities
        else:
            self.priors = MappingProxyType(dict(prior_probabilities))
        self.prior_contract_sha256 = prior_contract_sha256
        self.source_forward, self.query_forward = source_forward, query_forward
        self.fusion_identity, self.caps_provider = fusion_identity, caps_provider
        self.device = next(writer.parameters()).device
        self._owners: dict[str, int] = {}
        self._binding = object()

    def create_state(self, owner_id):
        if not isinstance(owner_id, str) or not owner_id.strip() or owner_id in self._owners:
            raise ValueError("each backend needs a fresh, unique trajectory owner")
        owner = len(self._owners)
        self._owners[owner_id] = owner
        return NativeTrajectoryState(owner_id, owner, OnlineMemory.empty(self.policy, device=self.device), (), self._binding)

    def _state(self, item):
        state = item.state
        if (not isinstance(state, NativeTrajectoryState) or state.owner_name != item.owner_id
                or state._binding is not self._binding
                or self._owners.get(item.owner_id) != state.owner_id or state.memory.policy != self.policy):
            raise ValueError("input state does not belong to this trajectory/backend")
        return state

    def _source_frame(self, state, tokens):
        f = self.framing
        if (isinstance(self.priors, SparsePriorMapping) and len(tokens) < 128
                and self.priors.artifact.contract.tail_policy == "reject"):
            raise ValueError("prior artifact rejects partial source blocks")
        history = state.source_history
        all_tokens = f.prefix_ids + history + tokens + f.suffix_ids
        ids = torch.tensor([all_tokens], dtype=torch.long, device=self.device)
        address = torch.zeros_like(ids, dtype=torch.bool)
        start = len(f.prefix_ids)
        address[:, start:start + len(history) + len(tokens)] = True
        writes = torch.zeros_like(address)
        writes[:, start + len(history):start + len(history) + len(tokens)] = True
        features = address.clone() if f.features_include_history else writes.clone()
        return NativeForwardFrame(ids, torch.ones_like(address), address, None, writes, features, state.owner_id)

    def _unigram_read(self, frame, memory_or_view):
        ids = frame.input_ids
        owners = torch.full_like(ids, frame.owner_id).flatten()
        values = memory_or_view.read_unigram(owners, ids.flatten()).reshape(*ids.shape, 2560)
        return torch.where(frame.address_mask[..., None], values, torch.zeros_like(values))

    def source_batch(self, inputs):
        if torch.is_grad_enabled():
            raise RuntimeError("source_batch must run under no_grad")
        outputs = []
        for item in inputs:
            state = self._state(item)
            frame = self._source_frame(state, item.block.token_ids)
            unigram = self._unigram_read(frame, state.memory)
            observation = self.encoder.encode(lambda: self.source_forward(frame, unigram),
                input_ids=frame.input_ids, valid_mask=frame.address_mask, write_mask=frame.write_mask,
                owner_ids=torch.tensor([state.owner_id], device=self.device),
                bank=state.memory.native.rows, masks=state.memory.native.masks)
            outputs.append(EncodedSource(state, item.block.token_ids, frame, observation))
        return tuple(outputs)

    def write_batch(self, inputs, encoded):
        if not torch.is_grad_enabled():
            raise RuntimeError("write_batch must preserve the writer graph")
        if len(inputs) != len(encoded):
            raise ValueError("source encoding lane count differs")
        outputs = []
        for item, source in zip(inputs, encoded):
            state = self._state(item)
            if (not isinstance(source, EncodedSource) or source.state is not state
                    or source.block_tokens != item.block.token_ids):
                raise ValueError("source encoding is stale or belongs to another write")
            observation = source.observation
            features = self.feature_producer(observation.hidden, source.frame.feature_mask)
            caps = {"native_caps": None, "unigram_caps": None}
            if self.caps_provider is not None:
                caps = self.caps_provider(source)
                if not isinstance(caps, Mapping) or set(caps) != {"native_caps", "unigram_caps"}:
                    raise ValueError("caps provider must specify both bank cap tensors")
            events = self.writer(features, observation.writer_base(), observation.input_ids,
                state.memory.memory, owner_ids=observation.owner_ids, **caps)
            controller = state.memory.controllers.get((state.owner_id, self.policy.populations[0].name))
            index = controller.ledger.block_count if controller is not None else 0
            memory = state.memory.apply_block(events, block_indices={state.owner_id: index},
                prior_probabilities=self.priors, prior_contract_sha256=self.prior_contract_sha256).state
            history = state.source_history + item.block.token_ids
            history = history[-self.framing.history_tokens:] if self.framing.history_tokens else ()
            outputs.append(NativeTrajectoryState(state.owner_name, state.owner_id, memory, history, self._binding))
        return tuple(outputs)

    def query_batch(self, inputs):
        if not torch.is_grad_enabled():
            raise RuntimeError("query_batch must preserve the reader graph")
        outputs = []
        for item in inputs:
            state = self._state(item)
            ids, labels = item.block.pre_shifted()
            if not ids:
                outputs.append(QueryResult(0., 0))
                continue
            ids = torch.tensor([ids], device=self.device, dtype=torch.long)
            labels = torch.tensor([labels], device=self.device, dtype=torch.long)
            valid = torch.ones_like(ids, dtype=torch.bool)
            frame = NativeForwardFrame(ids, valid, valid, labels, torch.zeros_like(valid),
                                       torch.zeros_like(valid), state.owner_id)
            payload = (self.bridge.prepare_query(state.memory.reader_payload()).reader_payload
                       if self.bridge is not None else None)
            view = state.memory.reader_view(payload)
            binding = build_native_read_batch(view.native_rows, view.native_masks,
                torch.tensor([state.owner_id], device=self.device), self.adapter.layout, detach=False)
            unigram = self._unigram_read(frame, view)
            losses, _ = self.adapter.run_native(lambda: self.query_forward(frame, unigram),
                input_ids=ids, valid_mask=valid, owner_ids=binding.local_owner_ids,
                mode="query", state=binding.state)
            if (not isinstance(losses, Tensor) or losses.shape != labels.shape
                    or losses.device != labels.device or not losses.is_floating_point()
                    or not bool(torch.isfinite(losses).all())):
                raise ValueError("native query must return finite unreduced [1,T] token losses")
            loss = losses.masked_select(labels != -100).sum()
            outputs.append(QueryResult(loss, int(labels.ne(-100).sum())))
        return tuple(outputs)

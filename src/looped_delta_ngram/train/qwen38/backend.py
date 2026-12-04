"""Concrete, single-process native training backend with explicit model callbacks.

The backend owns source framing, old-memory reads, writing, and query label
alignment. A model binding must implement both callbacks and consume the
supplied zero-base unigram read at its explicitly selected fusion point.
No fusion architecture, distributed collective schedule or model is guessed.
Runtime lanes are executed serially; the scheduler still owns update boundaries.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from types import MappingProxyType

import torch
from torch import Tensor
from torch.nn import functional as F

from .adjoint import MultiTensorAdjointBridge
from .native_bridge import NativeReadBatch, NativeSourceEncoder, NativeSourceObservation, build_native_read_batch
from .online import OnlineMemory, OnlinePolicy
from .priors import SparsePriorMapping
from .array_priors import ArrayPriorMapping
from .schedule import QueryResult, _tokens
from .writer import TwoBankWriter
from .source_observer import V75SourceObservation, V75SourceObserver
from .expert_code import ExpertCodeIndex, FrozenRouterCodeProvider, validate_codes
from .retrieval import V75NullReadout
from .routing_diagnostics import QueryRoutingAccumulator
from .write_diagnostics import WriteDiagnostics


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
    # Observability only: these never enter model/router inputs or eligibility.
    question_kind: str | None = None
    routing_observer: Callable | None = None
    inference_only: bool = False


@dataclass(frozen=True)
class NativeTrajectoryState:
    owner_name: str
    owner_id: int
    memory: OnlineMemory
    source_history: tuple[int, ...]
    _binding: object
    expert_index: ExpertCodeIndex | None = None


@dataclass(frozen=True)
class EncodedSource:
    state: NativeTrajectoryState
    block_tokens: tuple[int, ...]
    frame: NativeForwardFrame
    observation: NativeSourceObservation
    v75_observation: V75SourceObservation | None = None
    expert_codes: Tensor | None = None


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

    Each instance is for exactly one optimizer update. Ordinary sessions start
    fresh owners; explicit long-stream sessions can bind detached states with
    set_initial_states at an update boundary. Graphs never cross that boundary.
    """
    def __init__(self, *, adapter, output_layer, writer: TwoBankWriter,
                 feature_producer: Callable, policy: OnlinePolicy,
                 prior_probabilities: Mapping, prior_contract_sha256: str,
                 framing: SourceFraming, source_forward: Callable, query_forward: Callable,
                 fusion_identity: str, execution_topology: str,
                 bridge: MultiTensorAdjointBridge | None = None, caps_provider: Callable | None = None,
                 source_observer: V75SourceObserver | None = None, read_scope=None,
                 expert_provider: FrozenRouterCodeProvider | None = None, inference_only: bool = False):
        if execution_topology != "single_process":
            raise ValueError("this backend has no distributed collective implementation")
        if not isinstance(fusion_identity, str) or not fusion_identity.strip():
            raise ValueError("an explicit model unigram-fusion binding identity is required")
        if not isinstance(writer, TwoBankWriter) or not isinstance(policy, OnlinePolicy):
            raise TypeError("writer and policy must use the two-bank training interfaces")
        if type(inference_only) is not bool or (inference_only and
                (policy.readout != "v8_clean" or bridge is not None or writer.training)):
            raise ValueError("inference_only requires an eval-mode V8 clean writer and no adjoint bridge")
        if not isinstance(framing, SourceFraming):
            raise TypeError("source framing must be explicit")
        if any(not callable(fn) for fn in (feature_producer, source_forward, query_forward)):
            raise TypeError("feature producer and both model callbacks must be callable")
        if caps_provider is not None and not callable(caps_provider):
            raise TypeError("caps_provider must be callable when supplied")
        if bridge is not None and not isinstance(bridge, MultiTensorAdjointBridge):
            raise TypeError("bridge must be the scheduler's registered adjoint bridge")
        if source_observer is not None and not isinstance(source_observer, V75SourceObserver):
            raise TypeError("source_observer must bind actual attention and frozen successor observations")
        if (writer.successor_config.mode != "none") != (source_observer is not None):
            raise ValueError("enabled successor features require their source-only observation path")
        if (policy.readout in ("v75_slots", "v8_clean")) != (read_scope is not None):
            raise ValueError("read scope must match the selected online policy")
        clean = policy.readout == "v8_clean"
        if clean != (getattr(read_scope, "readout_mode", None) == "v8_clean"):
            raise ValueError("V8 clean requires its exact-row read scope")
        if clean:
            from .source_observer import FrozenInputSuccessorLookup
            if (writer.successor_config.mode != "input_embedding" or source_observer is None
                    or not isinstance(source_observer.successor_lookup, FrozenInputSuccessorLookup)):
                raise ValueError("V8 clean requires source-only input embedding successors")
            if expert_provider is not None and not inference_only:
                raise ValueError("V8 clean expert fallback is inference only")
        if read_scope is not None:
            if (getattr(read_scope, "adapter", None) is not adapter
                    or not callable(getattr(read_scope, "bind", None))):
                raise ValueError("contextual readout must bind this native adapter")
            for callback in (source_forward, query_forward):
                binding = getattr(callback, "__self__", None)
                if getattr(binding, "fusion_scope", None) is not read_scope:
                    raise ValueError("both native callbacks must use the declared contextual read scope")
        if expert_provider is not None:
            if (not isinstance(expert_provider, FrozenRouterCodeProvider) or read_scope is None
                    or expert_provider.adapter is not adapter
                    or expert_provider.binding is not getattr(query_forward, "__self__", None)
                    or policy.state_caps.native.mode != "native_relative"):
                raise ValueError("expert fallback requires a bound provider, read scope and receiver-relative cap")
        if prior_contract_sha256 != policy.frequency_contract_sha256:
            raise ValueError("prior contract differs from the online policy")
        if not isinstance(prior_probabilities, Mapping):
            raise TypeError("prior probabilities must be a frozen mapping")
        self.adapter, self.writer, self.feature_producer = adapter, writer, feature_producer
        self.encoder = NativeSourceEncoder(adapter, output_layer)
        self.policy, self.framing, self.bridge = policy, framing, bridge
        if isinstance(prior_probabilities, (ArrayPriorMapping, SparsePriorMapping)):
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
        self.source_observer, self.read_scope = source_observer, read_scope
        # Expose the actually bound precision implementation, including source
        # hashes, for the real runtime's frozen calibration/run manifest.
        self.readout_contract = (None if read_scope is None else
            json.loads(json.dumps(read_scope.contract(), sort_keys=True, allow_nan=False)))
        self.inference_only, self.expert_provider = inference_only, expert_provider
        self._provider_contract = None if expert_provider is None else expert_provider.contract()
        self.expert_contract = self._provider_contract
        if clean and expert_provider is not None:
            self.expert_contract = {"provider_identity_sha256": expert_provider.identity_sha256,
                "mode": "v8_clean_inference", "readout": self.readout_contract}
        self.device = next(writer.parameters()).device
        self._owners: dict[str, int] = {}
        self._initial_states: dict[str, NativeTrajectoryState] = {}
        self._initial_states_set = False
        self._next_owner = 0
        self._binding = object()
        self._null_routing = None if clean else QueryRoutingAccumulator()
        self._write_diagnostics = WriteDiagnostics(clean=clean)

    def null_routing_statistics(self):
        """Detached per-update query counts; see routing_diagnostics for denominators."""
        accumulator = getattr(self, "_null_routing", None)
        return accumulator.snapshot() if accumulator is not None else {}

    def memory_diagnostics(self):
        """One update's detached write/read numbers; no training decisions."""
        writes = getattr(self, "_write_diagnostics", None)
        result = writes.snapshot() if writes is not None else {}
        if self.policy.readout != "v8_clean":
            result["routing"] = self.null_routing_statistics()
        return result

    def set_initial_states(self, states: Mapping[str, NativeTrajectoryState]):
        """Explicit TBPTT boundary: rebind detached persistent states once.

        Pass paused owners as well to reserve their numeric address namespace.
        Merely binding a state does not execute it or advance any block clock.
        Ordinary fresh-update sessions never call this method.
        """
        if self._owners or self._initial_states_set:
            raise RuntimeError("initial continuation states require a fresh unused backend")
        if not isinstance(states, Mapping):
            raise TypeError("initial states must be an owner-name mapping")
        rebound, seen = {}, set()
        for name, state in states.items():
            if (not isinstance(state, NativeTrajectoryState) or type(name) is not str
                    or not name.strip() or state.owner_name != name
                    or type(state.owner_id) is not int or state.owner_id < 0 or state.owner_id in seen
                    or state.memory.policy != self.policy or state.memory.native.rows.device != self.device
                    or type(state.source_history) is not tuple
                    or len(state.source_history) > self.framing.history_tokens
                    or any(type(token) is not int or token < 0 for token in state.source_history)):
                raise ValueError("continuation owner, policy, device or source history differs")
            for bank in (state.memory.native, state.memory.unigram):
                if bool((bank.rows.owner_ids != state.owner_id).any()):
                    raise ValueError("continuation memory contains a different owner's rows")
            if any(owner != state.owner_id for owner, _ in state.memory.controllers):
                raise ValueError("continuation controller belongs to a different owner")
            tensors = [*state.memory.reader_payload().values(), state.memory.native.scores,
                       state.memory.unigram.scores, state.memory.native.rows.base_rows,
                       state.memory.unigram.rows.base_rows]
            if any(value.requires_grad or value.grad_fn is not None for value in tensors):
                raise ValueError("continuation states must be detached at an optimizer-update boundary")
            self._validate_expert_index(state)
            seen.add(state.owner_id)
            rebound[name] = replace(state, _binding=self._binding)
        self._initial_states = rebound
        self._initial_states_set = True
        self._next_owner = max(seen, default=-1) + 1

    def create_state(self, owner_id):
        if not isinstance(owner_id, str) or not owner_id.strip() or owner_id in self._owners:
            raise ValueError("each backend needs a fresh, unique trajectory owner")
        if owner_id in self._initial_states:
            state = self._initial_states[owner_id]
            self._owners[owner_id] = state.owner_id
            return state
        owner = self._next_owner
        self._next_owner += 1
        self._owners[owner_id] = owner
        expert = (None if getattr(self, "expert_provider", None) is None else ExpertCodeIndex.empty(
            self.expert_provider.config, device=self.device,
            provider_identity_sha256=self.expert_provider.identity_sha256))
        return NativeTrajectoryState(owner_id, owner, OnlineMemory.empty(self.policy, device=self.device), (), self._binding, expert)

    def _validate_expert_index(self, state):
        if (state.expert_index is None) != (getattr(self, "expert_provider", None) is None):
            raise ValueError("trajectory expert mode differs from this backend")
        if state.expert_index is not None:
            if (state.expert_index.config != self.expert_provider.config
                    or state.expert_index.provider_identity_sha256 != self.expert_provider.identity_sha256):
                raise ValueError("trajectory expert code/provider/calibration identity differs")
            state.expert_index.check_memory(state.memory)

    def _state(self, item):
        state = item.state
        if (not isinstance(state, NativeTrajectoryState) or state.owner_name != item.owner_id
                or state._binding is not self._binding
                or self._owners.get(item.owner_id) != state.owner_id or state.memory.policy != self.policy):
            raise ValueError("input state does not belong to this trajectory/backend")
        self._validate_expert_index(state)
        return state

    def _expert_codes(self, frame):
        if self.expert_provider is None:
            return None
        if self.expert_provider.contract() != self._provider_contract:
            raise ValueError("frozen expert provider or calibration changed during the update")
        codes = self.expert_provider(frame)
        validate_codes(codes, self.expert_provider.config, shape=frame.input_ids.shape, device=frame.input_ids.device)
        return codes

    def _source_frame(self, state, tokens):
        f = self.framing
        if (isinstance(self.priors, (ArrayPriorMapping, SparsePriorMapping)) and len(tokens) < 128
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
        if self.read_scope is not None:
            # Contextual reads need the actual pre-PLE hidden state. Their
            # snapshot is bound around the forward, and the scope computes the
            # contribution at that native boundary instead of reading early.
            return torch.zeros((*ids.shape, 2560), device=ids.device, dtype=torch.float32)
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
            # The writer registers these codes on active rows for later queries.
            expert_codes = self._expert_codes(frame)
            unigram = self._unigram_read(frame, state.memory)
            scope = (self.read_scope.bind(frame, state.memory.reader_view())
                     if self.read_scope is not None else nullcontext())
            capture = (self.source_observer.observe(frame)
                       if self.source_observer is not None else nullcontext(None))
            with scope, capture as auxiliary:
                observation = self.encoder.encode(lambda: self.source_forward(frame, unigram),
                    input_ids=frame.input_ids, valid_mask=frame.address_mask, write_mask=frame.write_mask,
                    owner_ids=torch.tensor([state.owner_id], device=self.device),
                    bank=state.memory.native.rows, masks=state.memory.native.masks,
                    base_only=self.policy.readout == "v8_clean")
            outputs.append(EncodedSource(state, item.block.token_ids, frame, observation,
                                         None if auxiliary is None else auxiliary.result, expert_codes))
        return tuple(outputs)

    def write_batch(self, inputs, encoded):
        if not torch.is_grad_enabled() and not self.inference_only:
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
            feature_kwargs = ({} if source.v75_observation is None else
                              {"summed_attention": source.v75_observation.summed_attention})
            features = self.feature_producer(observation.hidden, source.frame.feature_mask, **feature_kwargs)
            caps = {"native_caps": None, "unigram_caps": None}
            if self.caps_provider is not None:
                caps = self.caps_provider(source)
                if not isinstance(caps, Mapping) or set(caps) != {"native_caps", "unigram_caps"}:
                    raise ValueError("caps provider must specify both bank cap tensors")
            base = observation.writer_base()
            successor = None if source.v75_observation is None else source.v75_observation.successor
            events = self.writer(features, base, observation.input_ids,
                state.memory.memory, owner_ids=observation.owner_ids, successor=successor, **caps)
            codes = None
            if self.policy.readout == "v75_slots":
                codes = {name: getattr(self.read_scope, name + "_gate").encode_events(
                    *self.writer.event_code_inputs(features, base, bank=name))
                    for name in ("native", "unigram")}
            controller = state.memory.controllers.get((state.owner_id, self.policy.populations[0].name))
            index = controller.ledger.block_count if controller is not None else 0
            memory = state.memory.apply_block(events, block_indices={state.owner_id: index},
                prior_probabilities=self.priors, prior_contract_sha256=self.prior_contract_sha256,
                event_codes=codes, diagnostics=self._write_diagnostics).state
            expert_index = state.expert_index
            if expert_index is not None:
                if source.expert_codes is None:
                    raise ValueError("source encoding lacks its frozen expert address codes")
                # Writer event order is (batch, token[, native head]). Each
                # token uses its frozen code for all sixteen native events.
                token_codes = source.expert_codes[source.frame.write_mask]
                expert_events = {"unigram": token_codes,
                                 "native": token_codes.repeat_interleave(16, dim=0)}
                expert_index = expert_index.updated(memory, events, expert_events)
            history = state.source_history + item.block.token_ids
            history = history[-self.framing.history_tokens:] if self.framing.history_tokens else ()
            outputs.append(NativeTrajectoryState(state.owner_name, state.owner_id, memory, history, self._binding, expert_index))
        return tuple(outputs)

    def query_batch(self, inputs):
        if not torch.is_grad_enabled() and not self.inference_only:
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
            observer = (self._null_routing.observer(item.block.question_kind)
                        if self.policy.readout == "v75_slots" and any(isinstance(getattr(self.read_scope, bank + "_gate"), V75NullReadout)
                            for bank in ("native", "unigram")) else None)
            frame = NativeForwardFrame(ids, valid, valid, labels, torch.zeros_like(valid),
                                       torch.zeros_like(valid), state.owner_id,
                                       question_kind=item.block.question_kind, routing_observer=observer,
                                       inference_only=self.inference_only)
            expert_codes = self._expert_codes(frame)
            payload = (self.bridge.prepare_query(state.memory.reader_payload()).reader_payload
                       if self.bridge is not None else None)
            view = state.memory.reader_view(payload)
            owners = torch.tensor([state.owner_id], device=self.device)
            if self.policy.readout == "v8_clean":
                binding = NativeReadBatch.base_only(owners)
            else:
                binding = build_native_read_batch(view.native_rows, view.native_masks, owners, self.adapter.layout,
                    detach=self.inference_only and not torch.is_grad_enabled())
            unigram = self._unigram_read(frame, view)
            scope = (self.read_scope.bind(frame, view, expert_index=state.expert_index,
                        expert_codes=expert_codes, native_state_cap=self.policy.state_caps.native)
                     if self.read_scope is not None else nullcontext())
            with scope, (observer if observer is not None else nullcontext()):
                losses, _ = self.adapter.run_native(lambda: self.query_forward(frame, unigram),
                    input_ids=ids, valid_mask=valid, owner_ids=binding.local_owner_ids,
                    mode=binding.adapter_mode, state=binding.state)
            if (not isinstance(losses, Tensor) or losses.shape != labels.shape
                    or losses.device != labels.device or not losses.is_floating_point()
                    or not bool(torch.isfinite(losses).all())):
                raise ValueError("native query must return finite unreduced [1,T] token losses")
            loss = losses.masked_select(labels != -100).sum()
            outputs.append(QueryResult(loss, int(labels.ne(-100).sum())))
        return tuple(outputs)

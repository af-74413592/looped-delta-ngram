"""First-order reader cotangents for arbitrary dense memory snapshot tensors.

The reader sees detached copies; writers must keep using their original history
tensors. Normal reader ``loss.backward()`` accumulates both the copies' gradients
and any directly used readout parameters' gradients. One final joint backward
returns the former to the original history, without clearing the latter.

This module does not scale losses, count CE targets, or synchronize replicas.
The caller supplies the intended loss normalization before reader backward.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
import weakref

import torch
from torch import Tensor


_OPTIMIZER_SCOPE: ContextVar[_OptimizerBackwardScope | None] = ContextVar(
    "qwen38_optimizer_backward_scope", default=None)


def _check_managed_access(bridge, action: str) -> None:
    """Observe actual ticket use, never guessed attributes on a backend."""
    scope = _OPTIMIZER_SCOPE.get()
    if scope is not None:
        scope.check_access(bridge, action)


def _reader_gradient_guard(ticket, bridge):
    # Do not create bridge -> ticket -> tensor -> hook -> bridge reference cycles.
    ticket_ref = weakref.ref(ticket)
    bridge_ref = weakref.ref(bridge) if bridge is not None else None

    def check(gradient):
        owner = bridge_ref() if bridge_ref is not None else None
        _check_managed_access(owner, "reader_backward")
        current = ticket_ref()
        if current is None or current.released:
            raise RuntimeError("backward through a released query ticket")
        return gradient
    return check


@dataclass(frozen=True)
class _PayloadEntry:
    name: str
    source: Tensor
    source_version: int
    requires_grad: bool
    reader: Tensor
    reader_version: int


@dataclass(frozen=True)
class _SourceSnapshot:
    """Keep history identity checks after a query's reader copies are freed."""

    payload: Mapping[str, Tensor]
    entries: tuple[tuple[str, Tensor, int, bool], ...]

    def check(self) -> None:
        if (set(self.payload) != {entry[0] for entry in self.entries}
                or any(self.payload[name] is not source
                       for name, source, _, _ in self.entries)):
            raise RuntimeError("original snapshot payload bindings changed")
        for name, source, version, requires_grad in self.entries:
            if source._version != version or source.requires_grad != requires_grad:
                raise RuntimeError(f"original snapshot tensor {name!r} changed in place")


class QueryTicket:
    """Independent reader leaves for one immutable snapshot.

    Every payload field is copied, including constants and unused fields. A
    differentiable mask or code is treated exactly like differentiable values;
    there is no allowlist of field names. Aliases under distinct keys get distinct
    reader copies, whose cotangents are added back to the same source tensor.

    The source mapping, its tensors, and the reader tensors must not be changed
    until the bridge is flushed. Ordinary in-place changes are version-checked.
    Mutations through ``.data``, external storage, or other mechanisms bypassing
    PyTorch version counters are unsupported. Do not step history parameters or
    detach the original history before flushing. Released tickets cannot be used
    for another reader invocation or for subsequent writer updates.
    """

    def __init__(self, payload: Mapping[str, Tensor], *, _bridge=None) -> None:
        _check_managed_access(_bridge, "prepare")
        if not isinstance(payload, Mapping):
            raise TypeError("snapshot payload must be a mapping of string keys to tensors")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("query tickets cannot be created in inference_mode")
        for name, value in payload.items():
            if not isinstance(name, str) or not isinstance(value, Tensor):
                raise TypeError("snapshot payload must contain only string keys and tensors")
            if value.layout != torch.strided:
                raise ValueError("snapshot payload tensors must have dense strided layout")
            if value.is_inference():
                raise ValueError("snapshot tensors must have PyTorch version counters")

        self._source_payload: Mapping[str, Tensor] | None = payload
        self._reader_payload: dict[str, Tensor] = {}
        self._bridge_ref = weakref.ref(_bridge) if _bridge is not None else None
        self._released = False
        entries = []
        for name, source in payload.items():
            reader = source.detach().clone().requires_grad_(source.requires_grad)
            if reader.requires_grad:
                reader.register_hook(_reader_gradient_guard(self, _bridge))
            self._reader_payload[name] = reader
            entries.append(_PayloadEntry(
                name, source, source._version, source.requires_grad,
                reader, reader._version,
            ))
        self._entries = tuple(entries)

    @property
    def reader_payload(self) -> Mapping[str, Tensor]:
        """Read-only field bindings; tensor values must also remain immutable."""
        _check_managed_access(self._bridge_ref() if self._bridge_ref is not None else None,
                              "read")
        if self._released:
            raise RuntimeError("query ticket has been released")
        return MappingProxyType(self._reader_payload)

    @property
    def released(self) -> bool:
        return self._released

    def _check_immutable(self) -> None:
        if self._released:
            raise RuntimeError("query ticket has been released")
        if (set(self._source_payload) != set(self._reader_payload)
                or any(self._source_payload[entry.name] is not entry.source
                       for entry in self._entries)):
            raise RuntimeError("original snapshot payload bindings changed")
        for entry in self._entries:
            if (entry.source._version != entry.source_version
                    or entry.source.requires_grad != entry.requires_grad):
                raise RuntimeError(f"original snapshot tensor {entry.name!r} changed in place")
            if (entry.reader._version != entry.reader_version
                    or entry.reader.requires_grad != entry.requires_grad):
                raise RuntimeError(f"reader snapshot tensor {entry.name!r} changed in place")

    def _release(self) -> None:
        # Clear only reader-copy gradients, never original/readout gradients.
        for entry in self._entries:
            entry.reader.grad = None
        self._entries = ()
        self._source_payload = None
        self._reader_payload.clear()
        self._released = True


class MultiTensorAdjointBridge:
    """Collect all query cotangents, then flush the original history once.

    Snapshots may represent different times of one trajectory or different
    worlds. They may share original tensors. Reader backward may be batched or
    repeated; its accumulated leaf gradients are consumed as-is. Unused payloads
    retain ``grad=None`` rather than creating zero gradients for their parameters.

    ``backward_to_history`` is one-shot, including on failure: it releases all
    tickets and rejects subsequent flushes or new queries. A partial autograd
    failure must not be retried. The caller must finish every intended reader
    backward first. This is a first-order bridge, not a higher-order derivative
    interface, and it neither retains nor reconstructs a consumed history graph.
    """

    def __init__(self) -> None:
        self._tickets: list[QueryTicket] = []
        self._flushed = False
        self._source_snapshots: list[_SourceSnapshot] = []
        self._accumulated: dict[int, tuple[Tensor, Tensor]] = {}
        self._report = {
            "query_tickets": 0, "payload_tensors": 0,
            "differentiable_payloads": 0, "payloads_with_grad": 0,
            "history_tensors_with_grad": 0, "history_backward_calls": 0,
        }

    def prepare_query(self, payload: Mapping[str, Tensor]) -> QueryTicket:
        _check_managed_access(self, "prepare")
        if self._flushed:
            raise RuntimeError("adjoint bridge has already been flushed")
        ticket = QueryTicket(payload, _bridge=self)
        self._tickets.append(ticket)
        return ticket

    def _collect_pending(self) -> None:
        # Check the whole query batch before consuming any of its cotangents.
        for ticket in self._tickets:
            ticket._check_immutable()
        with torch.no_grad():
            for ticket in self._tickets:
                self._source_snapshots.append(_SourceSnapshot(ticket._source_payload,
                    tuple((entry.name, entry.source, entry.source_version, entry.requires_grad)
                          for entry in ticket._entries)))
                self._report["query_tickets"] += 1
                self._report["payload_tensors"] += len(ticket._entries)
                for entry in ticket._entries:
                    if not entry.requires_grad:
                        continue
                    self._report["differentiable_payloads"] += 1
                    gradient = entry.reader.grad
                    if gradient is None:
                        continue
                    self._report["payloads_with_grad"] += 1
                    gradient = gradient.detach()
                    if gradient.layout != torch.strided:
                        gradient = gradient.to_dense()
                    key = id(entry.source)
                    if key in self._accumulated:
                        self._accumulated[key][1].add_(gradient)
                    else:
                        self._accumulated[key] = (entry.source, gradient.clone())
        for ticket in self._tickets:
            ticket._release()
        self._tickets.clear()

    def _clear(self) -> None:
        for ticket in self._tickets:
            ticket._release()
        self._tickets.clear()
        self._source_snapshots.clear()
        self._accumulated.clear()

    def collect_query_cotangents(self) -> None:
        """Consume pending reader gradients and release copies before the next query.

        This performs no history backward. Original tensors and their immutable
        identity checks remain alive until the final joint VJP. Repeated source
        identities accumulate into one cotangent. The caller must finish all
        reader backward calls using these tickets before collecting them; cached
        leaves from a collected ticket reject later backward. A collection
        failure consumes the bridge, just like a failed final flush.
        """
        _check_managed_access(self, "collect")
        if self._flushed:
            raise RuntimeError("adjoint bridge has already been flushed")
        try:
            self._collect_pending()
        except BaseException:
            self._flushed = True
            self._clear()
            raise

    def backward_to_history(self) -> dict[str, int]:
        """Add reader cotangents to history gradients in one joint backward.

        Duplicate source tensor identities are merged before backward. Distinct
        source tensors with overlapping autograd histories remain distinct
        outputs of the same backward call, preserving early-write gradients.
        No loss/token divisor is applied here. Returned counts are diagnostics,
        not CE-token or loss accounting.
        """
        _check_managed_access(self, "history_backward")
        if self._flushed:
            raise RuntimeError("adjoint bridge has already been flushed")
        self._flushed = True
        try:
            self._collect_pending()
            # Also recheck sources whose reader copies were released earlier.
            for snapshot in self._source_snapshots:
                snapshot.check()
            report = dict(self._report)
            report["history_tensors_with_grad"] = len(self._accumulated)
            if self._accumulated:
                sources, cotangents = zip(*self._accumulated.values())
                torch.autograd.backward(sources, cotangents)
                report["history_backward_calls"] = 1
            return report
        finally:
            self._clear()

    def discard(self) -> None:
        """Release unconsumed tickets without a history backward, once only.

        Use for a cancelled low-level update. The optimizer helper owns this
        cleanup for its registered bridge and forbids backend-initiated discard.
        """
        _check_managed_access(self, "discard")
        if self._flushed:
            raise RuntimeError("adjoint bridge has already been flushed")
        self._flushed = True
        self._clear()


@dataclass(frozen=True)
class DirectBackward:
    """Explicit local optimizer recipe for an ordinary complete loss graph.

    Adjoint ticket creation, access and gradient use are forbidden while this
    recipe runs. A backend must not detach its own history manually either;
    arbitrary user-created detach operations are outside this supported API.
    """


@dataclass(frozen=True)
class AdjointBackward:
    """Explicit local recipe owning one fresh bridge for exactly one update.

    The backend must use this exact bridge when preparing query snapshots.
    The helper backpropagates the normalized query objective, flushes writer
    history, then clips/steps. Readout parameters receive their direct query
    gradients normally. Create a fresh bridge/recipe for the next update.
    """

    bridge: MultiTensorAdjointBridge

    def __post_init__(self):
        if type(self.bridge) is not MultiTensorAdjointBridge:
            raise TypeError("AdjointBackward requires a MultiTensorAdjointBridge")


@dataclass(frozen=True)
class StreamingAdjointBackward:
    """Explicit bounded-reader recipe, with one final writer-history VJP.

    Queries in each ready wave are split into batches of at most
    ``query_batch_size``; the default is one query. Each batch backpropagates
    its loss sum divided by the full update's pre-counted target count, then
    releases reader copies before executing the next batch or source write.
    This explicit batching choice may change native MoE/RNG realizations; it
    does not assert equivalence of unmeasured stochastic native executions.
    Writer history and accumulated source cotangents remain live until the
    update ends. This is not truncated writer backpropagation.
    """

    bridge: MultiTensorAdjointBridge
    query_batch_size: int = 1

    def __post_init__(self):
        if type(self.bridge) is not MultiTensorAdjointBridge:
            raise TypeError("StreamingAdjointBackward requires a MultiTensorAdjointBridge")
        if type(self.query_batch_size) is not int or self.query_batch_size < 1:
            raise ValueError("query_batch_size must be a positive integer")


class _OptimizerBackwardScope:
    """Owned first-order backward phases used only by run_optimizer_update."""

    def __init__(self, recipe) -> None:
        if type(recipe) not in (DirectBackward, AdjointBackward, StreamingAdjointBackward):
            raise TypeError("backward must be DirectBackward(), AdjointBackward(bridge) or StreamingAdjointBackward(bridge)")
        self.bridge = recipe.bridge if type(recipe) is not DirectBackward else None
        self.streaming = type(recipe) is StreamingAdjointBackward
        self.query_batch_size = recipe.query_batch_size if self.streaming else None
        self.mode = "streaming_adjoint" if self.streaming else "adjoint" if self.bridge is not None else "direct"
        self._query_backward_calls = 0
        self.phase = "new"
        self._failed = False

    def __enter__(self):
        if _OPTIMIZER_SCOPE.get() is not None:
            raise RuntimeError("nested optimizer backward scopes are unsupported")
        if self.bridge is not None and (self.bridge._flushed or self.bridge._tickets
                                       or self.bridge._source_snapshots):
            raise RuntimeError("an optimizer update requires a fresh, unused adjoint bridge")
        self.phase = "execute"
        self._token = _OPTIMIZER_SCOPE.set(self)
        return self

    def check_access(self, bridge, action):
        if self.bridge is None:
            self._failed = True
            raise RuntimeError("DirectBackward forbids adjoint query tickets")
        if bridge is not self.bridge:
            self._failed = True
            raise RuntimeError("adjoint query ticket belongs to an unregistered bridge")
        permitted = {
            "prepare": ("query_forward",) if self.streaming else ("execute",),
            "read": ("query_forward", "query_backward") if self.streaming else ("execute", "query_backward"),
            "reader_backward": ("query_backward",),
            "history_backward": ("history_backward",),
            "discard": ("cleanup",),
            "collect": ("collect",),
        }
        if self.phase not in permitted[action]:
            self._failed = True
            raise RuntimeError(f"adjoint {action} is not allowed during {self.phase}")

    def begin_query_batch(self) -> None:
        if not self.streaming or self.phase != "execute":
            raise RuntimeError("streamed query batches require their registered execution scope")
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated by an earlier protocol violation")
        self.phase = "query_forward"

    def backward_query_batch(self, objective: Tensor | None) -> None:
        if not self.streaming or self.phase != "query_forward":
            raise RuntimeError("a streamed query batch can be backpropagated only once")
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated by an earlier protocol violation")
        self.phase = "query_backward"
        if objective is not None and objective.requires_grad:
            objective.backward()
            self._query_backward_calls += 1
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated during query backward")
        self.phase = "collect"
        self.bridge.collect_query_cotangents()
        self.phase = "execute"

    def finish_streaming(self, *, has_targets: bool) -> dict[str, int | str]:
        if not self.streaming or self.phase != "execute":
            raise RuntimeError("a streaming update can be finalized only once")
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated by an earlier protocol violation")
        report = {"mode": self.mode, "query_backward_calls": self._query_backward_calls,
                  "history_backward_calls": 0, "query_batch_size": self.query_batch_size}
        if has_targets:
            self.phase = "history_backward"
            report.update(self.bridge.backward_to_history())
        else:
            self.phase = "cleanup"
            report["discarded_query_tickets"] = self.bridge._report["query_tickets"] + len(self.bridge._tickets)
            self.bridge.discard()
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated during history backward")
        self.phase = "finished"
        return report

    def backward(self, objective: Tensor | None) -> dict[str, int | str]:
        if self.streaming or self.phase != "execute":
            raise RuntimeError("an optimizer objective can be backpropagated only once")
        if self._failed:
            raise RuntimeError("optimizer backward scope was invalidated by an earlier protocol violation")
        report = {"mode": self.mode, "query_backward_calls": 0, "history_backward_calls": 0}
        if objective is None:
            # No targets must not materialize gradients or advance optimizer
            # momentum/decay, even if a backend produced zero-target tickets.
            self.phase = "cleanup"
            if self.bridge is not None:
                report["discarded_query_tickets"] = len(self.bridge._tickets)
                self.bridge.discard()
        else:
            self.phase = "query_backward"
            if objective.requires_grad:
                objective.backward()
                report["query_backward_calls"] = 1
            if self._failed:
                raise RuntimeError("optimizer backward scope was invalidated during query backward")
            self.phase = "history_backward"
            if self.bridge is not None:
                report.update(self.bridge.backward_to_history())
            if self._failed:
                raise RuntimeError("optimizer backward scope was invalidated during history backward")
        self.phase = "finished"
        return report

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.phase = "cleanup"
            if self.bridge is not None and not self.bridge._flushed:
                self.bridge.discard()
        finally:
            self.phase = "closed"
            _OPTIMIZER_SCOPE.reset(self._token)
        return False

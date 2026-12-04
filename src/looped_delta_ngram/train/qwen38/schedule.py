"""One-update causal batching, independent of any model or distributed runtime.

Plans use standard Hugging Face causal labels: the reader shifts logits/labels
once, and labels[0] is always ignored. Writer blocks contain source tokens only.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Protocol, Sequence


def _tokens(values, *, labels=False, allow_empty=False) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("token IDs must be an integer sequence")
    values = tuple(values)
    if (not values and not allow_empty) or any(
        type(value) is not int or (value < 0 and not (labels and value == -100))
        for value in values
    ):
        raise ValueError("token IDs must be nonnegative; only labels may use -100")
    return values


def normalize_question_kind(value, *, allow_raw=False):
    """Explicit observability metadata only; never derive it from token IDs."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("question_kind must be memory, unknown/absent, common or None")
    value = "unknown" if value == "absent" else value
    allowed = ("memory", "unknown", "common", "raw") if allow_raw else ("memory", "unknown", "common")
    if value not in allowed:
        raise ValueError("question_kind must explicitly identify a supported question category")
    return value


@dataclass(frozen=True)
class WriteBlock:
    token_ids: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "token_ids", _tokens(self.token_ids))
        if len(self.token_ids) > 128:
            raise ValueError("a source write block may contain at most 128 tokens")


@dataclass(frozen=True)
class QueryBlock:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    question_kind: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "input_ids", _tokens(self.input_ids))
        object.__setattr__(self, "labels", _tokens(self.labels, labels=True))
        object.__setattr__(self, "question_kind", normalize_question_kind(self.question_kind, allow_raw=True))
        if len(self.input_ids) != len(self.labels) or self.labels[0] != -100:
            raise ValueError("causal labels must match input length and ignore position zero")
        if any(label != -100 and label != token for token, label in zip(self.input_ids, self.labels)):
            raise ValueError("unmasked causal labels must identify their input tokens")

    @property
    def target_count(self) -> int:
        return sum(label != -100 for label in self.labels[1:])

    def pre_shifted(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Unpadded native prediction inputs and already-aligned target labels.

        Position t consumes input_ids[t] and predicts labels[t+1]. The final
        unscored input token is removed, not forwarded as an extra MoE token.
        A native loss consuming this pair must not perform another shift.
        Runtime padding and zero-work collective lanes remain adapter concerns.
        """
        return self.input_ids[:-1], self.labels[1:]


@dataclass(frozen=True)
class Trajectory:
    id: str
    operations: tuple[WriteBlock | QueryBlock, ...]
    world_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("trajectory id must be nonblank and independent of world identity")
        if self.world_id is not None and (not isinstance(self.world_id, str) or not self.world_id.strip()):
            raise ValueError("world_id must be nonblank when provided")
        object.__setattr__(self, "operations", tuple(self.operations))
        if any(not isinstance(op, (WriteBlock, QueryBlock)) for op in self.operations):
            raise ValueError("trajectory operations must be write/query blocks")


@dataclass(frozen=True)
class UpdatePlan:
    kind: str
    trajectories: tuple[Trajectory, ...]

    def __post_init__(self):
        if self.kind not in ("qa", "raw"):
            raise ValueError("update kind must be qa or raw")
        object.__setattr__(self, "trajectories", tuple(self.trajectories))
        if any(not isinstance(item, Trajectory) for item in self.trajectories):
            raise ValueError("an update contains trajectories, never other updates")
        if len({item.id for item in self.trajectories}) != len(self.trajectories):
            raise ValueError("trajectory owner IDs must be unique within an update")

    @property
    def target_count(self) -> int:
        return sum(op.target_count for item in self.trajectories for op in item.operations
                   if isinstance(op, QueryBlock))


def make_qa_trajectory(trajectory_id: str, source_blocks: Sequence[Sequence[int]],
                       prompt_ids: Sequence[int], target_ids: Sequence[int], *,
                       world_id: str | None = None, question_kind: str | None = None) -> Trajectory:
    """Preserve each source boundary and give this question its own owner state."""
    prompt, target = _tokens(prompt_ids), _tokens(target_ids)
    operations = []
    for source in source_blocks:
        source = _tokens(source)
        operations.extend(WriteBlock(source[start:start + 128]) for start in range(0, len(source), 128))
    operations.append(QueryBlock(prompt + target, (-100,) * len(prompt) + target,
                                 normalize_question_kind(question_kind)))
    return Trajectory(trajectory_id, tuple(operations), world_id)


def make_raw_trajectory(trajectory_id: str, token_ids: Sequence[int], *,
                        prefix_tokens: int = 128, world_id: str | None = None) -> Trajectory:
    """Single-article 512-token warmup/score blocks and 128-token writes.

    Prefix tokens are query context, never an extra write or supervised label.
    Score before writing the current block; the final block is scored only.
    Do not flatten article boundaries when using this helper. WriteBlock carries
    only new tokens; the backend supplies its declared source framing/read masks
    and crops returned features to new tokens. This unframed plan does not choose
    source context. Next-token observations stop at each new-token block.
    """
    tokens = _tokens(token_ids)
    if type(prefix_tokens) is not int or not 1 <= prefix_tokens <= 128:
        raise ValueError("raw query prefix_tokens must be between 1 and 128")
    if len(tokens) <= 512:
        raise ValueError("raw training needs a scored continuation after its 512-token warmup")
    operations = []
    for start in range(0, len(tokens), 512):
        current = tokens[start:start + 512]
        if start:
            prefix = tokens[max(0, start - prefix_tokens):start]
            operations.append(QueryBlock(prefix + current, (-100,) * len(prefix) + current, "raw"))
        if start + len(current) < len(tokens):
            operations.extend(WriteBlock(current[offset:offset + 128])
                              for offset in range(0, len(current), 128))
    return Trajectory(trajectory_id, tuple(operations), world_id)


@dataclass(frozen=True)
class ReadyOperation:
    owner_id: str
    operation_index: int
    block: WriteBlock | QueryBlock


def ready_waves(plan: UpdatePlan) -> tuple[tuple[ReadyOperation, ...], ...]:
    """Never combine optimizer updates or advance one owner twice in a wave."""
    if not isinstance(plan, UpdatePlan):
        raise TypeError("ready_waves accepts exactly one UpdatePlan")
    return tuple(tuple(ReadyOperation(item.id, index, item.operations[index])
                       for item in plan.trajectories if index < len(item.operations))
                 for index in range(max((len(item.operations) for item in plan.trajectories), default=0)))


@dataclass(frozen=True)
class SourceInput:
    owner_id: str
    state: Any
    block: WriteBlock


@dataclass(frozen=True)
class QueryInput:
    owner_id: str
    state: Any
    block: QueryBlock


@dataclass(frozen=True)
class QueryResult:
    loss_sum: Any
    target_count: int


class TrainingBackend(Protocol):
    """All batch results preserve lane order; writes return functional states.

    source_batch runs under no_grad. write_batch and query_batch retain their
    graphs. query_batch performs the standard causal shift exactly once and
    returns unnormalized sums, with no backward, clipping, optimizer or DP work.
    Source framing, readable context and write masks are backend protocol fields,
    not implied by WriteBlock. Source features must align only to its new tokens.
    A native runtime expecting pre-shifted labels needs an explicit conversion
    from QueryBlock's HF labels; it must not shift them a second time.
    For run_optimizer_update, declare DirectBackward(), AdjointBackward(bridge)
    or StreamingAdjointBackward(bridge) explicitly. Adjoint query_batch must use only that registered bridge and
    must not perform its own backward/flush. Direct backends cannot use tickets.
    The streaming recipe calls query_batch with explicitly bounded chunks and
    releases each query's reader graph before another chunk/source execution.
    Backends must not cache reader leaves/graphs for later queries or writes.
    """
    def create_state(self, owner_id: str) -> Any: ...
    def source_batch(self, inputs: tuple[SourceInput, ...]) -> Sequence[Any]: ...
    def write_batch(self, inputs: tuple[SourceInput, ...], encoded: tuple[Any, ...]) -> Sequence[Any]: ...
    def query_batch(self, inputs: tuple[QueryInput, ...]) -> Sequence[QueryResult]: ...


@dataclass(frozen=True)
class UpdateResult:
    loss_sum: Any
    target_count: int
    normalized_loss: Any | None
    write_blocks: int
    written_tokens: int
    query_blocks: int
    query_input_tokens: int
    targets_by_owner: tuple[tuple[str, int], ...]
    final_states: tuple[tuple[str, Any], ...]


def _torch_if_available():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return None
    return torch


def _batch_result(values, count, label):
    values = tuple(values)
    if len(values) != count:
        raise ValueError(f"{label} returned a different lane count")
    return values


def _check_query_result(result, expected, torch):
    if (not isinstance(result, QueryResult) or type(result.target_count) is not int
            or result.target_count != expected):
        raise ValueError("query target_count differs from shifted unmasked labels")
    loss = result.loss_sum
    if torch is not None and isinstance(loss, torch.Tensor):
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("query loss_sum must be scalar and finite")
        observed = float(loss.detach())
    elif isinstance(loss, Real) and not isinstance(loss, bool) and math.isfinite(loss):
        observed = float(loss)
    else:
        raise ValueError("query loss_sum must be scalar and finite")
    if expected == 0 and observed != 0:
        raise ValueError("a zero-target query must return zero loss_sum")


def execute_update(plan: UpdatePlan, backend: TrainingBackend) -> UpdateResult:
    """Build one complete loss graph; the caller owns backward/clip/step.

    Wave grouping changes only order across independent owners. A query uses
    its state before that owner's next write. No historical state is detached
    here, and the backend must not mutate it. There is no implicit DP scaling.
    """
    waves = ready_waves(plan)
    torch = _torch_if_available()
    if torch is not None and not torch.is_grad_enabled() and not getattr(backend, "inference_only", False):
        raise ValueError("training execution requires gradients enabled")
    states = {item.id: backend.create_state(item.id) for item in plan.trajectories}
    targets = dict.fromkeys(states, 0)
    losses = []
    writes = written = queries = query_tokens = 0
    for wave in waves:
        query_inputs = tuple(QueryInput(item.owner_id, states[item.owner_id], item.block)
                             for item in wave if isinstance(item.block, QueryBlock))
        if query_inputs:
            results = _batch_result(backend.query_batch(query_inputs), len(query_inputs), "query_batch")
            for item, result in zip(query_inputs, results):
                _check_query_result(result, item.block.target_count, torch)
                losses.append(result.loss_sum)
                targets[item.owner_id] += result.target_count
                queries += 1
                query_tokens += len(item.block.input_ids)
        source_inputs = tuple(SourceInput(item.owner_id, states[item.owner_id], item.block)
                              for item in wave if isinstance(item.block, WriteBlock))
        if source_inputs:
            with torch.no_grad() if torch is not None else nullcontext():
                encoded = _batch_result(backend.source_batch(source_inputs), len(source_inputs), "source_batch")
            updated = _batch_result(backend.write_batch(source_inputs, encoded), len(source_inputs), "write_batch")
            for item, state in zip(source_inputs, updated):
                states[item.owner_id] = state
                writes += 1
                written += len(item.block.token_ids)
    count = sum(targets.values())
    if count != plan.target_count:
        raise ValueError("executed target count differs from the update plan")
    total = sum(losses)
    _check_query_result(QueryResult(total, count), count, torch)
    return UpdateResult(total, count, total / count if count else None,
                        writes, written, queries, query_tokens,
                        tuple(targets.items()), tuple(states.items()))


def _stream_query_batch(backend, inputs, scope, target_divisor, torch):
    """Keep every live query graph local to one bounded forward/backward call."""
    scope.begin_query_batch()
    results = _batch_result(backend.query_batch(inputs), len(inputs), "query_batch")
    for item, result in zip(inputs, results):
        _check_query_result(result, item.block.target_count, torch)
        if result.target_count and not isinstance(result.loss_sum, torch.Tensor):
            raise ValueError("optimizer execution requires a tensor loss")
    count = sum(result.target_count for result in results)
    loss = sum(result.loss_sum for result in results)
    _check_query_result(QueryResult(loss, count), count, torch)
    # A zero-target lane contributes no parameter gradients, even if its
    # backend returned a connected zero. This must not depend on chunk size.
    objective = (sum(result.loss_sum for result in results if result.target_count)
                 / target_divisor) if count else None
    scope.backward_query_batch(objective)
    return loss.detach() if isinstance(loss, torch.Tensor) else loss


def _execute_streaming_update(plan: UpdatePlan, backend: TrainingBackend, scope) -> UpdateResult:
    """Execute the same causal plan, consuming each bounded reader batch in place.

    The immutable plan determines the complete target divisor before any
    backward. Every actual result must match that count. Returned losses are
    detached reporting values; the reader backward has already happened.
    Writer-history backward is intentionally delayed until all writes/queries
    have completed, and is owned by the surrounding optimizer scope.
    """
    torch = _torch_if_available()
    if not torch.is_grad_enabled():
        raise ValueError("training execution requires gradients enabled")
    waves = ready_waves(plan)
    divisor = plan.target_count
    states = {item.id: backend.create_state(item.id) for item in plan.trajectories}
    targets = dict.fromkeys(states, 0)
    total = 0
    writes = written = queries = query_tokens = 0
    for wave in waves:
        query_inputs = tuple(QueryInput(item.owner_id, states[item.owner_id], item.block)
                             for item in wave if isinstance(item.block, QueryBlock))
        for start in range(0, len(query_inputs), scope.query_batch_size):
            chunk = query_inputs[start:start + scope.query_batch_size]
            total = total + _stream_query_batch(backend, chunk, scope, divisor, torch)
            for item in chunk:
                targets[item.owner_id] += item.block.target_count
                queries += 1
                query_tokens += len(item.block.input_ids)
        source_inputs = tuple(SourceInput(item.owner_id, states[item.owner_id], item.block)
                              for item in wave if isinstance(item.block, WriteBlock))
        if source_inputs:
            with torch.no_grad():
                encoded = _batch_result(backend.source_batch(source_inputs), len(source_inputs), "source_batch")
            updated = _batch_result(backend.write_batch(source_inputs, encoded), len(source_inputs), "write_batch")
            for item, state in zip(source_inputs, updated):
                states[item.owner_id] = state
                writes += 1
                written += len(item.block.token_ids)
    count = sum(targets.values())
    if count != divisor:
        raise ValueError("executed target count differs from the update plan")
    _check_query_result(QueryResult(total, count), count, torch)
    return UpdateResult(total, count, total / count if count else None,
                        writes, written, queries, query_tokens,
                        tuple(targets.items()), tuple(states.items()))


@dataclass(frozen=True)
class AppliedUpdate:
    execution: UpdateResult
    gradient_norm: float
    optimizer_step_applied: bool
    backward_report: dict[str, int | str]


def run_optimizer_update(plan: UpdatePlan, backend: TrainingBackend, optimizer, *,
                         backward, clip_norm: float = 1.0) -> AppliedUpdate:
    """One local optimizer boundary; never performs distributed reduction.

    No target or zero total gradient means no Adam momentum/decay/step change.
    ``backward`` must explicitly be DirectBackward(), AdjointBackward(bridge)
    or StreamingAdjointBackward(bridge) from .adjoint. The adjoint recipes own
    a fresh bridge and flush every registered
    writer cotangent before clipping or step. Actual ticket use is checked in
    the optimizer scope, including private/wrong bridges and cached reader
    leaves. No backend attributes are guessed. Backend-created manual detach
    operations are unsupported; this helper cannot inspect arbitrary graphs.

    StreamingAdjointBackward pre-counts the full update's target denominator,
    backpropagates/reclaims each bounded query batch, then flushes history once.
    Its returned losses are detached statistics, not a reusable loss graph.
    Source/write batching and all optimizer boundaries remain unchanged. Query
    chunking is explicit because it can change native MoE or RNG realizations.

    Distributed callers should use execute_update and own the reduction order:
    query backward, history flush, reduction, clipping, then optimizer step.
    A failed forward/backward clears this update's parameter gradients and
    releases its owned tickets; the helper does not retry or step on failure.
    """
    if not isinstance(plan, UpdatePlan):
        raise TypeError("run_optimizer_update accepts exactly one UpdatePlan")
    if getattr(backend, "inference_only", False):
        raise ValueError("an inference-only backend cannot run an optimizer update")
    torch = _torch_if_available()
    if torch is None:
        raise RuntimeError("run_optimizer_update requires torch")
    from .adjoint import _OptimizerBackwardScope
    if (isinstance(clip_norm, bool) or not isinstance(clip_norm, Real)
            or not math.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError("clip_norm must be positive and finite")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if not parameters or len({id(p) for p in parameters}) != len(parameters):
        raise ValueError("optimizer must contain a nonempty set of unique parameters")
    with _OptimizerBackwardScope(backward) as scope:
        optimizer.zero_grad(set_to_none=True)
        try:
            result = (_execute_streaming_update(plan, backend, scope) if scope.streaming
                      else execute_update(plan, backend))
            if result.normalized_loss is not None and not isinstance(result.normalized_loss, torch.Tensor):
                raise ValueError("optimizer execution requires a tensor loss")
            report = (scope.finish_streaming(has_targets=bool(result.target_count)) if scope.streaming
                      else scope.backward(result.normalized_loss))
            if result.normalized_loss is None:
                return AppliedUpdate(result, 0.0, False, report)
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=True))
            applied = norm > 0
            if applied:
                optimizer.step()
            return AppliedUpdate(result, norm, applied, report)
        except BaseException:
            optimizer.zero_grad(set_to_none=True)
            raise

"""Explicit multi-task retention plans contained in one optimizer update.

All tasks write sequentially into one owner's memory. Scheduled queries read
the current state after a declared task, including when they ask about an older
task. A task's reference boundary is immediately after its own final write;
alignment metadata locates that boundary but does not capture a state or hidden
representation. Query inputs contain only their own prompt and causal targets.

This builder does not change the default four-QA/one-raw stream, select a formal
curriculum or drift threshold, or persist memory/graphs across updates. Source
framing and model execution remain explicit backend responsibilities. Ordinary
direct or streaming update execution preserves the complete writer history
inside this single plan; streaming only reclaims query reader graphs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

from .schedule import QueryBlock, Trajectory, UpdatePlan, WriteBlock, normalize_question_kind


_SCHEMA = "qwen38_within_update_retention_v1"
_WRITE_BLOCK_TOKENS = 128
_CURRICULUM_SCHEMA = "qwen38_retention_curriculum_v1"
_RECIPE_SCHEMA = "qwen38_retention_stream_recipe_v1"
_STREAM_SCHEMA = "qwen38_retention_update_stream_v1"
_STATE_KEYS = {"schema", "dataset_sha256", "recipe", "recipe_sha256", "completed_updates", "cursor"}
_CURSOR_KEYS = {"records_consumed", "epoch", "offset"}


def _identifier(name, value):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _tokens(name, values):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must contain nonnegative integer token IDs") from error
    if not result or any(type(value) is not int or value < 0 for value in result):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    return result


def _records(name, values, record_type):
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a nonempty record sequence") from error
    if not result or any(type(value) is not record_type for value in result):
        raise ValueError(f"{name} must be a nonempty sequence of {record_type.__name__}")
    if len({value.id for value in result}) != len(result):
        raise ValueError(f"{name} IDs must be unique")
    return result


def _nonnegative_int(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RetentionTask:
    id: str
    source_blocks: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        _identifier("task id", self.id)
        try:
            blocks = tuple(_tokens("source block", block) for block in self.source_blocks)
        except TypeError as error:
            raise ValueError("source_blocks must be a nonempty sequence of token blocks") from error
        if not blocks:
            raise ValueError("each retention task needs at least one source block")
        object.__setattr__(self, "source_blocks", blocks)


@dataclass(frozen=True)
class RetentionQuery:
    id: str
    task_id: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    question_kind: str | None = None

    def __post_init__(self):
        _identifier("query id", self.id)
        _identifier("query task_id", self.task_id)
        object.__setattr__(self, "prompt_ids", _tokens("prompt_ids", self.prompt_ids))
        object.__setattr__(self, "target_ids", _tokens("target_ids", self.target_ids))
        object.__setattr__(self, "question_kind", normalize_question_kind(self.question_kind))


@dataclass(frozen=True)
class RetentionObservation:
    """Read queries in exactly this order after all writes of after_task_id.

    Query IDs may repeat intentionally. Each occurrence is a separate loss
    contribution, identified by (observation id, query index) in the alignment.
    """

    id: str
    after_task_id: str
    query_ids: tuple[str, ...]

    def __post_init__(self):
        _identifier("observation id", self.id)
        _identifier("after_task_id", self.after_task_id)
        if isinstance(self.query_ids, (str, bytes)):
            raise ValueError("query_ids must be a nonempty sequence of query IDs")
        try:
            queries = tuple(_identifier("scheduled query id", value) for value in self.query_ids)
        except TypeError as error:
            raise ValueError("query_ids must be a nonempty sequence of query IDs") from error
        if not queries:
            raise ValueError("each observation needs at least one query")
        object.__setattr__(self, "query_ids", queries)


@dataclass(frozen=True)
class RetentionTaskBoundary:
    task_id: str
    task_index: int
    reference_id: str
    operation_boundary: int
    written_blocks: int


@dataclass(frozen=True)
class RetentionWriteAlignment:
    operation_index: int
    block_index: int
    task_id: str
    source_block_index: int
    chunk_index: int
    token_start: int
    token_stop: int


@dataclass(frozen=True)
class RetentionQueryAlignment:
    operation_index: int
    observation_id: str
    observation_index: int
    query_index: int
    query_id: str
    task_id: str
    after_task_id: str
    reference_id: str
    reference_operation_boundary: int
    reference_written_blocks: int
    observed_written_blocks: int
    target_count: int


@dataclass(frozen=True)
class RetentionUpdate:
    """One plan plus immutable alignment and a content-bound manifest.

    Operation indices are zero-based in the sole trajectory. A task reference
    operation_boundary is the count of completed operations after its final
    write, before observations at that task. It is not a serialized reference
    memory. Reference IDs are scoped by this manifest's identity. Source
    block_index is the uninterrupted zero-based exposure clock.
    The hash binds token records, task/source boundaries, IDs, schedule order
    and builder semantics; it does not identify a tokenizer, model or backend.
    """

    plan: UpdatePlan
    task_boundaries: tuple[RetentionTaskBoundary, ...]
    write_alignment: tuple[RetentionWriteAlignment, ...]
    query_alignment: tuple[RetentionQueryAlignment, ...]
    manifest_sha256: str
    _manifest_json: str = field(repr=False)

    @property
    def manifest(self) -> dict:
        """Return an independent JSON copy, never mutable builder state."""
        return json.loads(self._manifest_json)


def build_retention_update(*, owner_id: str, tasks, queries, observations) -> RetentionUpdate:
    """Build one shared-owner causal plan with an explicit observation schedule.

    Tasks and observations are never silently sorted. Observation after-task
    positions must be nondecreasing in the supplied task order; queries may
    reference only the current or earlier tasks. Multiple observations at one
    task and repeated queries preserve their supplied order and multiplicity.
    Query-only repetitions never advance the write/exposure clock. ``kind=qa``
    selects the existing query-loss plan interface, not the default four-owner
    QA sampler. No optimizer update or new owner is inserted between tasks.
    """
    _identifier("owner_id", owner_id)
    tasks = _records("tasks", tasks, RetentionTask)
    queries = _records("queries", queries, RetentionQuery)
    observations = _records("observations", observations, RetentionObservation)
    task_indices = {task.id: index for index, task in enumerate(tasks)}
    query_by_id = {query.id: query for query in queries}
    for query in queries:
        if query.task_id not in task_indices:
            raise ValueError(f"query {query.id!r} names an unknown task")
    by_task = {}
    previous = -1
    for index, observation in enumerate(observations):
        if observation.after_task_id not in task_indices:
            raise ValueError(f"observation {observation.id!r} names an unknown after-task")
        position = task_indices[observation.after_task_id]
        if position < previous:
            raise ValueError("observation order must follow nondecreasing task order")
        previous = position
        for query_id in observation.query_ids:
            if query_id not in query_by_id:
                raise ValueError(f"observation {observation.id!r} names an unknown query")
            if task_indices[query_by_id[query_id].task_id] > position:
                raise ValueError("an observation cannot query a future task before its writes")
        by_task.setdefault(observation.after_task_id, []).append((index, observation))

    operations = []
    writes = []
    aligned_queries = []
    boundaries = []
    boundary_by_task = {}
    for task_index, task in enumerate(tasks):
        for source_index, source in enumerate(task.source_blocks):
            for chunk_index, start in enumerate(range(0, len(source), _WRITE_BLOCK_TOKENS)):
                stop = min(start + _WRITE_BLOCK_TOKENS, len(source))
                writes.append(RetentionWriteAlignment(len(operations), len(writes), task.id,
                                                      source_index, chunk_index, start, stop))
                operations.append(WriteBlock(source[start:stop]))
        boundary = RetentionTaskBoundary(task.id, task_index, f"after-task:{task.id}",
                                         len(operations), len(writes))
        boundaries.append(boundary)
        boundary_by_task[task.id] = boundary
        for observation_index, observation in by_task.get(task.id, ()):
            for query_index, query_id in enumerate(observation.query_ids):
                query = query_by_id[query_id]
                reference = boundary_by_task[query.task_id]
                block = QueryBlock(query.prompt_ids + query.target_ids,
                                   (-100,) * len(query.prompt_ids) + query.target_ids,
                                   query.question_kind)
                aligned_queries.append(RetentionQueryAlignment(
                    len(operations), observation.id, observation_index, query_index,
                    query.id, query.task_id, task.id, reference.reference_id,
                    reference.operation_boundary, reference.written_blocks, len(writes),
                    block.target_count))
                operations.append(block)

    plan = UpdatePlan("qa", (Trajectory(owner_id, tuple(operations)),))
    manifest = {
        "schema": _SCHEMA, "owner_id": owner_id, "plan_kind": "qa",
        "memory_lifetime": "one_optimizer_update", "source_chunk_tokens": _WRITE_BLOCK_TOKENS,
        "reference_boundary": "after_own_task_final_write_before_observations",
        "query_input": "own_prompt_plus_causal_target_only",
        "loss_normalization": "sum_all_query_occurrence_targets_once_per_update",
        "tasks": [{"id": task.id, "source_blocks": task.source_blocks} for task in tasks],
        "queries": [{"id": query.id, "task_id": query.task_id, "prompt_ids": query.prompt_ids,
                     "target_ids": query.target_ids,
                     **({"question_kind": query.question_kind} if query.question_kind is not None else {})}
                    for query in queries],
        "observations": [{"id": observation.id, "after_task_id": observation.after_task_id,
                          "query_ids": observation.query_ids} for observation in observations],
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return RetentionUpdate(plan, tuple(boundaries), tuple(writes), tuple(aligned_queries), digest, encoded)


@dataclass(frozen=True)
class RetentionCurriculum:
    """Immutable independent long updates, each with its own complete history.

    Entries must be unchanged build_retention_update results. Their content,
    alignment and manifests are checked together before caching the curriculum
    identity. Repeated entries are allowed and their multiplicity/order is
    bound. Sharing a plan object or owner ID across entries never authorizes
    carrying online memory or graphs across optimizer updates.
    """

    updates: tuple[RetentionUpdate, ...]
    _sha256: str = field(init=False, repr=False)

    def __post_init__(self):
        try:
            updates = tuple(self.updates)
        except TypeError as error:
            raise ValueError("curriculum updates must be a nonempty sequence") from error
        if not updates or any(type(update) is not RetentionUpdate for update in updates):
            raise ValueError("curriculum updates must be a nonempty sequence of RetentionUpdate")
        for update in updates:
            try:
                manifest = update.manifest
                if type(manifest) is not dict or manifest.get("schema") != _SCHEMA:
                    raise ValueError("unsupported retention update manifest")
                expected = build_retention_update(owner_id=manifest["owner_id"],
                    tasks=tuple(RetentionTask(**item) for item in manifest["tasks"]),
                    queries=tuple(RetentionQuery(**item) for item in manifest["queries"]),
                    observations=tuple(RetentionObservation(**item) for item in manifest["observations"]))
                if update != expected:
                    raise ValueError("retention plan, alignment or identity differs from its manifest")
            except (TypeError, KeyError, AttributeError) as error:
                raise ValueError("invalid retention update manifest") from error
        object.__setattr__(self, "updates", updates)
        object.__setattr__(self, "_sha256", _sha256({"schema": _CURRICULUM_SCHEMA,
                                                    "updates": [update.manifest_sha256 for update in updates]}))

    @property
    def sha256(self):
        return self._sha256


@dataclass(frozen=True, kw_only=True)
class RetentionStreamRecipe:
    """Explicit update ordering/exhaustion; no implicit QA/raw ratio.

    SHA256 epoch permutations bind curriculum, seed, epoch and input index.
    This ordering consumes no Python, NumPy or Torch global RNG.
    """

    seed: int
    order: str
    exhaustion: str
    _sha256: str = field(init=False, repr=False)

    def __post_init__(self):
        _nonnegative_int("seed", self.seed)
        if type(self.order) is not str or self.order not in ("fixed", "shuffle_each_epoch"):
            raise ValueError("order must be fixed or shuffle_each_epoch")
        if type(self.exhaustion) is not str or self.exhaustion not in ("stop", "cycle"):
            raise ValueError("exhaustion must be stop or cycle")
        object.__setattr__(self, "_sha256", _sha256(self.state_dict()))

    def state_dict(self):
        return {"schema": _RECIPE_SCHEMA, "seed": self.seed, "order": self.order,
                "exhaustion": self.exhaustion, "shuffle_algorithm": "sha256_sort_v1",
                "memory_lifetime": "one_optimizer_update"}

    @property
    def sha256(self):
        return self._sha256


class RetentionUpdateStream:
    """Peek/commit complete long plans at fresh-memory optimizer boundaries.

    The interface matches TokenizedUpdateStream, but each entry is one explicit
    retention update rather than a member of the default four-QA/one-raw mix.
    A fresh backend/owner memory is required for every entry and cycle. A saved
    cursor records only completed updates: it cannot resume inside a long plan
    or recover live memory/graphs. Restore it alongside matching model, optimizer
    and RNG state, for example through TrainingSession.
    """

    def __init__(self, data: RetentionCurriculum, recipe: RetentionStreamRecipe):
        if type(data) is not RetentionCurriculum or type(recipe) is not RetentionStreamRecipe:
            raise TypeError("retention stream requires RetentionCurriculum and RetentionStreamRecipe")
        self._data, self._recipe = data, recipe
        self._completed_updates = 0
        self._pending: UpdatePlan | None = None
        self._order_cache: dict[int, tuple[int, ...]] = {}

    @property
    def data(self):
        return self._data

    @property
    def recipe(self):
        return self._recipe

    @property
    def completed_updates(self):
        return self._completed_updates

    def _order(self, epoch):
        key = 0 if self.recipe.order == "fixed" else epoch
        if key not in self._order_cache:
            indices = range(len(self.data.updates))
            order = (tuple(indices) if self.recipe.order == "fixed" else tuple(sorted(indices,
                key=lambda index: (_sha256({"schema": "qwen38_retention_epoch_permutation_v1",
                    "dataset_sha256": self.data.sha256, "seed": self.recipe.seed,
                    "epoch": epoch, "input_index": index}), index))))
            self._order_cache[key] = order
            if len(self._order_cache) > 2:
                self._order_cache.pop(next(iter(self._order_cache)))
        return self._order_cache[key]

    def peek(self) -> UpdatePlan:
        if self._pending is not None:
            return self._pending
        if self.recipe.exhaustion == "stop" and self._completed_updates >= len(self.data.updates):
            raise StopIteration("retention curriculum cannot provide another complete update")
        epoch, offset = divmod(self._completed_updates, len(self.data.updates))
        self._pending = self.data.updates[self._order(epoch)[offset]].plan
        return self._pending

    def commit(self):
        if self._pending is None:
            raise RuntimeError("commit requires a successful pending peek; it cannot advance twice")
        self._completed_updates += 1
        self._pending = None
        return self._completed_updates

    def _cursor(self, completed_updates):
        epoch, offset = divmod(completed_updates, len(self.data.updates))
        return {"records_consumed": completed_updates, "epoch": epoch, "offset": offset}

    def state_dict(self):
        return {"schema": _STREAM_SCHEMA, "dataset_sha256": self.data.sha256,
                "recipe": self.recipe.state_dict(), "recipe_sha256": self.recipe.sha256,
                "completed_updates": self._completed_updates, "cursor": self._cursor(self._completed_updates)}

    @classmethod
    def from_state_dict(cls, data: RetentionCurriculum, recipe: RetentionStreamRecipe,
                        state: dict) -> RetentionUpdateStream:
        stream = cls(data, recipe)
        if type(state) is not dict or set(state) != _STATE_KEYS:
            raise ValueError("retention stream state must contain exactly the expected fields")
        if type(state["schema"]) is not str or state["schema"] != _STREAM_SCHEMA:
            raise ValueError("unsupported retention stream schema")
        if type(state["dataset_sha256"]) is not str or state["dataset_sha256"] != data.sha256:
            raise ValueError("retention curriculum identity mismatch")
        if (type(state["recipe"]) is not dict or type(state["recipe_sha256"]) is not str
                or state["recipe_sha256"] != recipe.sha256):
            raise ValueError("retention recipe identity mismatch")
        try:
            matches = _sha256(state["recipe"]) == recipe.sha256
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("invalid serialized retention recipe") from error
        if not matches:
            raise ValueError("retention recipe content differs from the active recipe")
        completed = _nonnegative_int("completed_updates", state["completed_updates"])
        if recipe.exhaustion == "stop" and completed > len(data.updates):
            raise ValueError("finite retention cursor consumes beyond its curriculum")
        cursor = state["cursor"]
        if type(cursor) is not dict or set(cursor) != _CURSOR_KEYS:
            raise ValueError("invalid retention cursor fields")
        for name, value in cursor.items():
            _nonnegative_int(f"retention cursor {name}", value)
        if cursor != stream._cursor(completed):
            raise ValueError("retention cursor disagrees with completed_updates and curriculum length")
        stream._completed_updates = completed
        return stream

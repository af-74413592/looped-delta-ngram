"""Deterministic logical updates from already-tokenized QA and raw records.

This module selects records and preserves the existing causal-plan helpers. It
does not tokenize text, choose source framing, merge articles, or bind a native
dataset. Four QA optimizer updates (four independent owners each) precede one
single-article raw update. Ordering, cycling and raw query context are explicit
recipe fields. Source data and recipe identities must match when restoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

from .schedule import UpdatePlan, make_qa_trajectory, make_raw_trajectory, normalize_question_kind


QA_TRAJECTORIES_PER_UPDATE = 4
QA_UPDATES_PER_RAW = 4
_DATA_SCHEMA = "qwen38_tokenized_data_v1"
_RECIPE_SCHEMA = "qwen38_tokenized_stream_recipe_v1"
_STREAM_SCHEMA = "qwen38_tokenized_update_stream_v1"
_STATE_KEYS = {"schema", "dataset_sha256", "recipe", "recipe_sha256",
               "completed_updates", "qa_cursor", "raw_cursor"}
_CURSOR_KEYS = {"records_consumed", "epoch", "offset"}


def _identifier(name: str, value: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _token_ids(name: str, values) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    try:
        values = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must contain nonnegative integer token IDs") from error
    if not values or any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    return values


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _sha256(value) -> str:
    # Incremental JSON encoding avoids a second monolithic copy of a corpus.
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"), allow_nan=False)
    for chunk in encoder.iterencode(value):
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class TokenizedQA:
    id: str
    world_id: str
    source_blocks: tuple[tuple[int, ...], ...]
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    question_kind: str | None = None

    def __post_init__(self):
        _identifier("QA id", self.id)
        _identifier("world_id", self.world_id)
        try:
            blocks = tuple(_token_ids("source block", block) for block in self.source_blocks)
        except TypeError as error:
            raise ValueError("source_blocks must be a sequence of token blocks") from error
        object.__setattr__(self, "source_blocks", blocks)
        object.__setattr__(self, "prompt_ids", _token_ids("prompt_ids", self.prompt_ids))
        object.__setattr__(self, "target_ids", _token_ids("target_ids", self.target_ids))
        object.__setattr__(self, "question_kind", normalize_question_kind(self.question_kind))

    def _content(self):
        return {"id": self.id, "world_id": self.world_id, "source_blocks": self.source_blocks,
                "prompt_ids": self.prompt_ids, "target_ids": self.target_ids,
                **({"question_kind": self.question_kind} if self.question_kind is not None else {})}


@dataclass(frozen=True)
class TokenizedRaw:
    id: str
    token_ids: tuple[int, ...]

    def __post_init__(self):
        _identifier("raw id", self.id)
        object.__setattr__(self, "token_ids", _token_ids("raw token_ids", self.token_ids))
        if len(self.token_ids) <= 512:
            raise ValueError("a raw article needs a scored continuation after 512 warmup tokens")

    def _content(self):
        return {"id": self.id, "token_ids": self.token_ids}


@dataclass(frozen=True)
class FrozenTokenizedData:
    """Immutable record contents and order, identified by one cached SHA256.

    QA and raw record IDs are unique within their respective pools. World IDs
    may repeat; they never authorize shared online state. All nested token
    sequences are copied into immutable tuples by the record constructors.
    """

    qa: tuple[TokenizedQA, ...]
    raw: tuple[TokenizedRaw, ...]
    _sha256: str = field(init=False, repr=False)

    def __post_init__(self):
        try:
            qa, raw = tuple(self.qa), tuple(self.raw)
        except TypeError as error:
            raise ValueError("qa and raw must be nonempty record sequences") from error
        if (not qa or not raw or any(type(item) is not TokenizedQA for item in qa)
                or any(type(item) is not TokenizedRaw for item in raw)):
            raise ValueError("qa and raw must be nonempty sequences of their tokenized record types")
        if len({item.id for item in qa}) != len(qa) or len({item.id for item in raw}) != len(raw):
            raise ValueError("record IDs must be unique within each QA/raw pool")
        object.__setattr__(self, "qa", qa)
        object.__setattr__(self, "raw", raw)
        object.__setattr__(self, "_sha256", _sha256({"schema": _DATA_SCHEMA,
            "qa": [item._content() for item in qa], "raw": [item._content() for item in raw]}))

    @property
    def sha256(self) -> str:
        return self._sha256


@dataclass(frozen=True, kw_only=True)
class StreamRecipe:
    """Explicit choices; the four-QA/one-raw update ratio is fixed here.

    ``order`` is ``fixed`` or ``shuffle_each_epoch``. Shuffling sorts records
    by SHA256(dataset, seed, pool, epoch, input_index), then input index for a
    tie; it does not use Python/Torch global RNG or version-dependent shuffle.
    QA and raw have independent epoch clocks.

    ``exhaustion='stop'`` stops before the first prescribed update lacking its
    entire batch, without a partial QA batch or skipping ahead to another kind.
    ``exhaustion='cycle'`` wraps each pool independently, including within a QA
    update. A wrap can repeat a record, but every trajectory gets a new owner.
    """

    seed: int
    order: str
    exhaustion: str
    raw_prefix_tokens: int
    _sha256: str = field(init=False, repr=False)

    def __post_init__(self):
        _nonnegative_int("seed", self.seed)
        if type(self.order) is not str or self.order not in ("fixed", "shuffle_each_epoch"):
            raise ValueError("order must be fixed or shuffle_each_epoch")
        if type(self.exhaustion) is not str or self.exhaustion not in ("stop", "cycle"):
            raise ValueError("exhaustion must be stop or cycle")
        if type(self.raw_prefix_tokens) is not int or not 1 <= self.raw_prefix_tokens <= 128:
            raise ValueError("raw_prefix_tokens must be an integer in [1,128]")
        object.__setattr__(self, "_sha256", _sha256(self.state_dict()))

    def state_dict(self) -> dict:
        return {"schema": _RECIPE_SCHEMA, "seed": self.seed, "order": self.order,
                "exhaustion": self.exhaustion, "raw_prefix_tokens": self.raw_prefix_tokens,
                "qa_trajectories_per_update": QA_TRAJECTORIES_PER_UPDATE,
                "qa_updates_per_raw": QA_UPDATES_PER_RAW,
                "shuffle_algorithm": "sha256_sort_v1"}

    @property
    def sha256(self) -> str:
        return self._sha256


class TokenizedUpdateStream:
    """Peek one logical update, then commit only after its execution succeeds.

    Repeated peek returns the same immutable plan and never advances cursor.
    A failed execution must leave this stream uncommitted. A successful logical
    update may intentionally make no optimizer step (for example zero total
    gradient); the caller still commits that consumed update. This class does
    not inspect or invoke an optimizer.

    Checkpoints describe the committed boundary, not a partially executed
    update. An uncommitted peek is not serialized; restoring replays that same
    next plan. The caller must checkpoint the matching optimizer/model boundary.
    No source or query state is cached or shared by world identity.
    """

    def __init__(self, data: FrozenTokenizedData, recipe: StreamRecipe):
        if type(data) is not FrozenTokenizedData or type(recipe) is not StreamRecipe:
            raise TypeError("stream requires FrozenTokenizedData and StreamRecipe")
        self._data, self._recipe = data, recipe
        self._completed_updates = 0
        self._pending: UpdatePlan | None = None
        self._order_cache: dict[tuple[str, int], tuple[int, ...]] = {}

    @property
    def data(self) -> FrozenTokenizedData:
        return self._data

    @property
    def recipe(self) -> StreamRecipe:
        return self._recipe

    @property
    def completed_updates(self) -> int:
        return self._completed_updates

    def _consumed(self, completed_updates: int) -> tuple[int, int]:
        cycles, phase = divmod(completed_updates, QA_UPDATES_PER_RAW + 1)
        return ((cycles * QA_UPDATES_PER_RAW + min(phase, QA_UPDATES_PER_RAW))
                * QA_TRAJECTORIES_PER_UPDATE, cycles)

    def _order(self, kind: str, epoch: int) -> tuple[int, ...]:
        # Fixed order needs one cache entry regardless of how many epochs pass.
        key = (kind, 0 if self.recipe.order == "fixed" else epoch)
        if key not in self._order_cache:
            records = getattr(self.data, kind)
            indices = range(len(records))
            if self.recipe.order == "fixed":
                order = tuple(indices)
            else:
                order = tuple(sorted(indices, key=lambda index: (_sha256({
                    "schema": "qwen38_epoch_permutation_v1", "dataset_sha256": self.data.sha256,
                    "seed": self.recipe.seed, "pool": kind, "epoch": epoch, "input_index": index}), index)))
            self._order_cache[key] = order
            # At most two neighbouring QA epochs plus raw/current order. This
            # cache is computational only and is never checkpointed.
            if len(self._order_cache) > 4:
                self._order_cache.pop(next(iter(self._order_cache)))
        return self._order_cache[key]

    def _records(self, kind: str, consumed: int, count: int):
        records = getattr(self.data, kind)
        if self.recipe.exhaustion == "stop" and consumed + count > len(records):
            raise StopIteration(f"{kind} pool cannot provide the next complete logical update")
        result = []
        for position in range(consumed, consumed + count):
            epoch, offset = divmod(position, len(records))
            result.append(records[self._order(kind, epoch)[offset]])
        return tuple(result)

    def peek(self) -> UpdatePlan:
        if self._pending is not None:
            return self._pending
        index = self._completed_updates
        qa_consumed, raw_consumed = self._consumed(index)
        if index % (QA_UPDATES_PER_RAW + 1) < QA_UPDATES_PER_RAW:
            records = self._records("qa", qa_consumed, QA_TRAJECTORIES_PER_UPDATE)
            trajectories = tuple(make_qa_trajectory(
                f"qa:{index}:{lane}:{record.id}", record.source_blocks,
                record.prompt_ids, record.target_ids, world_id=record.world_id,
                question_kind=record.question_kind)
                for lane, record in enumerate(records))
            plan = UpdatePlan("qa", trajectories)
        else:
            record, = self._records("raw", raw_consumed, 1)
            plan = UpdatePlan("raw", (make_raw_trajectory(f"raw:{index}:{record.id}", record.token_ids,
                prefix_tokens=self.recipe.raw_prefix_tokens, world_id=record.id),))
        self._pending = plan
        return plan

    def commit(self) -> int:
        if self._pending is None:
            raise RuntimeError("commit requires a successful pending peek; it cannot advance twice")
        self._completed_updates += 1
        self._pending = None
        return self._completed_updates

    def _cursor(self, kind: str, consumed: int) -> dict[str, int]:
        epoch, offset = divmod(consumed, len(getattr(self.data, kind)))
        return {"records_consumed": consumed, "epoch": epoch, "offset": offset}

    def state_dict(self) -> dict:
        qa_consumed, raw_consumed = self._consumed(self._completed_updates)
        return {"schema": _STREAM_SCHEMA, "dataset_sha256": self.data.sha256,
                "recipe": self.recipe.state_dict(), "recipe_sha256": self.recipe.sha256,
                "completed_updates": self._completed_updates,
                "qa_cursor": self._cursor("qa", qa_consumed),
                "raw_cursor": self._cursor("raw", raw_consumed)}

    @classmethod
    def from_state_dict(cls, data: FrozenTokenizedData, recipe: StreamRecipe,
                        state: dict) -> TokenizedUpdateStream:
        """Restore a committed boundary only against explicit expected inputs."""
        stream = cls(data, recipe)
        if type(state) is not dict or set(state) != _STATE_KEYS:
            raise ValueError("stream state must contain exactly the expected fields")
        if type(state["schema"]) is not str or state["schema"] != _STREAM_SCHEMA:
            raise ValueError("unsupported stream schema")
        if type(state["dataset_sha256"]) is not str or state["dataset_sha256"] != data.sha256:
            raise ValueError("stream dataset identity mismatch")
        if (type(state["recipe"]) is not dict or type(state["recipe_sha256"]) is not str
                or state["recipe_sha256"] != recipe.sha256):
            raise ValueError("stream recipe identity mismatch")
        try:
            same_recipe = _sha256(state["recipe"]) == recipe.sha256
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("invalid serialized stream recipe") from error
        if not same_recipe:
            raise ValueError("stream recipe content differs from the active recipe")
        index = _nonnegative_int("completed_updates", state["completed_updates"])
        qa_consumed, raw_consumed = stream._consumed(index)
        if recipe.exhaustion == "stop" and (qa_consumed > len(data.qa) or raw_consumed > len(data.raw)):
            raise ValueError("finite stream cursor consumes beyond its data pools")
        for kind, consumed in (("qa", qa_consumed), ("raw", raw_consumed)):
            cursor = state[f"{kind}_cursor"]
            if type(cursor) is not dict or set(cursor) != _CURSOR_KEYS:
                raise ValueError(f"invalid {kind} cursor fields")
            for name, value in cursor.items():
                _nonnegative_int(f"{kind} {name}", value)
            if cursor != stream._cursor(kind, consumed):
                raise ValueError(f"{kind} cursor disagrees with completed_updates and pool length")
        stream._completed_updates = index
        return stream

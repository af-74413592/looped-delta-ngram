"""Source-block provenance of each live exact-key row's current write lifetime.

This is evaluation metadata, not memory state. It records only strings, integers
and tuples, never tensors or references to the state supplied to observe().
Indices name original source blocks (zero-based); ordinals name committed
write chunks touching this row in its current key lifetime (one-based).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class _RowTrace:
    key: tuple[str, ...]
    sources: tuple[int | None, ...]


class SourceWriteTrace:
    def __init__(self):
        self.rows: dict[tuple[int, int], _RowTrace] = {}

    @staticmethod
    def _row_metadata(row_id, row):
        if (not isinstance(row_id, tuple) or len(row_id) != 2
                or any(type(index) is not int or index < 0 for index in row_id)):
            raise ValueError("trace row IDs must be pairs of nonnegative integers")
        key = tuple(row.key)
        if not key or any(not isinstance(piece, str) for piece in key):
            raise ValueError("trace exact keys must contain strings")
        if type(row.blocks) is not int or row.blocks < 1:
            raise ValueError("trace rows require a positive write-block count")
        return key, row.blocks

    def reset(self, initial_state=None):
        """Begin a source sequence; pre-existing writes have unknown origins."""
        self.rows = {}
        if initial_state is not None:
            for row_id, row in initial_state.rows.items():
                key, count = self._row_metadata(row_id, row)
                self.rows[row_id] = _RowTrace(key, (None,) * count)

    def observe(self, state, original_source_block_index: int):
        """Observe immediately after each chunk commit, including empty tables.

        Unchanged counts are untouched rows. New keys and count resets start a
        fresh lifetime; physically evicted rows disappear from the trace too.
        Missing historical observations are represented as unknown, not guessed.
        """
        if type(original_source_block_index) is not int or original_source_block_index < 0:
            raise ValueError("original source-block index must be a zero-based integer")
        current = {}
        for row_id, row in state.rows.items():
            key, count = self._row_metadata(row_id, row)
            previous = self.rows.get(row_id)
            same_lifetime = previous is not None and previous.key == key and count >= len(previous.sources)
            if same_lifetime and count == len(previous.sources):
                current[row_id] = previous
            elif same_lifetime:
                # More than one increment means callers omitted a commit.
                # Only the final observed commit has a known source index.
                current[row_id] = _RowTrace(key, previous.sources +
                    (None,) * (count - len(previous.sources) - 1) + (original_source_block_index,))
            else:
                current[row_id] = _RowTrace(key, (None,) * (count - 1) + (original_source_block_index,))
        self.rows = current

    def resolve(self, row_id, support_block_indices=None):
        """Resolve a unique support chunk ordinal, refusing ambiguous origins.

        A support block split into multiple chunks may touch the same row more
        than once. Such cases remain ambiguous even if there is just one source
        support block. An old support evicted with another key cannot be reused.
        """
        if support_block_indices is not None and (
                not isinstance(support_block_indices, (list, tuple))
                or any(type(index) is not int or index < 0 for index in support_block_indices)):
            raise ValueError("support block indices must be zero-based nonnegative integers")
        support = list(dict.fromkeys(support_block_indices or ()))
        row = self.rows.get(row_id) if row_id is not None else None
        sources = () if row is None else row.sources
        candidates = [index + 1 for index, source in enumerate(sources) if source in support]
        if row_id is None:
            status = "no_hit"
        elif row is None:
            status = "lost"
        elif not support:
            status = "missing_support"
        elif len(candidates) > 1:
            status = "ambiguous"
        elif None in sources:
            status = "unknown_history"
        elif not candidates:
            status = "lost"
        else:
            status = "verified"
        return {"status": status, "support_write_index": candidates[0] if status == "verified" else None,
                "row_id": None if row_id is None else list(row_id),
                "row_key": None if row is None else list(row.key), "write_count": len(sources),
                "support_block_indices": support, "candidate_write_indices": candidates,
                "source_block_indices": list(sources)}

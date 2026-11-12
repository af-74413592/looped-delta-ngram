"""Persistent CPU sorted-run index for nonnegative int64 exposure addresses.

Every observed block contributes a unique-address delta run. Binary carries
merge equal-level runs; unaffected runs are shared by immutable snapshots.
An input record participates in at most logarithmically many merges. A run
is never copied merely because another block arrived. Repeated keys can have
one record in each live level; queries sum their counts by batched binary
search. Restored boundary counts are one immutable base run, plus new levels.

The index stores NumPy int64 arrays backed by immutable bytes, not Python
objects per address. Runs stay on CPU. Callers transfer current query IDs and
their result counts when their scoring device is CUDA; they never transfer
all historical runs on each query. This is not a GPU throughput benchmark.
The Mapping interface explicitly materializes/iterates at inspection and
checkpoint boundaries; training calls lookup/observe instead.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch


INT64_MAX = np.iinfo(np.int64).max
_EMPTY = np.frombuffer(b"", dtype=np.int64)


def batch_arrays(banks, rows):
    """Validate one bank-code/row vector; copy only query IDs from a device."""
    if isinstance(banks, torch.Tensor) and isinstance(rows, torch.Tensor):
        if (banks.layout != torch.strided or rows.layout != torch.strided
                or banks.dtype != torch.int8 or rows.dtype != torch.int64
                or banks.device != rows.device or banks.device.type == "meta"):
            raise ValueError("address batches require int8 banks and int64 rows on one materialized device")
        banks = banks.detach().cpu().contiguous().numpy()
        rows = rows.detach().cpu().contiguous().numpy()
    elif (not isinstance(banks, np.ndarray) or not isinstance(rows, np.ndarray)
          or banks.dtype != np.int8 or rows.dtype != np.int64):
        raise ValueError("address batches require matching Tensor or NumPy int8/int64 vectors")
    if banks.ndim != 1 or rows.shape != banks.shape or np.any((banks < 0) | (banks > 1)) or np.any(rows < 0):
        raise ValueError("address batches require aligned vectors, banks 0/1, and nonnegative rows")
    return banks, rows


def _immutable(array):
    # writeable=False on an owning ndarray can be reversed. Bytes backing
    # prevents a caller from re-enabling writes through the public array view.
    return np.frombuffer(np.asarray(array, dtype=np.int64).tobytes(), dtype=np.int64)


@dataclass(frozen=True, eq=False)
class _Run:
    native_rows: np.ndarray = field(default_factory=lambda: _EMPTY)
    native_counts: np.ndarray = field(default_factory=lambda: _EMPTY)
    unigram_rows: np.ndarray = field(default_factory=lambda: _EMPTY)
    unigram_counts: np.ndarray = field(default_factory=lambda: _EMPTY)

    def arrays(self, bank):
        return ((self.native_rows, self.native_counts) if bank == 0
                else (self.unigram_rows, self.unigram_counts))

    @property
    def size(self):
        return len(self.native_rows) + len(self.unigram_rows)

    def lookup_into(self, banks, rows, result):
        for bank in (0, 1):
            keys, counts = self.arrays(bank)
            selected = np.flatnonzero(banks == bank)
            if not len(keys) or not len(selected):
                continue
            positions = np.searchsorted(keys, rows[selected])
            bounded = positions < len(keys)
            selected, positions = selected[bounded], positions[bounded]
            matches = keys[positions] == rows[selected]
            result[selected[matches]] += counts[positions[matches]]


_EMPTY_RUN = _Run()


def _merge_bank(left_rows, left_counts, right_rows, right_counts):
    if not len(left_rows):
        return right_rows, right_counts
    if not len(right_rows):
        return left_rows, left_counts
    # Binary search a sorted run, then scatter both disjoint key sets once.
    # This avoids Python per-key merging and a concatenate/full re-sort.
    indices = np.searchsorted(left_rows, right_rows)
    found = indices < len(left_rows)
    found[found] = left_rows[indices[found]] == right_rows[found]
    new_rows = right_rows[~found]
    left_positions = np.arange(len(left_rows)) + np.searchsorted(new_rows, left_rows)
    new_positions = np.arange(len(new_rows)) + np.searchsorted(left_rows, new_rows)
    rows = np.empty(len(left_rows) + len(new_rows), dtype=np.int64)
    counts = np.empty_like(rows)
    rows[left_positions], counts[left_positions] = left_rows, left_counts
    rows[new_positions], counts[new_positions] = new_rows, right_counts[~found]
    counts[left_positions[indices[found]]] += right_counts[found]
    return _immutable(rows), _immutable(counts)


def _merge(left, right):
    if not left.size:
        return right, 0, 0
    if not right.size:
        return left, 0, 0
    arrays = []
    written = 0
    for bank in (0, 1):
        a, ac = left.arrays(bank)
        b, bc = right.arrays(bank)
        keys, counts = _merge_bank(a, ac, b, bc)
        arrays.extend((keys, counts))
        if len(a) and len(b):
            written += len(keys)
    return _Run(*arrays), left.size + right.size, written


@dataclass(frozen=True, eq=False)
class ExposureIndex(Mapping):
    """Internal validated int64 storage; external mappings enter via from_items."""
    base: _Run = _EMPTY_RUN
    levels: tuple[_Run | None, ...] = ()
    size: int = 0
    bank_mask: int = 0
    max_count: int = 0
    blocks: int = 0
    ingested_records: int = 0
    merge_input_records: int = 0
    materialized_records: int = 0

    @classmethod
    def from_items(cls, items):
        # Only a boundary constructor. The ledger has checked integer ranges,
        # uniqueness and count <= its block clock before reaching this method.
        ordered = sorted(items)
        arrays, mask, maximum = [], 0, 0
        for code, bank in enumerate(("native", "unigram")):
            selected = [(row, count) for ((name, row), count) in ordered if name == bank]
            rows = _immutable([row for row, _ in selected])
            counts = _immutable([count for _, count in selected])
            arrays.extend((rows, counts))
            if len(rows):
                mask |= 1 << code
                maximum = max(maximum, int(counts.max()))
        size = len(ordered)
        return cls(_Run(*arrays), size=size, bank_mask=mask, max_count=maximum,
                   materialized_records=size)

    def lookup(self, banks, rows):
        result = np.zeros(len(rows), dtype=np.int64)
        runs = (self.base, *(run for run in self.levels if run is not None))
        for bank in (0, 1):
            selected = np.flatnonzero(banks == bank)
            if not len(selected):
                continue
            queries = rows[selected]
            ordered = bool(np.all(queries[1:] > queries[:-1]))
            values = np.zeros(len(queries), dtype=np.int64)
            for run in runs:
                keys, counts = run.arrays(bank)
                if not len(keys):
                    continue
                if ordered and len(keys) <= len(queries):
                    # Online candidate rows are already sorted/unique. Search
                    # the smaller run in them, rather than rescanning the full
                    # active population separately for every tiny level.
                    positions = np.searchsorted(queries, keys)
                    bounded = positions < len(queries)
                    positions, requested = positions[bounded], keys[bounded]
                    matches = queries[positions] == requested
                    values[positions[matches]] += counts[bounded][matches]
                else:
                    # Small active populations, and external duplicate/unsorted
                    # queries, search each run while preserving query order.
                    positions = np.searchsorted(keys, queries)
                    bounded = positions < len(keys)
                    indices, positions = np.flatnonzero(bounded), positions[bounded]
                    matches = keys[positions] == queries[indices]
                    values[indices[matches]] += counts[positions[matches]]
            result[selected] = values
        return result

    def observe(self, banks, rows):
        arrays, codes, unique_rows, mask = [], [], [], self.bank_mask
        for bank in (0, 1):
            unique = np.unique(rows[banks == bank])
            arrays.extend((_immutable(unique), _immutable(np.ones(len(unique), dtype=np.int64))))
            codes.append(np.full(len(unique), bank, dtype=np.int8))
            unique_rows.append(unique)
            if len(unique):
                mask |= 1 << bank
        prior_counts = self.lookup(np.concatenate(codes), np.concatenate(unique_rows))
        touched = len(prior_counts)
        carry, level = _Run(*arrays), 0
        levels = list(self.levels)
        read, written = self.merge_input_records, self.materialized_records + touched
        while level < len(levels) and levels[level] is not None:
            carry, consumed, produced = _merge(levels[level], carry)
            read, written = read + consumed, written + produced
            levels[level] = None
            level += 1
        if level == len(levels):
            levels.append(carry)
        else:
            levels[level] = carry
        maximum = max(self.max_count, int(prior_counts.max()) + 1) if touched else self.max_count
        return ExposureIndex(self.base, tuple(levels), self.size + int(np.count_nonzero(prior_counts == 0)),
            mask, maximum, self.blocks + 1, self.ingested_records + touched, read, written)

    def compact(self):
        """Materialize counts only for explicit snapshots/legacy inspection."""
        result = _EMPTY_RUN
        # This sorts at most log2(blocks)+1 run descriptors, never address rows.
        # A large restored base is merged last instead of copied at every level.
        runs = sorted((run for run in (self.base, *self.levels) if run is not None), key=lambda run: run.size)
        for run in runs:
            result, _, _ = _merge(result, run)
        return result

    def __len__(self):
        return self.size

    def __iter__(self):
        return (key for key, _ in self.items())

    def items(self):
        run = self.compact()
        for code, bank in enumerate(("native", "unigram")):
            rows, counts = run.arrays(code)
            yield from (((bank, int(row)), int(count)) for row, count in zip(rows, counts))

    def values(self):
        return (count for _, count in self.items())

    def __getitem__(self, key):
        if (type(key) is not tuple or len(key) != 2 or key[0] not in ("native", "unigram")
                or type(key[1]) is not int or not 0 <= key[1] <= INT64_MAX):
            raise KeyError(key)
        count = int(self.lookup(np.array([key[0] == "unigram"], dtype=np.int8),
                                np.array([key[1]], dtype=np.int64))[0])
        if count == 0:
            raise KeyError(key)
        return count

    def storage_statistics(self):
        runs = [self.base] + [run for run in self.levels if run is not None]
        stored = sum(run.size for run in runs)
        return {"representation": "immutable_cpu_int64_binary_sorted_runs", "distinct_addresses": self.size,
                "stored_records": stored, "array_bytes": 16 * stored,
                "level_count": len(self.levels), "nonempty_runs": sum(run.size > 0 for run in runs),
                "blocks_since_boundary_load": self.blocks, "ingested_records": self.ingested_records,
                "merge_input_records": self.merge_input_records, "materialized_records": self.materialized_records,
                "query_transfer": "current bank/row vectors to CPU; result counts to scoring device; runs stay on CPU"}

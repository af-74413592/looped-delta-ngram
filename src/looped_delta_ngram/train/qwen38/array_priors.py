"""Corpus-scale physical-address DF: bounded external merge and mmap lookup.

Each observed lane contributes one hit per unique native physical bucket and
one hit per unique unigram token. Native heads already occupy disjoint global
regions. Source masks and explicit tail/empty/dummy policies are authoritative.

The builder buffers at most ``chunk_events`` uint64 keys. Sorted disk runs are
compacted pairwise in bounded NumPy chunks; only logarithmically many run
descriptors are retained. Compaction rewrites sorted runs and is O(N) in their
size, not constant-time array insertion. The final artifact contains four raw
sorted/count arrays and a small content-addressed manifest, never a corpus
Python dictionary or a JSON record for each address.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import MappingProxyType

import numpy as np
import torch
from torch import Tensor

from .frequency import Address
from .native_capture import NativeBaseObservation
from .priors import (PriorContract, _STAT_KEYS, _canonical, _digest, _integer,
                     _sha, _validated_included_lanes)


_SCHEMA = "qwen38_block_frequency_sorted_arrays_v1"
_BANKS = ("native", "unigram")
_BANK_BIT = np.uint64(1 << 63)
_ROW_MASK = np.uint64((1 << 63) - 1)
_I64 = np.dtype("<i8")
_U64 = np.dtype("<u8")
_MAX_COUNT = (1 << 63) - 1
_MANIFEST_LIMIT = 256 * 1024
_VALIDATE_CHUNK = 65_536


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key in array-prior manifest")
        result[key] = value
    return result


def _statistics(contract: PriorContract, block_count: int, values: Mapping) -> dict:
    _integer(block_count, "block_count")
    if block_count > _MAX_COUNT:
        raise ValueError("array prior block_count exceeds int64 count support")
    if not isinstance(values, Mapping) or set(values) != _STAT_KEYS:
        raise ValueError("artifact statistics have an invalid schema")
    result = {name: _integer(value, name) for name, value in values.items()}
    full, tail, empty = (result[f"included_{kind}_blocks"] for kind in ("full", "tail", "empty"))
    if full + tail + empty != block_count:
        raise ValueError("block denominator differs from included block counts")
    for kind in ("tail", "empty"):
        policy = getattr(contract, f"{kind}_policy")
        if ((policy != "include" and result[f"included_{kind}_blocks"])
                or (policy != "drop" and result[f"skipped_{kind}_blocks"])):
            raise ValueError("artifact statistics violate the declared tail/empty policy")
    if not (full * contract.block_size + tail <= result["written_tokens"]
            <= full * contract.block_size + tail * (contract.block_size - 1)):
        raise ValueError("written token count differs from full/tail block lengths")
    return result


def _smoothing(contract: PriorContract, block_count: int) -> tuple[float, float]:
    alpha, alpha_scale = contract.alpha.as_integer_ratio()
    beta, beta_scale = contract.beta.as_integer_ratio()
    scale = max(alpha_scale, beta_scale)
    alpha *= scale // alpha_scale
    beta *= scale // beta_scale
    denominator = block_count * scale + alpha + beta
    if denominator == 0:
        raise ValueError("empty unsmoothed corpus has a zero prior denominator")
    # Python integer division is overflow-safe even for finite alpha=beta=1e308.
    return alpha / denominator, scale / denominator


def _exact_sum(values: np.ndarray) -> int:
    """Exact bounded-chunk uint64 sum without per-address Python integers."""
    low = (values & np.uint64(0xFFFFFFFF)).sum(dtype=np.uint64)
    high = (values >> np.uint64(32)).sum(dtype=np.uint64)
    return int(low) + (int(high) << 32)


def _readonly_array(path: Path, dtype: np.dtype, length: int) -> np.ndarray:
    if length:
        return np.memmap(path, dtype=dtype, mode="r", shape=(length,))
    result = np.empty(0, dtype=dtype)
    result.flags.writeable = False
    return result


def _close_tables(tables):
    for pair in tables.values():
        for array in pair:
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                mapping.close()


def _validate_table_contents(contract, statistics, files):
    nonempty = statistics["included_full_blocks"] + statistics["included_tail_blocks"]
    head_totals, unigram_total = [0] * 16, 0
    head_ends = np.asarray(contract.head_offsets, dtype=np.int64) + np.asarray(contract.head_vocab_sizes, dtype=np.int64)
    for bank, (rows_path, counts_path, length) in files.items():
        previous = None
        # Validate via bounded reads before mapping. Walking a full mmap here
        # would unnecessarily fault the complete corpus table into process RSS.
        with rows_path.open("rb") as row_file, counts_path.open("rb") as count_file:
            for start in range(0, length, _VALIDATE_CHUNK):
                take = min(_VALIDATE_CHUNK, length - start)
                r = np.fromfile(row_file, dtype=_I64, count=take)
                c = np.fromfile(count_file, dtype=_U64, count=take)
                if len(r) != take or len(c) != take:
                    raise ValueError("array-prior files changed during content validation")
                if (np.any(r[1:] <= r[:-1]) or (previous is not None and int(r[0]) <= previous)):
                    raise ValueError("array-prior rows must be strictly sorted and unique")
                previous = int(r[-1])
                if bank == "native":
                    if int(r[0]) < 1 or int(r[-1]) > contract.native_capacity:
                        raise ValueError("native physical rows are outside their declared namespace")
                elif (int(r[0]) < 0 or int(r[-1]) >= contract.vocab_size
                      or (contract.padding_token_id is not None and np.any(r == contract.padding_token_id))):
                    raise ValueError("unigram rows are outside their declared namespace or contain padding")
                if np.any(c == 0) or np.any(c > np.uint64(nonempty)):
                    raise ValueError("document frequency exceeds the nonempty block denominator")
                if bank == "native":
                    heads = np.searchsorted(head_ends, r, side="left")
                    for head in range(16):
                        head_totals[head] += _exact_sum(c[heads == head])
                else:
                    unigram_total += _exact_sum(c)
    if any(not nonempty <= total <= statistics["written_tokens"] for total in [*head_totals, unigram_total]):
        raise ValueError("frequency counts do not cover each included block/head")


def _batch_arrays(banks, rows, contract):
    tensor_input = isinstance(rows, Tensor)
    device = rows.device if tensor_input else None
    if tensor_input:
        if rows.layout != torch.strided or rows.dtype != torch.int64 or rows.device.type == "meta":
            raise ValueError("row queries must be materialized dense int64 tensors")
        values = rows.detach().cpu().contiguous().numpy()
    else:
        values = np.asarray(rows)
        if values.dtype.kind != "i" or values.dtype.itemsize != 8:
            raise ValueError("row queries must be int64 NumPy arrays or tensors")
        values = np.ascontiguousarray(values, dtype=np.int64).reshape(values.shape)
    shape = values.shape
    if isinstance(banks, str):
        if banks not in _BANKS:
            raise ValueError("bank must be native/0 or unigram/1")
        codes = np.full(shape, _BANKS.index(banks), dtype=np.int8)
    elif type(banks) is int:
        if banks not in (0, 1):
            raise ValueError("bank codes must be 0=native or 1=unigram")
        codes = np.full(shape, banks, dtype=np.int8)
    else:
        if isinstance(banks, Tensor):
            if (banks.layout != torch.strided or banks.device.type == "meta"
                    or banks.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                    or (tensor_input and banks.device != device)):
                raise ValueError("bank codes must be dense integer tensors on the query device")
            codes = banks.detach().cpu().contiguous().numpy()
        else:
            codes = np.asarray(banks)
        if codes.shape != shape or codes.dtype.kind not in ("i", "u") or np.any((codes != 0) & (codes != 1)):
            raise ValueError("bank codes must have the row-query shape and values 0 or 1")
        codes = codes.astype(np.int8, copy=False)
    native, unigram = codes == 0, codes == 1
    if np.any(native & ((values < 1) | (values > contract.native_capacity))):
        raise ValueError("native physical rows must lie in [1,native_capacity]")
    if np.any(unigram & ((values < 0) | (values >= contract.vocab_size))):
        raise ValueError("unigram rows lie outside the tokenizer vocabulary")
    if contract.padding_token_id is not None and np.any(unigram & (values == contract.padding_token_id)):
        raise ValueError("padding cannot be queried as a unigram prior")
    return codes.reshape(-1), values.reshape(-1), shape, device


@dataclass(frozen=True, init=False)
class ArrayPriorArtifact:
    """Verified immutable metadata and read-only memory-mapped observed arrays.

    Load requires an external contract and full artifact identity. Arrays are
    validated/hash-checked in bounded chunks. The backing files must remain
    immutable for this object's lifetime; mmap mode='r' forbids writes through
    this object. Enumeration of the full legal prior namespace is disabled.
    """

    path: Path
    contract: PriorContract
    block_count: int
    statistics: Mapping[str, int]
    _tables: Mapping
    _manifest: bytes
    _sha256: str
    _weights: tuple[float, float]
    _closed: bool

    def __init__(self, *args, **kwargs):
        raise TypeError("use ArrayPriorArtifact.load with external contract and content identity")

    @classmethod
    def load(cls, path: str | Path, *, expected_contract: PriorContract,
             expected_artifact_sha256: str) -> ArrayPriorArtifact:
        root = Path(path)
        if not isinstance(expected_contract, PriorContract):
            raise ValueError("expected_contract must be an external PriorContract")
        expected_artifact_sha256 = _sha(expected_artifact_sha256, "expected_artifact_sha256")
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or manifest_path.stat().st_size > _MANIFEST_LIMIT:
            raise ValueError("array-prior manifest must be a small regular metadata file")
        state = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_json_no_duplicates)
        expected = {"schema", "contract", "contract_sha256", "block_count", "statistics", "arrays", "payload_sha256"}
        if type(state) is not dict or set(state) != expected or state["schema"] != _SCHEMA:
            raise ValueError("invalid array-prior manifest schema")
        contract = PriorContract.from_state_dict(state["contract"])
        if state["contract_sha256"] != contract.sha256 or contract.sha256 != expected_contract.sha256:
            raise ValueError("array-prior contract identity mismatch")
        payload = {key: value for key, value in state.items() if key != "payload_sha256"}
        digest = _digest(payload)
        if state["payload_sha256"] != digest or digest != expected_artifact_sha256:
            raise ValueError("array-prior checksum or content identity mismatch")
        statistics = _statistics(contract, state["block_count"], state["statistics"])
        weights = _smoothing(contract, state["block_count"])
        if type(state["arrays"]) is not dict or set(state["arrays"]) != set(_BANKS):
            raise ValueError("array-prior requires native and unigram array tables")
        tables, files = {}, {}
        try:
            for bank in _BANKS:
                table = state["arrays"][bank]
                if type(table) is not dict or set(table) != {"rows", "df"}:
                    raise ValueError("invalid array-prior table schema")
                paths, lengths = [], []
                for name, dtype, suffix in (("rows", _I64, "i64"), ("df", _U64, "u64")):
                    item = table[name]
                    if type(item) is not dict or set(item) != {"file", "dtype", "length", "bytes", "sha256"}:
                        raise ValueError("invalid array-prior file metadata")
                    filename = f"{bank}.{name}.{suffix}"
                    length = _integer(item["length"], "array length")
                    if (item["file"] != filename or item["dtype"] != dtype.str
                            or type(item["bytes"]) is not int or item["bytes"] != length * dtype.itemsize):
                        raise ValueError("array-prior filename, dtype or byte length differs")
                    _sha(item["sha256"], "array file checksum")
                    source = root / filename
                    if source.is_symlink() or source.stat().st_size != item["bytes"] or _file_sha(source) != item["sha256"]:
                        raise ValueError("array-prior file length or checksum differs")
                    paths.append(source)
                    lengths.append(length)
                if lengths[0] != lengths[1]:
                    raise ValueError("array-prior row/count lengths differ")
                files[bank] = (*paths, lengths[0])
            _validate_table_contents(contract, statistics, files)
            for bank, (rows_path, counts_path, length) in files.items():
                pair = []
                tables[bank] = pair
                pair.append(_readonly_array(rows_path, _I64, length))
                pair.append(_readonly_array(counts_path, _U64, length))
            result = object.__new__(cls)
            for name, value in dict(path=root.resolve(), contract=contract, block_count=state["block_count"],
                    statistics=MappingProxyType(statistics), _tables=MappingProxyType({k: tuple(v) for k, v in tables.items()}),
                    _manifest=_canonical(state), _sha256=digest, _weights=weights, _closed=False).items():
                object.__setattr__(result, name, value)
            return result
        except Exception:
            _close_tables(tables)
            raise

    @property
    def sha256(self):
        return self._sha256

    @property
    def frequency_identity_sha256(self):
        return self.sha256

    @property
    def manifest_sha256(self):
        return self.contract.sha256

    @property
    def priors(self):
        return ArrayPriorMapping(self)

    @property
    def observed_addresses(self):
        return sum(len(pair[0]) for pair in self._tables.values())

    def state_dict(self):
        """Small manifest only; counts are never expanded into Python records."""
        return json.loads(self._manifest)

    def _counts_numpy(self, banks, rows):
        if self._closed:
            raise RuntimeError("array-prior artifact is closed")
        codes, queries, shape, device = _batch_arrays(banks, rows, self.contract)
        result = np.zeros(queries.shape, dtype=np.uint64)
        for code, bank in enumerate(_BANKS):
            selected = codes == code
            keys, counts = self._tables[bank]
            if len(keys) and np.any(selected):
                q = queries[selected]
                positions = np.searchsorted(keys, q)
                safe = np.minimum(positions, len(keys) - 1)
                matched = (positions < len(keys)) & (keys[safe] == q)
                result[selected] = np.where(matched, counts[safe], np.uint64(0))
        return result.reshape(shape), device

    def lookup_counts_batch(self, banks, rows):
        values, device = self._counts_numpy(banks, rows)
        if device is not None:
            # Corpus block counts are explicitly bounded at int64 for Torch.
            return torch.from_numpy(values.astype(np.int64)).to(device=device)
        return values

    def lookup_batch(self, banks, rows):
        """Vectorized binary search; Tensor queries return detached FP64 on device.

        Banks are int8 codes 0=native/1=unigram with the same shape as int64
        rows, or one constant bank name/code. NumPy inputs return NumPy arrays.
        Costs are O(Q log A) lookup and O(Q) query scratch, not O(A) materialization.
        """
        values, device = self._counts_numpy(banks, rows)
        alpha_weight, count_weight = self._weights
        result = np.asarray(np.minimum(1.0, values.astype(np.float64) * count_weight + alpha_weight),
                            dtype=np.float64).reshape(values.shape)
        if device is not None:
            return torch.from_numpy(result).to(device=device)
        return result

    def iter_count_chunks(self, bank: str, *, chunk_rows: int = _VALIDATE_CHUNK):
        """Explicit bounded observed-count inspection, never a full-table dict."""
        if bank not in _BANKS:
            raise ValueError("unknown prior bank")
        _integer(chunk_rows, "chunk_rows", 1)
        if self._closed:
            raise RuntimeError("array-prior artifact is closed")
        rows, counts = self._tables[bank]
        for start in range(0, len(rows), chunk_rows):
            if self._closed:
                raise RuntimeError("array-prior artifact is closed")
            yield rows[start:start + chunk_rows].copy(), counts[start:start + chunk_rows].copy()

    def close(self):
        if not self._closed:
            _close_tables(self._tables)
            object.__setattr__(self, "_closed", True)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("array-prior artifact is closed")
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class ArrayPriorMapping(Mapping[Address, float]):
    """Lookup-only full-namespace compatibility; use lookup_batch in hot paths."""

    artifact: ArrayPriorArtifact

    def __post_init__(self):
        if not isinstance(self.artifact, ArrayPriorArtifact):
            raise ValueError("artifact must be a verified ArrayPriorArtifact")

    @property
    def artifact_sha256(self):
        return self.artifact.sha256

    @property
    def contract_sha256(self):
        return self.artifact.contract.sha256

    def lookup_batch(self, banks, rows):
        return self.artifact.lookup_batch(banks, rows)

    def __getitem__(self, address):
        try:
            bank, row = self.artifact.contract.validate_address(address)
        except ValueError as error:
            raise KeyError(address) from error
        return float(self.lookup_batch(bank, np.asarray(row, dtype=np.int64)))

    def __iter__(self) -> Iterator[Address]:
        raise TypeError("prior namespace enumeration is disabled; use lookup_batch or iter_count_chunks")

    def __len__(self):
        contract = self.artifact.contract
        return contract.native_capacity + contract.vocab_size - (contract.padding_token_id is not None)


@dataclass(frozen=True)
class _Run:
    keys: Path
    counts: Path
    length: int


class _RunReader:
    """Sequential bounded disk windows; never mmap a complete build run."""

    def __init__(self, run, chunk_rows):
        self.run, self.chunk_rows, self.remaining = run, chunk_rows, run.length

    def __enter__(self):
        self._stack = ExitStack()
        try:
            self._keys = self._stack.enter_context(self.run.keys.open("rb"))
            self._counts = self._stack.enter_context(self.run.counts.open("rb"))
            self._read()
            return self
        except Exception:
            self._stack.close()
            raise

    def _read(self):
        take = min(self.chunk_rows, self.remaining)
        self.keys = np.fromfile(self._keys, dtype=_U64, count=take)
        self.counts = np.fromfile(self._counts, dtype=_U64, count=take)
        if len(self.keys) != take or len(self.counts) != take:
            raise ValueError("external prior run is truncated")
        self.remaining -= take

    def consume(self, count):
        self.keys, self.counts = self.keys[count:], self.counts[count:]
        if not len(self.keys) and self.remaining:
            self._read()

    def __exit__(self, *_):
        self._stack.close()


def _flush_file(handle):
    handle.flush()
    os.fsync(handle.fileno())


class ExternalBlockFrequencyBuilder:
    """Bounded external physical-address DF accumulator and final publisher.

    An observation is validated completely before any counters/runs change.
    An I/O failure poisons this builder; an incomplete corpus cannot be finished.
    ``finish`` is single-use and publishes immutable artifacts by atomically
    linking the manifest last into an exclusively reserved destination directory.
    Readers reject directories without this committed manifest.
    """

    def __init__(self, contract: PriorContract, workspace: str | Path, *,
                 chunk_events: int = 262_144, merge_chunk_rows: int = 65_536):
        if not isinstance(contract, PriorContract):
            raise ValueError("contract must be a PriorContract")
        _integer(chunk_events, "chunk_events", 1)
        _integer(merge_chunk_rows, "merge_chunk_rows", 1)
        self.contract = contract
        self.chunk_events, self.merge_chunk_rows = chunk_events, merge_chunk_rows
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._root = Path(tempfile.mkdtemp(prefix=".qwen38-prior-build-", dir=self._workspace))
        self._buffer = np.empty(chunk_events, dtype=np.uint64)
        self._used, self._serial, self._block_count, self._count_ceiling = 0, 0, 0, 0
        self._statistics = dict.fromkeys(_STAT_KEYS, 0)
        self._levels: list[_Run | None] = []
        self._closed, self._failed, self._finished = False, False, False
        self._diagnostics = {"chunk_events": chunk_events, "merge_chunk_rows": merge_chunk_rows,
            "buffer_capacity_bytes": self._buffer.nbytes, "max_buffered_events": 0,
            "max_merge_input_records": 0, "spill_runs": 0, "merge_operations": 0,
            "max_live_run_descriptors": 0, "exposure_events": 0}

    @property
    def diagnostics(self):
        return {**self._diagnostics, "block_count": self._block_count,
                "buffered_events": self._used, "statistics": dict(self._statistics),
                "failed": self._failed, "finished": self._finished}

    def _active(self):
        if self._closed or self._failed or self._finished:
            raise RuntimeError("external prior builder is closed, failed or already finished")

    def _new_paths(self):
        self._serial += 1
        return self._root / f"run-{self._serial:08d}.keys.u64", self._root / f"run-{self._serial:08d}.df.u64"

    @staticmethod
    def _remove_run(run):
        run.keys.unlink()
        run.counts.unlink()

    def _merge(self, left: _Run, right: _Run) -> _Run:
        """Bounded sorted-window merge; no Python loop over individual keys."""
        key_path, count_path = self._new_paths()
        length = 0
        with _RunReader(left, self.merge_chunk_rows) as a, _RunReader(right, self.merge_chunk_rows) as b, \
                key_path.open("xb") as keys_out, count_path.open("xb") as counts_out:
            while len(a.keys) or len(b.keys):
                if not len(a.keys):
                    stop_a, stop_b = 0, len(b.keys)
                elif not len(b.keys):
                    stop_a, stop_b = len(a.keys), 0
                else:
                    pivot = min(a.keys[-1], b.keys[-1])
                    stop_a = int(np.searchsorted(a.keys, pivot, side="right"))
                    stop_b = int(np.searchsorted(b.keys, pivot, side="right"))
                keys = np.concatenate((a.keys[:stop_a], b.keys[:stop_b]))
                counts = np.concatenate((a.counts[:stop_a], b.counts[:stop_b]))
                self._diagnostics["max_merge_input_records"] = max(self._diagnostics["max_merge_input_records"], len(keys))
                order = np.argsort(keys, kind="stable")
                keys, counts = keys[order], counts[order]
                starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
                unique, totals = keys[starts], np.add.reduceat(counts, starts)
                # Each input run is unique: at most two counts add at a key.
                # Each is <= int64 max, so this uint64 sum cannot wrap.
                if np.any(totals > np.uint64(self._count_ceiling)):
                    raise ValueError("merged DF exceeds the observed block denominator")
                unique.astype(_U64, copy=False).tofile(keys_out)
                totals.astype(_U64, copy=False).tofile(counts_out)
                length += len(unique)
                a.consume(stop_a)
                b.consume(stop_b)
            _flush_file(keys_out)
            _flush_file(counts_out)
        self._diagnostics["merge_operations"] += 1
        return _Run(key_path, count_path, length)

    def _spill(self):
        if not self._used:
            return
        keys, counts = np.unique(self._buffer[:self._used], return_counts=True)
        key_path, count_path = self._new_paths()
        with key_path.open("xb") as k, count_path.open("xb") as c:
            keys.astype(_U64, copy=False).tofile(k)
            counts.astype(_U64, copy=False).tofile(c)
            _flush_file(k)
            _flush_file(c)
        current = _Run(key_path, count_path, len(keys))
        self._used = 0
        self._diagnostics["spill_runs"] += 1
        level = 0
        while level < len(self._levels) and self._levels[level] is not None:
            previous = self._levels[level]
            merged = self._merge(previous, current)
            self._remove_run(previous)
            self._remove_run(current)
            self._levels[level] = None
            current, level = merged, level + 1
        if level == len(self._levels):
            self._levels.append(current)
        else:
            self._levels[level] = current
        live = sum(run is not None for run in self._levels)
        self._diagnostics["max_live_run_descriptors"] = max(self._diagnostics["max_live_run_descriptors"], live)

    def _append(self, keys):
        self._diagnostics["exposure_events"] += len(keys)
        offset = 0
        while offset < len(keys):
            take = min(len(keys) - offset, self.chunk_events - self._used)
            self._buffer[self._used:self._used + take] = keys[offset:offset + take]
            self._used += take
            offset += take
            self._diagnostics["max_buffered_events"] = max(self._diagnostics["max_buffered_events"], self._used)
            if self._used == self.chunk_events:
                self._spill()

    def observe(self, observation: NativeBaseObservation, input_ids: Tensor, *,
                contract_sha256: str, real_lanes: Tensor) -> int:
        self._active()
        included, statistics = _validated_included_lanes(self.contract, observation, input_ids,
            contract_sha256=contract_sha256, real_lanes=real_lanes)
        added = int(included.sum())
        if self._block_count + added > _MAX_COUNT:
            raise ValueError("array prior block_count exceeds int64 count support")
        self._count_ceiling = self._block_count + added
        try:
            # Only one source lane's already-observed IDs is transferred/sorted
            # at a time. The caller owns/bounds its incoming native observation.
            for lane in range(input_ids.shape[0]):
                if not bool(included[lane]):
                    continue
                mask = observation.write_mask[lane]
                native = observation.physical_rows[lane][mask].detach().cpu().numpy().reshape(-1)
                unigram = input_ids[lane][mask].detach().cpu().numpy()
                self._append(np.unique(native).astype(np.uint64))
                self._append(np.unique(unigram).astype(np.uint64) | _BANK_BIT)
            self._block_count += added
            for name, value in statistics.items():
                self._statistics[name] += value
        except Exception:
            self._failed = True
            raise
        return added

    def _final_run(self):
        self._spill()
        result = None
        for index, run in enumerate(self._levels):
            if run is None:
                continue
            self._levels[index] = None
            if result is None:
                result = run
            else:
                merged = self._merge(result, run)
                self._remove_run(result)
                self._remove_run(run)
                result = merged
        if result is None:
            k, c = self._new_paths()
            k.touch(exist_ok=False)
            c.touch(exist_ok=False)
            result = _Run(k, c, 0)
        return result

    def _write_arrays(self, run, staging):
        metadata, lengths, paths = {}, dict.fromkeys(_BANKS, 0), {}
        with ExitStack() as stack:
            outputs = {}
            for bank in _BANKS:
                paths[bank] = (staging / f"{bank}.rows.i64", staging / f"{bank}.df.u64")
                outputs[bank] = tuple(stack.enter_context(path.open("xb")) for path in paths[bank])
            reader = stack.enter_context(_RunReader(run, self.merge_chunk_rows))
            while len(reader.keys):
                keys, counts = reader.keys, reader.counts
                split = keys < _BANK_BIT
                for bank, selected in (("native", split), ("unigram", ~split)):
                    rows_out, df_out = outputs[bank]
                    (keys[selected] & _ROW_MASK).astype(_I64).tofile(rows_out)
                    counts[selected].astype(_U64, copy=False).tofile(df_out)
                    lengths[bank] += int(np.count_nonzero(selected))
                reader.consume(len(keys))
            for pair in outputs.values():
                for handle in pair:
                    _flush_file(handle)
        for bank, (rows_path, df_path) in paths.items():
            metadata[bank] = {name: {"file": path.name, "dtype": dtype.str,
                "length": lengths[bank], "bytes": lengths[bank] * 8, "sha256": _file_sha(path)}
                for name, path, dtype in (("rows", rows_path, _I64), ("df", df_path, _U64))}
        return metadata

    @staticmethod
    def _publish(staging: Path, destination: Path, arrays):
        # Exclusive reservation and hard links never overwrite a race winner.
        # Manifest is the sole commit point; missing manifest means unpublished.
        destination.mkdir(exist_ok=False)
        installed = []
        try:
            for table in arrays.values():
                for item in table.values():
                    path = destination / item["file"]
                    os.link(staging / item["file"], path)
                    installed.append(path)
            os.link(staging / "manifest.json", destination / "manifest.json")
        except Exception:
            for path in installed:
                path.unlink(missing_ok=True)
            try:
                destination.rmdir()
            except OSError:
                pass  # Never remove an unrelated file introduced by another writer.
            raise

    def finish(self, destination: str | Path) -> ArrayPriorArtifact:
        self._active()
        destination = Path(destination)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"array-prior artifact already exists: {destination}")
        destination = destination.absolute()
        statistics = _statistics(self.contract, self._block_count, self._statistics)
        _smoothing(self.contract, self._block_count)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".qwen38-prior-publish-", dir=destination.parent))
        try:
            run = self._final_run()
            arrays = self._write_arrays(run, staging)
            payload = {"schema": _SCHEMA, "contract": self.contract.state_dict(),
                "contract_sha256": self.contract.sha256, "block_count": self._block_count,
                "statistics": statistics, "arrays": arrays}
            digest = _digest(payload)
            with (staging / "manifest.json").open("xb") as handle:
                handle.write(_canonical({**payload, "payload_sha256": digest}))
                _flush_file(handle)
            # Validate the staged content before its manifest becomes visible.
            staged = ArrayPriorArtifact.load(staging, expected_contract=self.contract,
                                             expected_artifact_sha256=digest)
            staged.close()
            self._publish(staging, destination, arrays)
            artifact = ArrayPriorArtifact.load(destination, expected_contract=self.contract,
                                               expected_artifact_sha256=digest)
            self._finished = True
            return artifact
        except Exception:
            self._failed = True
            raise
        finally:
            # Both directories are private mkdtemp children created by this
            # builder; never recursively clean a caller-supplied artifact path.
            if staging.parent == destination.parent and staging.name.startswith(".qwen38-prior-publish-"):
                shutil.rmtree(staging)
            self.close()

    def close(self):
        if not self._closed:
            if self._root.parent == self._workspace and self._root.name.startswith(".qwen38-prior-build-"):
                shutil.rmtree(self._root)
            self._closed = True

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *_):
        self.close()

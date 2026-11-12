"""Prior contracts and small-fixture compatibility for physical-bucket DF.

The corpus-scale path is ``array_priors.ExternalBlockFrequencyBuilder`` and
``ArrayPriorArtifact``: bounded external aggregation and batched mmap lookup.
The dictionary/JSON classes here are retained only for small legacy fixtures.

No token is rehashed here. A real lane is one independent source block, even
when two lanes share an owner label. Only ``write_mask`` positions contribute;
the number of new writable source tokens defines full/tail/empty blocks. Dummy
lanes, framing/history tokens and read-only queries are not corpus exposures.

The caller binds model, tokenizer, corpus, framing, address and writer-mask
identities and must use the same source mask online. This module validates the
supplied observation but cannot attest that a caller actually ran its declared
corpus. It does not load a model or perform a corpus pass by itself.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType

import torch
from torch import Tensor

from .frequency import Address
from .native_capture import NativeBaseObservation


_CONTRACT_SCHEMA = "qwen38_block_frequency_contract_v1"
_ARTIFACT_SCHEMA = "qwen38_block_frequency_artifact_v1"
_LEGACY_MAX_ADDRESSES = 100_000
_STAT_KEYS = {"included_full_blocks", "included_tail_blocks", "included_empty_blocks",
              "skipped_tail_blocks", "skipped_empty_blocks", "dummy_lanes", "written_tokens"}


def _sha(value, name: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _integer(value, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class PriorContract:
    """Explicit offline and online source/address semantics; no smoothing default.

    ``native_capacity`` excludes physical padding row zero. Sixteen contiguous
    head regions retain the native order-major layout. ``padding_token_id=None``
    identifies padding by mask only, so genuine unigram token zero remains legal.
    A distinct declared padding token is excluded from the unigram namespace.
    ``tail_policy`` and ``empty_policy`` are include/drop/reject independently.
    """

    model_sha256: str
    tokenizer_sha256: str
    corpus_sha256: str
    framing_sha256: str
    address_layout_sha256: str
    write_mask_sha256: str
    block_size: int
    tail_policy: str
    empty_policy: str
    native_capacity: int
    head_offsets: tuple[int, ...]
    head_vocab_sizes: tuple[int, ...]
    vocab_size: int
    padding_token_id: int | None
    alpha: float
    beta: float

    def __post_init__(self):
        for name in ("model_sha256", "tokenizer_sha256", "corpus_sha256", "framing_sha256",
                     "address_layout_sha256", "write_mask_sha256"):
            _sha(getattr(self, name), name)
        _integer(self.block_size, "block_size", 1)
        _integer(self.native_capacity, "native_capacity", 1)
        _integer(self.vocab_size, "vocab_size", 1)
        if max(self.native_capacity, self.vocab_size - 1) > torch.iinfo(torch.int64).max:
            raise ValueError("address namespace exceeds int64")
        if self.tail_policy not in ("include", "drop", "reject") or self.empty_policy not in ("include", "drop", "reject"):
            raise ValueError("tail_policy and empty_policy must be include, drop or reject")
        if type(self.head_offsets) not in (tuple, list) or type(self.head_vocab_sizes) not in (tuple, list):
            raise ValueError("head layout must contain explicit offsets and sizes")
        object.__setattr__(self, "head_offsets", tuple(self.head_offsets))
        object.__setattr__(self, "head_vocab_sizes", tuple(self.head_vocab_sizes))
        if len(self.head_offsets) != 16 or len(self.head_vocab_sizes) != 16:
            raise ValueError("native layout requires sixteen head regions")
        end = 0
        for offset, size in zip(self.head_offsets, self.head_vocab_sizes):
            _integer(offset, "head offset")
            _integer(size, "head size", 1)
            if offset != end:
                raise ValueError("native head regions must be contiguous and order-major")
            end += size
        if end != self.native_capacity:
            raise ValueError("head layout does not cover native_capacity")
        if self.padding_token_id is not None:
            _integer(self.padding_token_id, "padding_token_id")
            if self.padding_token_id >= self.vocab_size:
                raise ValueError("padding_token_id lies outside the vocabulary")
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise ValueError(f"{name} must be explicitly finite and nonnegative")
            try:
                value = float(value)
            except OverflowError as error:
                raise ValueError(f"{name} must be finite") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be explicitly finite and nonnegative")
            object.__setattr__(self, name, value)

    def state_dict(self) -> dict:
        result = {item.name: getattr(self, item.name) for item in fields(self)}
        result["head_offsets"] = list(self.head_offsets)
        result["head_vocab_sizes"] = list(self.head_vocab_sizes)
        return {"schema": _CONTRACT_SCHEMA, **result}

    @property
    def sha256(self) -> str:
        return _digest(self.state_dict())

    @classmethod
    def from_state_dict(cls, value: dict) -> PriorContract:
        expected = {item.name for item in fields(cls)} | {"schema"}
        if type(value) is not dict or set(value) != expected or value["schema"] != _CONTRACT_SCHEMA:
            raise ValueError("invalid prior contract schema")
        return cls(**{name: value[name] for name in expected - {"schema"}})

    def validate_address(self, address: Address) -> Address:
        if type(address) is not tuple or len(address) != 2:
            raise ValueError("address must be a (bank, row) tuple")
        bank, row = address
        _integer(row, "address row")
        if bank == "native" and type(bank) is str:
            if not 1 <= row <= self.native_capacity:
                raise ValueError("native physical rows must lie in [1,native_capacity]; zero is padding")
        elif bank == "unigram" and type(bank) is str:
            if row >= self.vocab_size or row == self.padding_token_id:
                raise ValueError("unigram row is outside the vocabulary or is reserved padding")
        else:
            raise ValueError("address bank must be native or unigram")
        return bank, row


def _validate_statistics(contract: PriorContract, block_count: int, statistics: Mapping,
                         counts: Mapping[Address, int]) -> dict:
    if not isinstance(statistics, Mapping) or set(statistics) != _STAT_KEYS:
        raise ValueError("artifact statistics have an invalid schema")
    stats = {name: _integer(value, name) for name, value in statistics.items()}
    full, tail, empty = (stats[f"included_{kind}_blocks"] for kind in ("full", "tail", "empty"))
    if full + tail + empty != block_count:
        raise ValueError("block denominator differs from included block counts")
    for kind in ("tail", "empty"):
        policy = getattr(contract, f"{kind}_policy")
        if ((policy != "include" and stats[f"included_{kind}_blocks"])
                or (policy != "drop" and stats[f"skipped_{kind}_blocks"])):
            raise ValueError("artifact statistics violate the declared tail/empty policy")
    tokens = stats["written_tokens"]
    if not (full * contract.block_size + tail <= tokens
            <= full * contract.block_size + tail * (contract.block_size - 1)):
        raise ValueError("written token count differs from full/tail block lengths")
    nonempty = full + tail
    head_totals, unigram_total = [0] * 16, 0
    for (bank, row), count in counts.items():
        if not 1 <= count <= nonempty:
            raise ValueError("document frequency exceeds the nonempty block denominator")
        if bank == "native":
            head_totals[bisect_right(contract.head_offsets, row - 1) - 1] += count
        else:
            unigram_total += count
    if any(not nonempty <= total <= tokens for total in [*head_totals, unigram_total]):
        raise ValueError("frequency counts do not cover each included block/head")
    return stats


def _validated_included_lanes(contract: PriorContract, observation: NativeBaseObservation,
                              input_ids: Tensor, *, contract_sha256: str,
                              real_lanes: Tensor) -> tuple[Tensor, dict[str, int]]:
    """Validate a whole observation before a disk builder changes any state.

    Returned lane selection and constant-sized statistics retain the original
    native physical address, head-region, source-mask and tail semantics. No
    address dictionary, token rehashing or corpus-sized intermediate is used.
    """
    if contract_sha256 != contract.sha256:
        raise ValueError("observation source contract identity mismatch")
    if not isinstance(observation, NativeBaseObservation):
        raise ValueError("observation must be a NativeBaseObservation")
    if (not isinstance(input_ids, Tensor) or input_ids.layout != torch.strided
            or input_ids.dtype != torch.int64 or input_ids.ndim != 2
            or input_ids.device.type == "meta"):
        raise ValueError("input_ids must be materialized int64 [lanes,tokens]")
    batch, tokens = input_ids.shape
    device = input_ids.device
    tensor_fields = (("physical_rows", observation.physical_rows, (batch, tokens, 16), torch.int64),
                     ("native_ids", observation.native_ids, (batch, tokens, 16), torch.int64),
                     ("owner_ids", observation.owner_ids, (batch,), torch.int64),
                     ("valid_mask", observation.valid_mask, (batch, tokens), torch.bool),
                     ("write_mask", observation.write_mask, (batch, tokens), torch.bool),
                     ("real_lanes", real_lanes, (batch,), torch.bool))
    for name, value, shape, dtype in tensor_fields:
        if (not isinstance(value, Tensor) or value.layout != torch.strided
                or value.shape != shape or value.dtype != dtype or value.device != device):
            raise ValueError(f"{name} has an invalid shape, dtype, layout or device")
    valid, write, rows = observation.valid_mask, observation.write_mask, observation.physical_rows
    if bool((observation.owner_ids < 0).any()) or bool((write & ~valid).any()):
        raise ValueError("owners must be nonnegative and writes must be valid source positions")
    if bool((write & ~real_lanes[:, None]).any()):
        raise ValueError("dummy lanes cannot contain source writes")
    if bool(((input_ids[valid] < 0) | (input_ids[valid] >= contract.vocab_size)).any()):
        raise ValueError("valid input IDs lie outside the tokenizer vocabulary")
    if contract.padding_token_id is not None and bool((input_ids[write] == contract.padding_token_id).any()):
        raise ValueError("padding tokens cannot be counted as source writes")
    offsets = rows.new_tensor(contract.head_offsets)
    ends = offsets + rows.new_tensor(contract.head_vocab_sizes)
    if bool((valid[..., None] & ((rows <= offsets) | (rows > ends))).any()):
        raise ValueError("native physical row is zero/padding, out of bounds or in the wrong head")
    if bool((~valid[..., None] & (rows != 0)).any()):
        raise ValueError("invalid/padded positions must use physical row zero")
    if not torch.equal(rows[valid], observation.native_ids[valid] + 1):
        raise ValueError("physical rows disagree with the observed native global IDs")
    lengths = write.sum(dim=1)
    if bool((lengths > contract.block_size).any()):
        raise ValueError("a source lane exceeds the declared new-token block_size")
    full = real_lanes & (lengths == contract.block_size)
    tail = real_lanes & (lengths > 0) & (lengths < contract.block_size)
    empty = real_lanes & (lengths == 0)
    included = full.clone()
    statistics = dict.fromkeys(_STAT_KEYS, 0)
    statistics["dummy_lanes"] = int((~real_lanes).sum())
    statistics["included_full_blocks"] = int(full.sum())
    for kind, selected in (("tail", tail), ("empty", empty)):
        policy = getattr(contract, f"{kind}_policy")
        count = int(selected.sum())
        if policy == "reject" and count:
            raise ValueError(f"{kind} source block rejected by the explicit policy")
        if policy == "include":
            included |= selected
            statistics[f"included_{kind}_blocks"] = count
        elif policy == "drop":
            statistics[f"skipped_{kind}_blocks"] = count
    statistics["written_tokens"] = int(lengths[included].sum())
    return included, statistics


@dataclass(frozen=True)
class FrequencyPriorArtifact:
    """Frozen sparse DF counts and the full-namespace smoothed lookup.

    The final ``sha256`` binds actual counts and denominators as well as the
    offline contract. Use it as OnlinePolicy.frequency_contract_sha256 and the
    backend's prior_contract_sha256; contract.sha256 alone is insufficient.
    """

    contract: PriorContract
    block_count: int
    counts: Mapping[Address, int]
    statistics: Mapping[str, int]
    _sha256: str = field(init=False, repr=False)
    _smoothing: tuple[int, int, int] = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.contract, PriorContract):
            raise ValueError("contract must be a PriorContract")
        _integer(self.block_count, "block_count")
        if not isinstance(self.counts, Mapping):
            raise ValueError("counts must be a sparse address mapping")
        if len(self.counts) > _LEGACY_MAX_ADDRESSES:
            raise ValueError("legacy fixture prior limit exceeded; use ArrayPriorArtifact")
        counts = {self.contract.validate_address(key): _integer(value, "document frequency", 1)
                  for key, value in self.counts.items()}
        stats = _validate_statistics(self.contract, self.block_count, self.statistics, counts)
        object.__setattr__(self, "counts", MappingProxyType(dict(sorted(counts.items()))))
        object.__setattr__(self, "statistics", MappingProxyType(stats))
        # Integer ratios avoid overflow in N + alpha + beta and loss of tiny
        # positive smoothing for very large but still finite hyperparameters.
        alpha, alpha_scale = self.contract.alpha.as_integer_ratio()
        beta, beta_scale = self.contract.beta.as_integer_ratio()
        scale = max(alpha_scale, beta_scale)
        alpha *= scale // alpha_scale
        beta *= scale // beta_scale
        denominator = self.block_count * scale + alpha + beta
        if denominator == 0:
            raise ValueError("empty unsmoothed corpus has a zero prior denominator")
        object.__setattr__(self, "_smoothing", (alpha, scale, denominator))
        object.__setattr__(self, "_sha256", _digest(self._payload()))

    @property
    def sha256(self) -> str:
        return self._sha256

    @property
    def frequency_identity_sha256(self) -> str:
        return self.sha256

    @property
    def manifest_sha256(self) -> str:
        return self.contract.sha256

    @property
    def priors(self) -> SparsePriorMapping:
        return SparsePriorMapping(self)

    def _payload(self) -> dict:
        return {"schema": _ARTIFACT_SCHEMA, "contract": self.contract.state_dict(),
                "contract_sha256": self.contract.sha256, "block_count": self.block_count,
                "statistics": dict(self.statistics),
                "counts": [{"bank": bank, "row": row, "count": count}
                           for (bank, row), count in self.counts.items()]}

    def state_dict(self) -> dict:
        return {**self._payload(), "payload_sha256": self.sha256}

    def save(self, path: str | Path) -> Path:
        """Atomically publish JSON, refusing an existing file even if identical."""
        destination = Path(path)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"prior artifact already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".prior-", suffix=".tmp", dir=destination.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(_canonical(self.state_dict()))
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @classmethod
    def from_state_dict(cls, state: dict, *, expected_contract: PriorContract,
                        expected_artifact_sha256: str) -> FrequencyPriorArtifact:
        expected = {"schema", "contract", "contract_sha256", "block_count", "statistics", "counts", "payload_sha256"}
        if type(state) is not dict or set(state) != expected or state["schema"] != _ARTIFACT_SCHEMA:
            raise ValueError("invalid prior artifact schema")
        if not isinstance(expected_contract, PriorContract):
            raise ValueError("expected_contract must be an external PriorContract")
        expected_artifact_sha256 = _sha(expected_artifact_sha256, "expected_artifact_sha256")
        contract = PriorContract.from_state_dict(state["contract"])
        if state["contract_sha256"] != contract.sha256 or contract.sha256 != expected_contract.sha256:
            raise ValueError("prior contract identity mismatch")
        if type(state["counts"]) is not list:
            raise ValueError("artifact counts must be sparse records")
        if len(state["counts"]) > _LEGACY_MAX_ADDRESSES:
            raise ValueError("legacy fixture prior limit exceeded; use ArrayPriorArtifact")
        counts = {}
        for record in state["counts"]:
            if type(record) is not dict or set(record) != {"bank", "row", "count"}:
                raise ValueError("invalid frequency count record")
            address = contract.validate_address((record["bank"], record["row"]))
            if address in counts:
                raise ValueError("duplicate frequency count address")
            counts[address] = record["count"]
        artifact = cls(contract, state["block_count"], counts, state["statistics"])
        if (state["payload_sha256"] != artifact.sha256
                or artifact.sha256 != expected_artifact_sha256
                or _digest({key: value for key, value in state.items() if key != "payload_sha256"}) != artifact.sha256):
            raise ValueError("prior artifact checksum or content identity mismatch")
        return artifact

    @classmethod
    def load(cls, path: str | Path, *, expected_contract: PriorContract,
             expected_artifact_sha256: str) -> FrequencyPriorArtifact:
        def no_duplicate_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate key in prior artifact JSON")
                result[key] = value
            return result

        if Path(path).stat().st_size > 64 * 1024 * 1024:
            raise ValueError("legacy fixture JSON is too large; use ArrayPriorArtifact")
        state = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys)
        return cls.from_state_dict(state, expected_contract=expected_contract,
                                   expected_artifact_sha256=expected_artifact_sha256)


@dataclass(frozen=True)
class SparsePriorMapping(Mapping[Address, float]):
    """Immutable lookup-only Mapping over every legal native/unigram address.

    Enumeration deliberately fails instead of silently expanding billions of
    unseen rows. Use artifact.counts for sparse observed-count inspection. This
    satisfies OnlineMemory's lookup interface; backends must preserve this
    immutable object instead of calling dict(mapping).
    """

    artifact: FrequencyPriorArtifact

    def __post_init__(self):
        if not isinstance(self.artifact, FrequencyPriorArtifact):
            raise ValueError("artifact must be a verified FrequencyPriorArtifact")

    @property
    def artifact_sha256(self) -> str:
        return self.artifact.sha256

    @property
    def contract_sha256(self) -> str:
        return self.artifact.contract.sha256

    def __getitem__(self, address: Address) -> float:
        try:
            address = self.artifact.contract.validate_address(address)
        except ValueError as error:
            raise KeyError(address) from error
        alpha, scale, denominator = self.artifact._smoothing
        return (self.artifact.counts.get(address, 0) * scale + alpha) / denominator

    def __len__(self) -> int:
        contract = self.artifact.contract
        return contract.native_capacity + contract.vocab_size - (contract.padding_token_id is not None)

    def __iter__(self) -> Iterator[Address]:
        raise TypeError("prior namespace enumeration is disabled; use lookup or artifact.counts")


class BlockFrequencyBuilder:
    """Small-fixture accumulator, bounded at 100,000 distinct addresses.

    Corpus passes must use ExternalBlockFrequencyBuilder. This compatibility
    API intentionally cannot silently grow a whole-corpus Python dictionary.
    Rejected observations do not change prior counts.
    """

    def __init__(self, contract: PriorContract):
        if not isinstance(contract, PriorContract):
            raise ValueError("contract must be a PriorContract")
        self.contract = contract
        self._counts: dict[Address, int] = {}
        self._statistics = dict.fromkeys(_STAT_KEYS, 0)
        self._block_count = 0
        self._max_fixture_addresses = _LEGACY_MAX_ADDRESSES

    def observe(self, observation: NativeBaseObservation, input_ids: Tensor, *,
                contract_sha256: str, real_lanes: Tensor) -> int:
        """Observe each real lane's union once; return the included block count.

        ``real_lanes`` is required to distinguish true empty source blocks from
        distributed dummy/padding lanes. A dummy may not contain any write.
        Full blocks contain exactly contract.block_size writable positions;
        shorter blocks follow the explicit tail policy, never implicit padding.
        """
        if contract_sha256 != self.contract.sha256:
            raise ValueError("observation source contract identity mismatch")
        if not isinstance(observation, NativeBaseObservation):
            raise ValueError("observation must be a NativeBaseObservation")
        if (not isinstance(input_ids, Tensor) or input_ids.layout != torch.strided
                or input_ids.dtype != torch.int64 or input_ids.ndim != 2):
            raise ValueError("input_ids must be int64 [lanes,tokens]")
        batch, tokens = input_ids.shape
        device = input_ids.device
        tensor_fields = (("physical_rows", observation.physical_rows, (batch, tokens, 16), torch.int64),
                         ("native_ids", observation.native_ids, (batch, tokens, 16), torch.int64),
                         ("owner_ids", observation.owner_ids, (batch,), torch.int64),
                         ("valid_mask", observation.valid_mask, (batch, tokens), torch.bool),
                         ("write_mask", observation.write_mask, (batch, tokens), torch.bool),
                         ("real_lanes", real_lanes, (batch,), torch.bool))
        for name, value, shape, dtype in tensor_fields:
            if (not isinstance(value, Tensor) or value.layout != torch.strided
                    or value.shape != shape or value.dtype != dtype or value.device != device):
                raise ValueError(f"{name} has an invalid shape, dtype, layout or device")
        valid, write, rows = observation.valid_mask, observation.write_mask, observation.physical_rows
        if bool((observation.owner_ids < 0).any()) or bool((write & ~valid).any()):
            raise ValueError("owners must be nonnegative and writes must be valid source positions")
        if bool((write & ~real_lanes[:, None]).any()):
            raise ValueError("dummy lanes cannot contain source writes")
        if bool(((input_ids[valid] < 0) | (input_ids[valid] >= self.contract.vocab_size)).any()):
            raise ValueError("valid input IDs lie outside the tokenizer vocabulary")
        if self.contract.padding_token_id is not None and bool((input_ids[write] == self.contract.padding_token_id).any()):
            raise ValueError("padding tokens cannot be counted as source writes")
        offsets = rows.new_tensor(self.contract.head_offsets)
        ends = offsets + rows.new_tensor(self.contract.head_vocab_sizes)
        if bool((valid[..., None] & ((rows <= offsets) | (rows > ends))).any()):
            raise ValueError("native physical row is zero/padding, out of bounds or in the wrong head")
        if bool((~valid[..., None] & (rows != 0)).any()):
            raise ValueError("invalid/padded positions must use physical row zero")
        if not torch.equal(rows[valid], observation.native_ids[valid] + 1):
            raise ValueError("physical rows disagree with the observed native global IDs")
        updates: dict[Address, int] = {}
        statistics = dict.fromkeys(_STAT_KEYS, 0)
        included = 0
        for lane in range(batch):
            if not bool(real_lanes[lane]):
                statistics["dummy_lanes"] += 1
                continue
            length = int(write[lane].sum())
            if length > self.contract.block_size:
                raise ValueError("a source lane exceeds the declared new-token block_size")
            kind = "empty" if length == 0 else "tail" if length < self.contract.block_size else "full"
            policy = "include" if kind == "full" else getattr(self.contract, f"{kind}_policy")
            if policy == "reject":
                raise ValueError(f"{kind} source block rejected by the explicit policy")
            if policy == "drop":
                statistics[f"skipped_{kind}_blocks"] += 1
                continue
            included += 1
            statistics[f"included_{kind}_blocks"] += 1
            statistics["written_tokens"] += length
            exposed = {("native", row) for row in rows[lane][write[lane]].flatten().tolist()}
            exposed.update(("unigram", token) for token in input_ids[lane][write[lane]].tolist())
            for address in exposed:
                updates[address] = updates.get(address, 0) + 1
                if len(updates) > self._max_fixture_addresses:
                    raise ValueError("legacy fixture prior limit exceeded; use ExternalBlockFrequencyBuilder")
        if len(self._counts.keys() | updates.keys()) > self._max_fixture_addresses:
            raise ValueError("legacy fixture prior limit exceeded; use ExternalBlockFrequencyBuilder")
        # Commit only after all lanes and address metadata have passed validation.
        for address, count in updates.items():
            self._counts[address] = self._counts.get(address, 0) + count
        for name, value in statistics.items():
            self._statistics[name] += value
        self._block_count += included
        return included

    def finish(self) -> FrequencyPriorArtifact:
        """Freeze an independent snapshot; no assertion of corpus completeness."""
        return FrequencyPriorArtifact(self.contract, self._block_count, self._counts, self._statistics)

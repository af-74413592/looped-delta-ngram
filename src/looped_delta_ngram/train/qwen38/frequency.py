"""Independent block-exposure frequencies for one Qwen3.8 stream.

The native adapter must supply every exposed address, including masked and
soon-to-be-pruned hits, before any retention decision. Native row IDs must
already include the head in the adapter's declared address space. This ledger
does not inspect active memory, write counts, masks, tokens, or prune events.
Each independent stream owns its own ledger.

The caller binds ``contract_sha256`` to its immutable frequency/address
contract and obtains priors from the corresponding frozen artifact. Accepting
a hash and prior tensor here does not verify an actual model or artifact.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType

import numpy as np
import torch
from torch import Tensor

from .exposure_index import ExposureIndex, INT64_MAX, batch_arrays, _Run, _immutable


Address = tuple[str, int]
_SCHEMA = "qwen38_exposure_ledger_v1"
_STATE_KEYS = {"schema", "contract_sha256", "kappa", "block_count", "counts"}
_COUNT_KEYS = {"bank", "row", "count"}
_TENSOR_SCHEMA = "qwen38_exposure_ledger_int64_v2"
_ARRAY_KEYS = {"native_rows", "native_counts", "unigram_rows", "unigram_counts"}
_VALIDATION_CHUNK = 1 << 18


def _contract_sha256(value: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("contract_sha256 must be a lowercase SHA-256 hex digest")
    return value


def _kappa(value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError("kappa must be finite and positive")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("kappa must be finite and positive") from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError("kappa must be finite and positive")
    return result


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _address(value: Address) -> Address:
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("address must be a (bank, row) tuple")
    bank, row = value
    if type(bank) is not str or bank not in ("native", "unigram"):
        raise ValueError("address bank must be native or unigram")
    _nonnegative_int("address row", row)
    return bank, row


def _addresses(values: Iterable[Address]) -> tuple[Address, ...]:
    try:
        return tuple(_address(value) for value in values)
    except TypeError as error:
        raise ValueError("addresses must be an iterable of (bank, row) tuples") from error


@dataclass(frozen=True)
class FrequencyEstimate:
    """Query-order detached frequencies, in the prior tensor's dtype/device."""

    posterior: Tensor
    effective: Tensor


@dataclass(frozen=True)
class BatchAddresses:
    """Typed query-order metadata; iteration explicitly uses the legacy API.

    Arrays are read-only by API. Online budget execution only needs len;
    converting these to Python address tuples is an inspection operation.
    """
    banks: np.ndarray
    rows: np.ndarray

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return (("native" if bank == 0 else "unigram", int(row))
                for bank, row in zip(self.banks, self.rows))

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(BatchAddresses(self.banks[index], self.rows[index]))
        return ("native" if self.banks[index] == 0 else "unigram", int(self.rows[index]))


@dataclass(frozen=True)
class ExposureLedger:
    """Immutable exposure metadata independent of all active-memory state.

    ``counts[address]`` counts arrived blocks exposing that address, at most
    once per block. ``block_count`` includes empty blocks. Unseen addresses
    implicitly have count zero. Native int64 addresses/counts use shared
    immutable sorted runs. ``counts`` remains a legacy Mapping view, but no
    online update iterates/copies the complete history. Arbitrary Python
    integer addresses remain supported through an explicit slow legacy path.
    """

    contract_sha256: str
    kappa: float
    block_count: int
    counts: Mapping[Address, int]
    _bank_mask: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _contract_sha256(self.contract_sha256)
        object.__setattr__(self, "kappa", _kappa(self.kappa))
        _nonnegative_int("block_count", self.block_count)
        if type(self.counts) is ExposureIndex:
            if self.counts.max_count > self.block_count:
                raise ValueError("counts must be positive integers no greater than block_count")
            object.__setattr__(self, "_bank_mask", self.counts.bank_mask)
            return
        if not isinstance(self.counts, Mapping):
            raise ValueError("counts must be an address-to-count mapping")
        copied = {}
        for key, count in self.counts.items():
            address = _address(key)
            if type(count) is not int or not 1 <= count <= self.block_count:
                raise ValueError("counts must be positive integers no greater than block_count")
            if address in copied:
                raise ValueError("counts must not contain duplicate addresses")
            copied[address] = count
        mask = sum(1 << code for code, bank in enumerate(("native", "unigram"))
                   if any(name == bank for name, _ in copied))
        object.__setattr__(self, "_bank_mask", mask)
        if self.block_count <= INT64_MAX and all(row <= INT64_MAX for _, row in copied):
            object.__setattr__(self, "counts", ExposureIndex.from_items(copied.items()))
        else:
            object.__setattr__(self, "counts", MappingProxyType(dict(sorted(copied.items()))))

    @classmethod
    def empty(cls, contract_sha256: str, kappa: float = 1024.0) -> ExposureLedger:
        return cls(contract_sha256, kappa, 0, ExposureIndex())

    @property
    def bank_mask(self):
        """Cached namespace bits: native=1, unigram=2; no historical scan."""
        return self._bank_mask

    def observe_block(self, addresses: Iterable[Address], *, block_index: int) -> ExposureLedger:
        """Return the next ledger after one complete, sequential exposure block.

        The zero-based ``block_index`` must equal the current ``block_count``;
        duplicate or out-of-order observations are rejected, including empty
        ones. A block's repeated row hits contribute one exposure, regardless
        of token multiplicity or whether the online row survives masking.
        """
        _nonnegative_int("block_index", block_index)
        if block_index != self.block_count:
            raise ValueError("block_index must equal block_count; blocks must arrive exactly once in order")
        touched = _addresses(addresses)
        if (type(self.counts) is ExposureIndex and self.block_count < INT64_MAX
                and all(row <= INT64_MAX for _, row in touched)):
            banks = np.fromiter((bank == "unigram" for bank, _ in touched), dtype=np.int8)
            rows = np.fromiter((row for _, row in touched), dtype=np.int64)
            return self.observe_batch(banks, rows, block_index=block_index)
        counts = dict(self.counts)
        for address in set(touched):
            counts[address] = counts.get(address, 0) + 1
        return ExposureLedger(self.contract_sha256, self.kappa, self.block_count + 1, counts)

    def observe_batch(self, banks, rows, *, block_index: int) -> ExposureLedger:
        """Scalable int64 path; exposures stay typed and old runs are shared."""
        _nonnegative_int("block_index", block_index)
        if block_index != self.block_count:
            raise ValueError("block_index must equal block_count; blocks must arrive exactly once in order")
        banks, rows = batch_arrays(banks, rows)
        if type(self.counts) is not ExposureIndex or self.block_count >= INT64_MAX:
            raise ValueError("batched exposures require the native int64 ledger; use the legacy integer API")
        return ExposureLedger(self.contract_sha256, self.kappa, self.block_count + 1,
                              self.counts.observe(banks, rows))

    def lookup_counts_batch(self, banks, rows, *, device="cpu") -> Tensor:
        """Counts for current query IDs; historical runs never move to device."""
        banks, rows = batch_arrays(banks, rows)
        if type(self.counts) is not ExposureIndex:
            raise ValueError("batched counts require the native int64 ledger")
        return torch.from_numpy(self.counts.lookup(banks, rows)).to(device=device)

    @staticmethod
    def _priors(priors, length):
        if (not isinstance(priors, Tensor) or priors.layout != torch.strided
                or priors.dtype not in (torch.float32, torch.float64)
                or priors.shape != (length,) or priors.device.type == "meta"):
            raise ValueError("priors must be a dense FP32 or FP64 tensor of shape [addresses]")
        p0 = priors.detach()
        if not bool((torch.isfinite(p0) & (p0 >= 0) & (p0 <= 1)).all()):
            raise ValueError("priors must be finite block probabilities in [0, 1]")
        return p0

    @torch.no_grad()
    def estimate_batch(self, banks, rows, priors: Tensor) -> FrequencyEstimate:
        """Vectorized (kappa*p0+c)/(kappa+N); only query IDs/results transfer.

        Count ratios use FP64 before conversion to the requested prior dtype.
        Integer-ratio scaling avoids overflow for extreme finite kappa values.
        No Python callback or dictionary access is performed per active row.
        """
        banks, rows = batch_arrays(banks, rows)
        p0 = self._priors(priors, len(rows))
        if type(self.counts) is not ExposureIndex:
            raise ValueError("batched estimates require the native int64 ledger")
        if self.block_count == 0:
            return FrequencyEstimate(p0.clone(), p0.clone())
        counts = self.counts.lookup(banks, rows)
        numerator, scale = self.kappa.as_integer_ratio()
        denominator = numerator + self.block_count * scale
        weights = torch.from_numpy(counts).to(device=p0.device, dtype=torch.float64)
        weights = (weights * (scale / denominator)).to(p0.dtype)
        posterior = (numerator / denominator) * p0 + weights
        return FrequencyEstimate(posterior, torch.maximum(p0, posterior))

    @torch.no_grad()
    def estimate(self, addresses: Iterable[Address], priors: Tensor) -> FrequencyEstimate:
        """Compute (kappa*p0+c)/(kappa+N), floored by p0 for effective cost.

        ``priors`` must be verified by the caller's frozen-artifact adapter.
        Frequencies have no gradient even if the supplied prior tensor does.
        N is the actual number of observed blocks; it is never inferred from
        a token count or a nominal block size.
        """
        queries = _addresses(addresses)
        p0 = self._priors(priors, len(queries))

        # Integer ratios keep positive finite kappas and Python block counts
        # valid without overflowing kappa + N or narrowing counts to int64.
        numerator, scale = self.kappa.as_integer_ratio()
        denominator = numerator + self.block_count * scale
        prior_weight = numerator / denominator
        count_weight = p0.new_tensor([
            (self.counts.get(address, 0) * scale) / denominator for address in queries
        ])
        posterior = prior_weight * p0 + count_weight
        return FrequencyEstimate(posterior, torch.maximum(p0, posterior))

    def state_dict(self) -> dict:
        """Explicit legacy JSON export; materializes Python records, not for large runs.

        Production continuation checkpoints use tensor_state_dict instead.
        """
        return {
            "schema": _SCHEMA,
            "contract_sha256": self.contract_sha256,
            "kappa": self.kappa,
            "block_count": self.block_count,
            "counts": [
                {"bank": bank, "row": row, "count": count}
                for (bank, row), count in self.counts.items()
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict, *, expected_contract_sha256: str,
                        expected_kappa: float = 1024.0) -> ExposureLedger:
        """Restore metadata only after strict schema, identity and count checks.

        The expected contract and kappa come from the caller's active run,
        never from this checkpoint. No input containers are changed or kept.
        """
        expected_contract_sha256 = _contract_sha256(expected_contract_sha256)
        expected_kappa = _kappa(expected_kappa)
        if type(state) is not dict or set(state) != _STATE_KEYS:
            raise ValueError("exposure ledger state must contain exactly the expected fields")
        if type(state["schema"]) is not str or state["schema"] != _SCHEMA:
            raise ValueError("unsupported exposure ledger schema")
        contract = _contract_sha256(state["contract_sha256"])
        if contract != expected_contract_sha256:
            raise ValueError("exposure ledger contract_sha256 identity mismatch")
        kappa = _kappa(state["kappa"])
        if kappa != expected_kappa:
            raise ValueError("exposure ledger kappa identity mismatch")
        block_count = _nonnegative_int("block_count", state["block_count"])
        if type(state["counts"]) is not list:
            raise ValueError("checkpoint counts must be a list of address-count records")
        counts = {}
        for record in state["counts"]:
            if type(record) is not dict or set(record) != _COUNT_KEYS:
                raise ValueError("count record must contain exactly bank, row, and count")
            address = _address((record["bank"], record["row"]))
            if address in counts:
                raise ValueError("checkpoint counts must not contain duplicate addresses")
            counts[address] = record["count"]
        return cls(contract, kappa, block_count, counts)

    def tensor_state_dict(self) -> dict:
        """Compact once at a boundary into typed arrays; no per-address objects."""
        if type(self.counts) is not ExposureIndex or self.block_count > INT64_MAX:
            raise ValueError("typed checkpoint requires native int64 counts; legacy integers need JSON export")
        run = self.counts.compact()
        arrays = {name: torch.from_numpy(getattr(run, name).copy()) for name in sorted(_ARRAY_KEYS)}
        return {"schema": _TENSOR_SCHEMA, "contract_sha256": self.contract_sha256,
                "kappa": self.kappa, "block_count": self.block_count, "counts": arrays}

    @classmethod
    def from_tensor_state_dict(cls, state, *, expected_contract_sha256: str,
                               expected_kappa: float = 1024.0) -> ExposureLedger:
        """Restore a compact typed checkpoint with bounded vectorized validation."""
        expected_contract_sha256 = _contract_sha256(expected_contract_sha256)
        expected_kappa = _kappa(expected_kappa)
        if type(state) is not dict or set(state) != _STATE_KEYS or state["schema"] != _TENSOR_SCHEMA:
            raise ValueError("invalid typed exposure ledger schema")
        contract, kappa = _contract_sha256(state["contract_sha256"]), _kappa(state["kappa"])
        if contract != expected_contract_sha256 or kappa != expected_kappa:
            raise ValueError("typed exposure ledger identity mismatch")
        count = _nonnegative_int("block_count", state["block_count"])
        if count > INT64_MAX or type(state["counts"]) is not dict or set(state["counts"]) != _ARRAY_KEYS:
            raise ValueError("invalid typed exposure counts")
        arrays, size, mask, maximum = [], 0, 0, 0
        for code, bank in enumerate(("native", "unigram")):
            rows, values = (state["counts"][bank + suffix] for suffix in ("_rows", "_counts"))
            if (not isinstance(rows, Tensor) or not isinstance(values, Tensor)
                    or rows.layout != torch.strided or values.layout != torch.strided
                    or rows.dtype != torch.int64 or values.dtype != torch.int64
                    or rows.ndim != 1 or values.shape != rows.shape
                    or rows.device.type != "cpu" or values.device.type != "cpu"):
                raise ValueError("typed counts need aligned CPU int64 row/count vectors")
            row_array, count_array = rows.detach().numpy(), values.detach().numpy()
            for start in range(0, len(rows), _VALIDATION_CHUNK):
                end = min(len(rows), start + _VALIDATION_CHUNK)
                current_rows, current_counts = row_array[start:end], count_array[start:end]
                if (np.any(current_rows < 0) or np.any(current_counts <= 0) or np.any(current_counts > count)
                        or np.any(row_array[max(0, start - 1):end - 1] >= row_array[max(1, start):end])):
                    raise ValueError("typed counts must be sorted unique addresses and positive counts within block clock")
                maximum = max(maximum, int(current_counts.max()))
            arrays.extend((_immutable(row_array), _immutable(count_array)))
            size += len(rows)
            if len(rows):
                mask |= 1 << code
        index = ExposureIndex(_Run(*arrays), size=size, bank_mask=mask, max_count=maximum,
                              materialized_records=size)
        return cls(contract, kappa, count, index)

    def storage_statistics(self):
        if type(self.counts) is ExposureIndex:
            return self.counts.storage_statistics()
        return {"representation": "legacy_arbitrary_python_integer_mapping", "distinct_addresses": len(self.counts)}

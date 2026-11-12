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
from dataclasses import dataclass
import math
import re
from types import MappingProxyType

import torch
from torch import Tensor


Address = tuple[str, int]
_SCHEMA = "qwen38_exposure_ledger_v1"
_STATE_KEYS = {"schema", "contract_sha256", "kappa", "block_count", "counts"}
_COUNT_KEYS = {"bank", "row", "count"}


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
class ExposureLedger:
    """Immutable exposure metadata independent of all active-memory state.

    ``counts[address]`` counts arrived blocks exposing that address, at most
    once per block. ``block_count`` includes empty blocks. Unseen addresses
    implicitly have count zero. Counts are copied into a read-only mapping;
    old ledgers and caller dictionaries remain unchanged after every update.
    """

    contract_sha256: str
    kappa: float
    block_count: int
    counts: Mapping[Address, int]

    def __post_init__(self) -> None:
        _contract_sha256(self.contract_sha256)
        object.__setattr__(self, "kappa", _kappa(self.kappa))
        _nonnegative_int("block_count", self.block_count)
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
        object.__setattr__(self, "counts", MappingProxyType(dict(sorted(copied.items()))))

    @classmethod
    def empty(cls, contract_sha256: str, kappa: float = 1024.0) -> ExposureLedger:
        return cls(contract_sha256, kappa, 0, {})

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
        touched = set(_addresses(addresses))
        counts = dict(self.counts)
        for address in touched:
            counts[address] = counts.get(address, 0) + 1
        return ExposureLedger(self.contract_sha256, self.kappa, self.block_count + 1, counts)

    @torch.no_grad()
    def estimate(self, addresses: Iterable[Address], priors: Tensor) -> FrequencyEstimate:
        """Compute (kappa*p0+c)/(kappa+N), floored by p0 for effective cost.

        ``priors`` must be verified by the caller's frozen-artifact adapter.
        Frequencies have no gradient even if the supplied prior tensor does.
        N is the actual number of observed blocks; it is never inferred from
        a token count or a nominal block size.
        """
        queries = _addresses(addresses)
        if (not isinstance(priors, Tensor) or priors.layout != torch.strided
                or priors.dtype not in (torch.float32, torch.float64)
                or priors.shape != (len(queries),) or priors.device.type == "meta"):
            raise ValueError("priors must be a dense FP32 or FP64 tensor of shape [addresses]")
        p0 = priors.detach()
        if not bool((torch.isfinite(p0) & (p0 >= 0) & (p0 <= 1)).all()):
            raise ValueError("priors must be finite block probabilities in [0, 1]")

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
        """Return independent, deterministic, JSON-compatible metadata."""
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

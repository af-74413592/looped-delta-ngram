"""The same per-block exposure -> frequency -> q -> m path for train/infer.

One controller belongs to one independent stream and one declared budget
population. Callers supply the complete post-write candidate population, not
just touched rows. They bind address, block and prior-artifact semantics in the
contract hash, and choose the budget explicitly. This component does not choose
a shared-versus-per-bank budget or implement a native model adapter.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from .budget import WriteBudgetResult, solve_budget
from .frequency import Address, BatchAddresses, ExposureLedger, FrequencyEstimate, _addresses
from .exposure_index import batch_arrays


_SCHEMA = "qwen38_block_budget_controller_v1"
_STATE_KEYS = {"schema", "ledger", "budget", "last_q"}
_TENSOR_SCHEMA = "qwen38_block_budget_controller_int64_v2"


def _number(name: str, value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite and nonnegative") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


@dataclass(frozen=True)
class BudgetApplication:
    controller: BudgetController
    addresses: tuple[Address, ...] | BatchAddresses
    frequencies: FrequencyEstimate
    projection: WriteBudgetResult

    @property
    def mask(self) -> Tensor:
        """Differentiable m in candidate-address order, including zero rows."""
        return self.projection.m

    @property
    def keep(self) -> Tensor:
        """Physical retention decision; adapters also prune codes/slots/EMA counts."""
        return self.mask.detach() > 0


@dataclass(frozen=True)
class BudgetController:
    ledger: ExposureLedger
    budget: float
    last_q: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ledger, ExposureLedger):
            raise ValueError("ledger must be an ExposureLedger")
        object.__setattr__(self, "budget", _number("budget", self.budget))
        if self.last_q is not None:
            object.__setattr__(self, "last_q", _number("last_q", self.last_q))

    @classmethod
    def empty(cls, *, contract_sha256: str, budget: float,
              kappa: float = 1024.0) -> BudgetController:
        return cls(ExposureLedger.empty(contract_sha256, kappa), budget)

    def apply_block(self, exposures: Iterable[Address],
                    candidate_addresses: Iterable[Address], scores: Tensor,
                    priors: Tensor, *, block_index: int) -> BudgetApplication:
        """Observe all source exposures, then solve over the full candidate set.

        Exposures must precede collision/retention filtering, so even a key
        whose online state is removed contributes to its statistical history.
        Repeated hits count once; an empty block still increments N. No query
        or generated token is an exposure unless the declared source protocol
        explicitly commits it as a new write block.

        Neither scores nor current q/m are detached. Only last_q, a numerical
        search hint, is detached for the next block. The source controller is
        unchanged, including on failure. Apply m at read time; do not overwrite
        raw delta with m*delta. Pruning raw rows is the adapter's separate job.
        """
        addresses = _addresses(candidate_addresses)
        if len(set(addresses)) != len(addresses):
            raise ValueError("candidate_addresses must be unique within the budget population")
        if (not isinstance(scores, Tensor) or not isinstance(priors, Tensor)
                or scores.shape != (len(addresses),) or priors.shape != scores.shape
                or scores.device != priors.device):
            raise ValueError("scores and priors must align with candidates in shape and device")
        ledger = self.ledger.observe_block(exposures, block_index=block_index)
        frequencies = ledger.estimate(addresses, priors)
        projection = solve_budget(scores, frequencies.effective, budget=self.budget,
                                  warm_start_q=self.last_q)
        following = BudgetController(ledger, self.budget, float(projection.q.detach().cpu()))
        return BudgetApplication(following, addresses, frequencies, projection)

    def state_dict(self) -> dict:
        """Legacy JSON export; production checkpoints use tensor_state_dict."""
        return {"schema": _SCHEMA, "ledger": self.ledger.state_dict(),
                "budget": self.budget, "last_q": self.last_q}

    @classmethod
    def from_state_dict(cls, state: dict, *, expected_contract_sha256: str,
                        expected_budget: float, expected_kappa: float = 1024.0
                        ) -> BudgetController:
        if type(state) is not dict or set(state) != _STATE_KEYS:
            raise ValueError("controller state must contain exactly the expected fields")
        if type(state["schema"]) is not str or state["schema"] != _SCHEMA:
            raise ValueError("unsupported controller schema")
        budget = _number("budget", state["budget"])
        if budget != _number("expected_budget", expected_budget):
            raise ValueError("controller budget identity mismatch")
        ledger = ExposureLedger.from_state_dict(state["ledger"],
            expected_contract_sha256=expected_contract_sha256,
            expected_kappa=expected_kappa)
        return cls(ledger, budget, state["last_q"])

    def apply_block_batch(self, exposure_banks, exposure_rows, candidate_banks, candidate_rows,
                          scores: Tensor, priors: Tensor, *, block_index: int) -> BudgetApplication:
        """Typed online path; no complete address tuple/list or mapping iteration.

        Sorted per-bank candidates take a linear validation pass. Arbitrarily
        ordered external candidate batches retain their order and use a slower
        uniqueness check. CPU run lookup transfers only current IDs/results.
        """
        exposed_banks, exposed_rows = batch_arrays(exposure_banks, exposure_rows)
        banks, rows = batch_arrays(candidate_banks, candidate_rows)
        for code in (0, 1):
            selected = rows[banks == code]
            if len(selected) > 1 and not np.all(selected[1:] > selected[:-1]):
                if len(np.unique(selected)) != len(selected):
                    raise ValueError("candidate_addresses must be unique within the budget population")
        if (not isinstance(scores, Tensor) or not isinstance(priors, Tensor)
                or scores.shape != (len(rows),) or priors.shape != scores.shape
                or scores.device != priors.device):
            raise ValueError("scores and priors must align with candidates in shape and device")
        ledger = self.ledger.observe_batch(exposed_banks, exposed_rows, block_index=block_index)
        frequencies = ledger.estimate_batch(banks, rows, priors)
        projection = solve_budget(scores, frequencies.effective, budget=self.budget, warm_start_q=self.last_q)
        following = BudgetController(ledger, self.budget, float(projection.q.detach().cpu()))
        return BudgetApplication(following, BatchAddresses(banks, rows), frequencies, projection)

    def tensor_state_dict(self):
        """Typed continuation metadata, compacted once at a saved boundary."""
        return {"schema": _TENSOR_SCHEMA, "ledger": self.ledger.tensor_state_dict(),
                "budget": self.budget, "last_q": self.last_q}

    @classmethod
    def from_tensor_state_dict(cls, state, *, expected_contract_sha256: str,
                               expected_budget: float, expected_kappa: float = 1024.0):
        if type(state) is not dict or set(state) != _STATE_KEYS or state["schema"] != _TENSOR_SCHEMA:
            raise ValueError("invalid typed budget controller schema")
        budget = _number("budget", state["budget"])
        if budget != _number("expected_budget", expected_budget):
            raise ValueError("controller budget identity mismatch")
        ledger = ExposureLedger.from_tensor_state_dict(state["ledger"],
            expected_contract_sha256=expected_contract_sha256, expected_kappa=expected_kappa)
        return cls(ledger, budget, state["last_q"])

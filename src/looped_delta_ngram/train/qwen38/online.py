"""Functional two-bank writer -> EMA -> scores -> budget -> prune integration.

Budget populations must explicitly partition the native and unigram banks.
Independent owners have independent exposure ledgers and q caches. Priors
must be supplied from the caller's bound native frequency artifact; accepting
an identity and mapping here does not build or verify that corpus artifact.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

import torch
from torch import Tensor

from .controller import BudgetApplication, BudgetController
from .frequency import Address, ExposureLedger
from .memory import Qwen38TrainingMemory
from .state import ActiveRowBank, StateCapPolicy, COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA
from .retrieval import RetrievalState
from .writer import BankWriteEvents, TwoBankWriteEvents


def _read_mask(bank: ActiveRowBank, masks: Tensor, owners, rows):
    positions = bank._positions(bank._queries(owners, rows))
    if not len(bank):
        return masks.new_zeros(len(rows))
    return torch.where(positions >= 0, masks[positions.clamp_min(0)],
                       torch.zeros_like(positions, dtype=torch.float32))


@dataclass(frozen=True)
class BudgetPopulation:
    name: str
    banks: tuple[str, ...]
    budget: float

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("budget population needs a nonblank name")
        object.__setattr__(self, "banks", tuple(self.banks))
        if (not self.banks or len(set(self.banks)) != len(self.banks)
                or any(bank not in ("native", "unigram") for bank in self.banks)):
            raise ValueError("budget population needs distinct native/unigram banks")
        # Share the controller's finite nonnegative scalar validation.
        BudgetController.empty(contract_sha256="0" * 64, budget=self.budget)


@dataclass(frozen=True)
class OnlinePolicy:
    frequency_contract_sha256: str
    populations: tuple[BudgetPopulation, ...]
    kappa: float = 1024.
    state_caps: StateCapPolicy = field(default_factory=StateCapPolicy)
    readout: str = "mixed"

    def __post_init__(self):
        if self.readout not in ("mixed", "v75_slots", "v8_clean"):
            raise ValueError("readout must select mixed, v75_slots or v8_clean")
        if not isinstance(self.state_caps, StateCapPolicy):
            raise ValueError("state_caps must be an immutable StateCapPolicy")
        ExposureLedger.empty(self.frequency_contract_sha256, self.kappa)
        object.__setattr__(self, "populations", tuple(self.populations))
        if any(not isinstance(p, BudgetPopulation) for p in self.populations):
            raise ValueError("populations must contain BudgetPopulation objects")
        banks = [bank for pop in self.populations for bank in pop.banks]
        if sorted(banks) != ["native", "unigram"]:
            raise ValueError("budget populations must partition both banks exactly once")
        if len({p.name for p in self.populations}) != len(self.populations):
            raise ValueError("budget population names must be unique")


@dataclass(frozen=True)
class ScoredBank:
    rows: ActiveRowBank
    scores: Tensor
    masks: Tensor
    priors: Tensor | None = None  # Frozen FP64 p0, bound by OnlineMemory.policy identity.

    def __post_init__(self):
        if not isinstance(self.rows, ActiveRowBank):
            raise ValueError("rows must be an ActiveRowBank")
        for name in ("scores", "masks"):
            value = getattr(self, name)
            if (not isinstance(value, Tensor) or value.layout != torch.strided
                    or value.shape != (len(self.rows),) or value.dtype != torch.float32
                    or value.device != self.rows.device or not bool(torch.isfinite(value.detach()).all())):
                raise ValueError(f"{name} must be finite FP32 [active rows] on the bank device")
        if bool(((self.masks.detach() < 0) | (self.masks.detach() > 1)).any()):
            raise ValueError("masks must lie in [0,1]")
        if self.priors is not None:
            if (not isinstance(self.priors, Tensor) or self.priors.layout != torch.strided
                    or self.priors.dtype != torch.float64 or self.priors.shape != (len(self.rows),)
                    or self.priors.device != self.rows.device or self.priors.requires_grad
                    or not bool((torch.isfinite(self.priors) & (self.priors >= 0) & (self.priors <= 1)).all())):
                raise ValueError("cached priors must be frozen finite FP64 block probabilities aligned with rows")

    def read_mask(self, owners, rows):
        return _read_mask(self.rows, self.masks, owners, rows)

    def prune(self, keep):
        return ScoredBank(self.rows.prune(keep), self.scores[keep], self.masks[keep],
                          None if self.priors is None else self.priors[keep])


def _lookup_new_priors(prior_probabilities, bank, row_ids):
    if not len(row_ids):
        return torch.empty(0, dtype=torch.float64, device=row_ids.device)
    lookup = getattr(prior_probabilities, "lookup_batch", None)
    if callable(lookup):
        banks = torch.full_like(row_ids, 0 if bank == "native" else 1, dtype=torch.int8)
        result = lookup(banks, row_ids)
        if (not isinstance(result, Tensor) or result.layout != torch.strided or result.shape != row_ids.shape
                or result.dtype != torch.float64 or result.device != row_ids.device or result.requires_grad
                or not bool((torch.isfinite(result) & (result >= 0) & (result <= 1)).all())):
            raise ValueError("batched priors must return frozen finite FP64 probabilities on the query device")
        return result
    # Small-fixture/legacy mappings only. Existing active rows are cached;
    # even this compatibility path never revisits their Python address keys.
    try:
        values = [prior_probabilities[(bank, row)] for row in row_ids.tolist()]
        if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in values):
            raise ValueError("invalid probability")
        return torch.tensor(values, dtype=torch.float64, device=row_ids.device)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("priors must provide every complete candidate address") from error


def _merge_metadata(old: ScoredBank, rows: ActiveRowBank, events: BankWriteEvents,
                    prior_probabilities, *, clean_scores: bool) -> ScoredBank:
    old_positions = rows._positions(old.rows._keys())
    scores = rows.delta.new_zeros(len(rows)).index_copy(0, old_positions, old.scores)
    masks = rows.delta.new_ones(len(rows)).index_copy(0, old_positions, old.masks)
    keys = torch.stack((events.owner_ids, events.row_ids), 1)
    if len(keys):
        unique, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        count = torch.bincount(inverse, minlength=len(unique))
        means = events.scores.new_zeros(len(unique)).index_add(0, inverse, events.scores) / count
        touched_positions = rows._positions(unique)
        if clean_scores:
            # upsert_block has counted this block once per active (owner, row).
            n = rows.counts[touched_positions].double()
            if events.bank == "native":
                weight = .02 / -torch.expm1(n * math.log(.98))
                weight = torch.where(n == 1, torch.ones_like(weight), weight)
            else:
                weight = n.reciprocal()
            weight = weight.to(means.dtype)
            means = (1. - weight) * scores[touched_positions] + weight * means
        scores = scores.index_copy(0, touched_positions, means)
    if old.priors is None:
        # A manually constructed legacy fixture has not bound its priors yet.
        # New production states start with an empty typed cache instead.
        priors = _lookup_new_priors(prior_probabilities, events.bank, rows.row_ids)
    else:
        priors = torch.zeros(len(rows), dtype=torch.float64, device=rows.device)
        priors = priors.index_copy(0, old_positions, old.priors)
        fresh = torch.ones(len(rows), dtype=torch.bool, device=rows.device)
        fresh[old_positions] = False
        positions = fresh.nonzero().flatten()
        priors = priors.index_copy(0, positions,
            _lookup_new_priors(prior_probabilities, events.bank, rows.row_ids[positions]))
    return ScoredBank(rows, scores, masks, priors)


@dataclass(frozen=True)
class OnlineWriteResult:
    state: OnlineMemory
    budgets: Mapping[tuple[int, str], BudgetApplication]


@dataclass(frozen=True)
class OnlineReadView:
    """Query-only values/masks; no writes, controller changes or source history replacement."""
    native_rows: ActiveRowBank
    unigram_rows: ActiveRowBank
    native_masks: Tensor
    unigram_masks: Tensor
    native_retrieval: RetrievalState | None = None
    unigram_retrieval: RetrievalState | None = None
    clean: bool = False

    def __post_init__(self):
        Qwen38TrainingMemory(self.native_rows, self.unigram_rows)
        for rows, masks in ((self.native_rows, self.native_masks), (self.unigram_rows, self.unigram_masks)):
            ScoredBank(rows, masks.new_zeros(len(rows)), masks)
        if (self.native_retrieval is None) != (self.unigram_retrieval is None):
            raise ValueError("both banks must share the readout mode")
        if self.clean and self.native_retrieval is not None:
            raise ValueError("V8 clean cannot read occurrence state")
        for name in ("native", "unigram"):
            retrieval, rows = getattr(self, name + "_retrieval"), getattr(self, name + "_rows")
            if retrieval is not None:
                _check_retrieval(retrieval, rows, name)

    def contextual_read(self, bank, owners, row_ids, hidden, gate):
        if bank not in ("native", "unigram"):
            raise ValueError("unknown contextual bank")
        retrieval = getattr(self, bank + "_retrieval")
        if retrieval is None:
            raise ValueError("contextual reads require occurrence/code state")
        rows = getattr(self, bank + "_rows")
        masks = getattr(self, bank + "_masks")
        mixed = rows.lookup(owners, row_ids).delta
        candidates = retrieval.candidates(owners, row_ids, mixed,
            mask=_read_mask(rows, masks, owners, row_ids))
        return gate(candidates.values, candidates.codes, hidden, candidates.hits, candidates.available)

    def read_native(self, owners, rows, base, *, gamma=None):
        if self.clean and gamma is not None:
            raise ValueError("V8 clean has no read gate")
        return self.native_rows.read(owners, rows, base,
            mask=_read_mask(self.native_rows, self.native_masks, owners, rows), gamma=gamma)

    def read_unigram(self, owners, rows, *, gamma=None):
        if self.clean and gamma is not None:
            raise ValueError("V8 clean has no read gate")
        base = self.unigram_rows.delta.new_zeros((len(rows), self.unigram_rows.width))
        return self.unigram_rows.read(owners, rows, base,
            mask=_read_mask(self.unigram_rows, self.unigram_masks, owners, rows), gamma=gamma)


@dataclass(frozen=True)
class OnlineMemory:
    policy: OnlinePolicy
    native: ScoredBank
    unigram: ScoredBank
    controllers: Mapping[tuple[int, str], BudgetController]
    native_retrieval: RetrievalState | None = None
    unigram_retrieval: RetrievalState | None = None

    def __post_init__(self):
        if not isinstance(self.policy, OnlinePolicy):
            raise ValueError("policy must be an OnlinePolicy")
        Qwen38TrainingMemory(self.native.rows, self.unigram.rows, state_caps=self.policy.state_caps)
        populations = {p.name: p for p in self.policy.populations}
        controllers = dict(self.controllers)
        owner_blocks = {}
        for (owner, name), controller in controllers.items():
            if type(owner) is not int or owner < 0 or name not in populations:
                raise ValueError("invalid controller owner or population")
            pop = populations[name]
            if (not isinstance(controller, BudgetController)
                    or controller.budget != pop.budget
                    or controller.ledger.contract_sha256 != self.policy.frequency_contract_sha256
                    or controller.ledger.kappa != self.policy.kappa
                    or controller.ledger.bank_mask & ~sum(1 if bank == "native" else 2 for bank in pop.banks)):
                raise ValueError("controller identity differs from the online policy")
            owner_blocks.setdefault(owner, {})[name] = controller.ledger.block_count
        for blocks in owner_blocks.values():
            if set(blocks) != set(populations) or len(set(blocks.values())) != 1:
                raise ValueError("each owner's populations must share one complete block clock")
        for bank in (self.native, self.unigram):
            owner_ids = torch.tensor(tuple(owner_blocks), dtype=torch.int64, device=bank.rows.device)
            if bool((~torch.isin(bank.rows.owner_ids, owner_ids)).any()):
                raise ValueError("active owner has no exposure/controller history")
        for name in ("native", "unigram"):
            retrieval = getattr(self, name + "_retrieval")
            if self.policy.readout == "v75_slots":
                _check_retrieval(retrieval, getattr(self, name).rows, name)
            elif retrieval is not None:
                raise ValueError("mixed-only policy must not carry hidden occurrence state")
        object.__setattr__(self, "controllers", MappingProxyType(controllers))

    @classmethod
    def empty(cls, policy: OnlinePolicy, *, device="cpu") -> OnlineMemory:
        if not isinstance(policy, OnlinePolicy):
            raise ValueError("policy must be an OnlinePolicy")
        memory = Qwen38TrainingMemory.empty(device=device, state_caps=policy.state_caps)
        def scored(rows):
            return ScoredBank(rows, rows.delta.new_empty(0), rows.delta.new_empty(0),
                              torch.empty(0, dtype=torch.float64, device=rows.device))
        retrieval = ([RetrievalState.empty(name, rows.width, device=device)
                      for name, rows in (("native", memory.native), ("unigram", memory.unigram))]
                     if policy.readout == "v75_slots" else [None, None])
        return cls(policy, scored(memory.native), scored(memory.unigram), {}, *retrieval)

    @property
    def memory(self):
        if self.policy.readout == "v8_clean":
            return Qwen38TrainingMemory(self.native.rows, self.unigram.rows, alpha=.98,
                unigram_alpha=1., state_caps=self.policy.state_caps)
        return Qwen38TrainingMemory(self.native.rows, self.unigram.rows, state_caps=self.policy.state_caps)

    def read_native(self, owners, rows, base, *, gamma=None):
        if self.policy.readout == "v8_clean" and gamma is not None:
            raise ValueError("V8 clean has no read gate")
        return self.native.rows.read(owners, rows, base,
            mask=self.native.read_mask(owners, rows), gamma=gamma)

    def read_unigram(self, owners, rows, *, gamma=None):
        if self.policy.readout == "v8_clean" and gamma is not None:
            raise ValueError("V8 clean has no read gate")
        return self.memory.read_unigram(owners, rows,
            mask=self.unigram.read_mask(owners, rows), gamma=gamma)

    def reader_payload(self) -> dict[str, Tensor]:
        """All differentiable query-state fields for MultiTensorAdjointBridge.

        Scores influence the current read through m and are deliberately not a
        separate reader input. Future code/slot paths must extend this payload
        when those paths are implemented; this view does not claim to supply them.
        """
        result = {"native_delta": self.native.rows.delta, "native_mask": self.native.masks,
                  "unigram_delta": self.unigram.rows.delta, "unigram_mask": self.unigram.masks}
        for name in ("native", "unigram"):
            retrieval = getattr(self, name + "_retrieval")
            if retrieval is not None:
                result.update({name + "_retrieval_" + key: value
                               for key, value in retrieval.reader_payload().items()})
        return result

    def reader_view(self, payload: Mapping[str, Tensor] | None = None) -> OnlineReadView:
        """Bind direct tensors or a query ticket's replacement leaves, without mutation."""
        if payload is None:
            payload = self.reader_payload()
        if not isinstance(payload, Mapping) or set(payload) != set(self.reader_payload()):
            raise ValueError("reader payload must include both deltas and both differentiable masks")
        def rebound(name):
            rows = getattr(self, name).rows
            return ActiveRowBank(rows.owner_ids, rows.row_ids, payload[name + "_delta"],
                                 rows.counts, rows.base_rows)
        retrieval = []
        for name in ("native", "unigram"):
            original = getattr(self, name + "_retrieval")
            retrieval.append(None if original is None else original.reader_view({
                key: payload[name + "_retrieval_" + key] for key in original.reader_payload()}))
        return OnlineReadView(rebound("native"), rebound("unigram"),
                              payload["native_mask"], payload["unigram_mask"], *retrieval,
                              clean=self.policy.readout == "v8_clean")

    def apply_block(self, events: TwoBankWriteEvents, *, block_indices: Mapping[int, int],
                    prior_probabilities: Mapping[Address, float],
                    prior_contract_sha256: str, event_codes: Mapping[str, Tensor] | None = None,
                    diagnostics=None) -> OnlineWriteResult:
        """Apply one source block per listed owner, transactionally by value.

        Same-block duplicate targets and scores use the same event means.
        Optional raw-state radial caps apply after EMA, before masks/pruning;
        they do not replace the writer's separate target cap or the budget.
        Every event address is exposed before zero-mask rows are removed.
        Old source states and the original writer graph remain unchanged.
        Queries must use read methods and never call this function implicitly.
        """
        if not isinstance(events, TwoBankWriteEvents):
            raise ValueError("apply_block requires validated two-bank events")
        if self.policy.readout == "v75_slots":
            if not isinstance(event_codes, Mapping) or set(event_codes) != {"native", "unigram"}:
                raise ValueError("V7.5 updates require source routing codes for both banks")
        elif event_codes is not None:
            raise ValueError("mixed-only updates cannot accept unused routing codes")
        owners = tuple(events.owner_ids.tolist())
        if (not isinstance(block_indices, Mapping) or set(block_indices) != set(owners)
                or any(type(owner) is not int for owner in block_indices)):
            raise ValueError("block_indices must cover exactly this batch's owners")
        if prior_contract_sha256 != self.policy.frequency_contract_sha256:
            raise ValueError("prior frequency contract identity mismatch")
        if not isinstance(prior_probabilities, Mapping):
            raise ValueError("prior_probabilities must be a frozen address mapping")
        controllers = dict(self.controllers)
        # Validate all clocks before constructing new writer history.
        for owner in owners:
            for pop in self.policy.populations:
                key = (owner, pop.name)
                controller = controllers.get(key) or BudgetController.empty(
                    contract_sha256=self.policy.frequency_contract_sha256,
                    budget=pop.budget, kappa=self.policy.kappa)
                if type(block_indices[owner]) is not int or block_indices[owner] != controller.ledger.block_count:
                    raise ValueError("each block index must match its owner's next write block")
                controllers[key] = controller
        memory = self.memory.write_native(events.native.owner_ids, events.native.row_ids,
            events.native.targets, events.native.base_rows, diagnostics=diagnostics)
        memory = memory.write_unigram(events.unigram.owner_ids, events.unigram.row_ids, events.unigram.targets,
                                     diagnostics=diagnostics)
        retrieval = {}
        if self.policy.readout == "v75_slots":
            for name, mode in (("native", COMPLETE_ROW_EMA), ("unigram", ZERO_BASE_BIAS_CORRECTED_EMA)):
                current = getattr(events, name)
                kwargs = {"base_rows": current.base_rows} if name == "native" else {}
                retrieval[name] = getattr(self, name + "_retrieval").write_block(
                    current.owner_ids, current.row_ids, current.targets, event_codes[name],
                    block_indices=block_indices, mode=mode, alpha=memory.alpha,
                    state_cap=getattr(self.policy.state_caps, name), diagnostics=diagnostics, **kwargs)
        all_events = {"native": events.native, "unigram": events.unigram}
        banks = {name: _merge_metadata(getattr(self, name), getattr(memory, name), current,
                                      prior_probabilities, clean_scores=self.policy.readout == "v8_clean")
                 for name, current in all_events.items()}
        applications = {}
        for owner in owners:
            for pop in self.policy.populations:
                locations, row_ids, bank_ids, scores, probabilities, exposed_rows, exposed_banks = [], [], [], [], [], [], []
                for bank_name in pop.banks:
                    bank, current = banks[bank_name], all_events[bank_name]
                    positions = (bank.rows.owner_ids == owner).nonzero().flatten()
                    locations.append((bank_name, positions))
                    code = 0 if bank_name == "native" else 1
                    row_ids.append(bank.rows.row_ids[positions])
                    bank_ids.append(torch.full_like(positions, code, dtype=torch.int8))
                    scores.append(bank.scores[positions])
                    probabilities.append(bank.priors[positions])
                    exposed = current.row_ids[current.owner_ids == owner]
                    exposed_rows.append(exposed)
                    exposed_banks.append(torch.full_like(exposed, code, dtype=torch.int8))
                score = torch.cat(scores)
                key = (owner, pop.name)
                result = controllers[key].apply_block_batch(torch.cat(exposed_banks), torch.cat(exposed_rows),
                    torch.cat(bank_ids), torch.cat(row_ids), score, torch.cat(probabilities), block_index=block_indices[owner])
                if diagnostics is not None:
                    diagnostics.record_budget(owner, block_indices[owner], pop.name, score)
                controllers[key], applications[key] = result.controller, result
                start = 0
                for bank_name, positions in locations:
                    bank = banks[bank_name]
                    masks = bank.masks.index_copy(0, positions, result.mask[start:start + len(positions)])
                    banks[bank_name] = ScoredBank(bank.rows, bank.scores, masks, bank.priors)
                    start += len(positions)
        # Physical pruning keeps delta/EMA counts/score/m aligned. The independent
        # ledgers above intentionally keep even the removed addresses.
        keep = {name: bank.masks.detach() > 0 for name, bank in banks.items()}
        for name in retrieval:
            _check_retrieval(retrieval[name], banks[name].rows, name)
        banks = {name: bank.prune(keep[name]) for name, bank in banks.items()}
        slots = [retrieval[name].prune(keep[name]) if name in retrieval else None
                 for name in ("native", "unigram")]
        state = OnlineMemory(self.policy, banks["native"], banks["unigram"], controllers, *slots)
        return OnlineWriteResult(state, MappingProxyType(applications))


def _check_retrieval(retrieval, rows, name):
    if (not isinstance(retrieval, RetrievalState) or retrieval.bank != name
            or retrieval.width != rows.width or retrieval.code_dim != 64
            or retrieval.device != rows.device
            or not torch.equal(retrieval.owner_ids, rows.owner_ids)
            or not torch.equal(retrieval.row_ids, rows.row_ids)
            or not torch.equal(retrieval.counts, rows.counts)):
        raise ValueError("occurrence/code state must exactly match the active bank and write counts")

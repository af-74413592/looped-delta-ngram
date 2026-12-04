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
from .state import ActiveRowBank, StateCapPolicy
from .writer import BankWriteEvents, TwoBankWriteEvents

def _read_mask(bank: ActiveRowBank, masks: Tensor, owners, rows):
    positions = bank._positions(bank._queries(owners, rows))
    if not len(bank):
        return masks.new_zeros(len(rows))
    return torch.where(positions >= 0, masks[positions.clamp_min(0)], torch.zeros_like(positions, dtype=torch.float32))

@dataclass(frozen=True)
class BudgetPopulation:
    name: str
    banks: tuple[str, ...]
    budget: float

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('budget population needs a nonblank name')
        object.__setattr__(self, 'banks', tuple(self.banks))
        if not self.banks or len(set(self.banks)) != len(self.banks) or any((bank not in ('native', 'unigram') for bank in self.banks)):
            raise ValueError('budget population needs distinct native/unigram banks')
        BudgetController.empty(contract_sha256='0' * 64, budget=self.budget)

@dataclass(frozen=True)
class OnlinePolicy:
    frequency_contract_sha256: str
    populations: tuple[BudgetPopulation, ...]
    kappa: float = 1024.0
    state_caps: StateCapPolicy = field(default_factory=StateCapPolicy)
    readout: str = 'mean_slot'

    def __post_init__(self):
        if self.readout not in ('mean_slot',):
            raise ValueError('readout must be mean_slot')
        if not isinstance(self.state_caps, StateCapPolicy):
            raise ValueError('state_caps must be an immutable StateCapPolicy')
        ExposureLedger.empty(self.frequency_contract_sha256, self.kappa)
        object.__setattr__(self, 'populations', tuple(self.populations))
        if any((not isinstance(p, BudgetPopulation) for p in self.populations)):
            raise ValueError('populations must contain BudgetPopulation objects')
        banks = [bank for pop in self.populations for bank in pop.banks]
        if sorted(banks) != ['native', 'unigram']:
            raise ValueError('budget populations must partition both banks exactly once')
        if len({p.name for p in self.populations}) != len(self.populations):
            raise ValueError('budget population names must be unique')

@dataclass(frozen=True)
class ScoredBank:
    rows: ActiveRowBank
    scores: Tensor
    masks: Tensor
    priors: Tensor | None = None

    def __post_init__(self):
        if not isinstance(self.rows, ActiveRowBank):
            raise ValueError('rows must be an ActiveRowBank')
        for name in ('scores', 'masks'):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.layout != torch.strided or value.shape != (len(self.rows),) or (value.dtype != torch.float32) or (value.device != self.rows.device) or (not bool(torch.isfinite(value.detach()).all())):
                raise ValueError(f'{name} must be finite FP32 [active rows] on the bank device')
        if bool(((self.masks.detach() < 0) | (self.masks.detach() > 1)).any()):
            raise ValueError('masks must lie in [0,1]')
        if self.priors is not None:
            if not isinstance(self.priors, Tensor) or self.priors.layout != torch.strided or self.priors.dtype != torch.float64 or (self.priors.shape != (len(self.rows),)) or (self.priors.device != self.rows.device) or self.priors.requires_grad or (not bool((torch.isfinite(self.priors) & (self.priors >= 0) & (self.priors <= 1)).all())):
                raise ValueError('cached priors must be frozen finite FP64 block probabilities aligned with rows')

    def read_mask(self, owners, rows):
        return _read_mask(self.rows, self.masks, owners, rows)

    def prune(self, keep):
        return ScoredBank(self.rows.prune(keep), self.scores[keep], self.masks[keep], None if self.priors is None else self.priors[keep])

def _lookup_new_priors(prior_probabilities, bank, row_ids):
    if not len(row_ids):
        return torch.empty(0, dtype=torch.float64, device=row_ids.device)
    lookup = getattr(prior_probabilities, 'lookup_batch', None)
    if callable(lookup):
        banks = torch.full_like(row_ids, 0 if bank == 'native' else 1, dtype=torch.int8)
        result = lookup(banks, row_ids)
        if not isinstance(result, Tensor) or result.layout != torch.strided or result.shape != row_ids.shape or (result.dtype != torch.float64) or (result.device != row_ids.device) or result.requires_grad or (not bool((torch.isfinite(result) & (result >= 0) & (result <= 1)).all())):
            raise ValueError('batched priors must return frozen finite FP64 probabilities on the query device')
        return result
    try:
        values = [prior_probabilities[bank, row] for row in row_ids.tolist()]
        if any((type(p) not in (int, float) or not math.isfinite(p) or (not 0 <= p <= 1) for p in values)):
            raise ValueError('invalid probability')
        return torch.tensor(values, dtype=torch.float64, device=row_ids.device)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('priors must provide every complete candidate address') from error

def _merge_metadata(old: ScoredBank, rows: ActiveRowBank, events: BankWriteEvents, prior_probabilities) -> ScoredBank:
    old_positions = rows._positions(old.rows._keys())
    scores = rows.delta.new_zeros(len(rows)).index_copy(0, old_positions, old.scores)
    masks = rows.delta.new_ones(len(rows)).index_copy(0, old_positions, old.masks)
    keys = torch.stack((events.owner_ids, events.row_ids), 1)
    if len(keys):
        unique, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        count = torch.bincount(inverse, minlength=len(unique))
        means = events.scores.new_zeros(len(unique)).index_add(0, inverse, events.scores) / count
        touched_positions = rows._positions(unique)
        n = rows.counts[touched_positions].double()
        if events.bank == 'native':
            weight = 0.02 / -torch.expm1(n * math.log(0.98))
            weight = torch.where(n == 1, torch.ones_like(weight), weight)
        else:
            weight = n.reciprocal()
        weight = weight.to(means.dtype)
        means = (1.0 - weight) * scores[touched_positions] + weight * means
        scores = scores.index_copy(0, touched_positions, means)
    if old.priors is None:
        priors = _lookup_new_priors(prior_probabilities, events.bank, rows.row_ids)
    else:
        priors = torch.zeros(len(rows), dtype=torch.float64, device=rows.device)
        priors = priors.index_copy(0, old_positions, old.priors)
        fresh = torch.ones(len(rows), dtype=torch.bool, device=rows.device)
        fresh[old_positions] = False
        positions = fresh.nonzero().flatten()
        priors = priors.index_copy(0, positions, _lookup_new_priors(prior_probabilities, events.bank, rows.row_ids[positions]))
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

    def __post_init__(self):
        Qwen38TrainingMemory(self.native_rows, self.unigram_rows)
        for rows, masks in ((self.native_rows, self.native_masks), (self.unigram_rows, self.unigram_masks)):
            ScoredBank(rows, masks.new_zeros(len(rows)), masks)

    def read_native(self, owners, rows, base):
        return self.native_rows.read(owners, rows, base, mask=_read_mask(self.native_rows, self.native_masks, owners, rows))

    def read_unigram(self, owners, rows):
        base = self.unigram_rows.delta.new_zeros((len(rows), self.unigram_rows.width))
        return self.unigram_rows.read(owners, rows, base, mask=_read_mask(self.unigram_rows, self.unigram_masks, owners, rows))

@dataclass(frozen=True)
class OnlineMemory:
    policy: OnlinePolicy
    native: ScoredBank
    unigram: ScoredBank
    controllers: Mapping[tuple[int, str], BudgetController]

    def __post_init__(self):
        if not isinstance(self.policy, OnlinePolicy):
            raise ValueError('policy must be an OnlinePolicy')
        Qwen38TrainingMemory(self.native.rows, self.unigram.rows, state_caps=self.policy.state_caps)
        populations = {p.name: p for p in self.policy.populations}
        controllers = dict(self.controllers)
        owner_blocks = {}
        for (owner, name), controller in controllers.items():
            if type(owner) is not int or owner < 0 or name not in populations:
                raise ValueError('invalid controller owner or population')
            pop = populations[name]
            if not isinstance(controller, BudgetController) or controller.budget != pop.budget or controller.ledger.contract_sha256 != self.policy.frequency_contract_sha256 or (controller.ledger.kappa != self.policy.kappa) or controller.ledger.bank_mask & ~sum((1 if bank == 'native' else 2 for bank in pop.banks)):
                raise ValueError('controller identity differs from the online policy')
            owner_blocks.setdefault(owner, {})[name] = controller.ledger.block_count
        for blocks in owner_blocks.values():
            if set(blocks) != set(populations) or len(set(blocks.values())) != 1:
                raise ValueError("each owner's populations must share one complete block clock")
        for bank in (self.native, self.unigram):
            owner_ids = torch.tensor(tuple(owner_blocks), dtype=torch.int64, device=bank.rows.device)
            if bool((~torch.isin(bank.rows.owner_ids, owner_ids)).any()):
                raise ValueError('active owner has no exposure/controller history')
        object.__setattr__(self, 'controllers', MappingProxyType(controllers))

    @classmethod
    def empty(cls, policy: OnlinePolicy, *, device='cpu'):
        if not isinstance(policy, OnlinePolicy):
            raise ValueError('policy must be an OnlinePolicy')
        memory = Qwen38TrainingMemory.empty(device=device, state_caps=policy.state_caps)

        def scored(rows):
            return ScoredBank(rows, rows.delta.new_empty(0), rows.delta.new_empty(0), torch.empty(0, dtype=torch.float64, device=rows.device))
        return cls(policy, scored(memory.native), scored(memory.unigram), {})

    @property
    def memory(self):
        return Qwen38TrainingMemory(self.native.rows, self.unigram.rows, alpha=0.98, unigram_alpha=1.0, state_caps=self.policy.state_caps)

    def read_native(self, owners, rows, base):
        return self.native.rows.read(owners, rows, base, mask=self.native.read_mask(owners, rows))

    def read_unigram(self, owners, rows):
        return self.memory.read_unigram(owners, rows, mask=self.unigram.read_mask(owners, rows))

    def reader_payload(self):
        return {'native_delta': self.native.rows.delta, 'native_mask': self.native.masks, 'unigram_delta': self.unigram.rows.delta, 'unigram_mask': self.unigram.masks}

    def reader_view(self, payload=None):
        if payload is None:
            payload = self.reader_payload()
        if not isinstance(payload, Mapping) or set(payload) != set(self.reader_payload()):
            raise ValueError('reader payload requires both deltas and masks')

        def rebound(name):
            rows = getattr(self, name).rows
            return ActiveRowBank(rows.owner_ids, rows.row_ids, payload[name + '_delta'], rows.counts, rows.base_rows)
        return OnlineReadView(rebound('native'), rebound('unigram'), payload['native_mask'], payload['unigram_mask'])

    def apply_block(self, events: TwoBankWriteEvents, *, block_indices: Mapping[int, int], prior_probabilities: Mapping[Address, float], prior_contract_sha256: str, event_codes: Mapping[str, Tensor] | None=None, diagnostics=None) -> OnlineWriteResult:
        """Apply one source block per listed owner, transactionally by value.

        Same-block duplicate targets and scores use the same event means.
        Optional raw-state radial caps apply after EMA, before masks/pruning;
        they do not replace the writer's separate target cap or the budget.
        Every event address is exposed before zero-mask rows are removed.
        Old source states and the original writer graph remain unchanged.
        Queries must use read methods and never call this function implicitly.
        """
        if not isinstance(events, TwoBankWriteEvents):
            raise ValueError('apply_block requires validated two-bank events')
        if event_codes is not None:
            raise ValueError('mixed-only updates cannot accept unused routing codes')
        owners = tuple(events.owner_ids.tolist())
        if not isinstance(block_indices, Mapping) or set(block_indices) != set(owners) or any((type(owner) is not int for owner in block_indices)):
            raise ValueError("block_indices must cover exactly this batch's owners")
        if prior_contract_sha256 != self.policy.frequency_contract_sha256:
            raise ValueError('prior frequency contract identity mismatch')
        if not isinstance(prior_probabilities, Mapping):
            raise ValueError('prior_probabilities must be a frozen address mapping')
        controllers = dict(self.controllers)
        for owner in owners:
            for pop in self.policy.populations:
                key = (owner, pop.name)
                controller = controllers.get(key) or BudgetController.empty(contract_sha256=self.policy.frequency_contract_sha256, budget=pop.budget, kappa=self.policy.kappa)
                if type(block_indices[owner]) is not int or block_indices[owner] != controller.ledger.block_count:
                    raise ValueError("each block index must match its owner's next write block")
                controllers[key] = controller
        memory = self.memory.write_native(events.native.owner_ids, events.native.row_ids, events.native.targets, events.native.base_rows, diagnostics=diagnostics)
        memory = memory.write_unigram(events.unigram.owner_ids, events.unigram.row_ids, events.unigram.targets, diagnostics=diagnostics)
        all_events = {'native': events.native, 'unigram': events.unigram}
        banks = {name: _merge_metadata(getattr(self, name), getattr(memory, name), current, prior_probabilities) for name, current in all_events.items()}
        applications = {}
        for owner in owners:
            for pop in self.policy.populations:
                locations, row_ids, bank_ids, scores, probabilities, exposed_rows, exposed_banks = ([], [], [], [], [], [], [])
                for bank_name in pop.banks:
                    bank, current = (banks[bank_name], all_events[bank_name])
                    positions = (bank.rows.owner_ids == owner).nonzero().flatten()
                    locations.append((bank_name, positions))
                    code = 0 if bank_name == 'native' else 1
                    row_ids.append(bank.rows.row_ids[positions])
                    bank_ids.append(torch.full_like(positions, code, dtype=torch.int8))
                    scores.append(bank.scores[positions])
                    probabilities.append(bank.priors[positions])
                    exposed = current.row_ids[current.owner_ids == owner]
                    exposed_rows.append(exposed)
                    exposed_banks.append(torch.full_like(exposed, code, dtype=torch.int8))
                score = torch.cat(scores)
                key = (owner, pop.name)
                result = controllers[key].apply_block_batch(torch.cat(exposed_banks), torch.cat(exposed_rows), torch.cat(bank_ids), torch.cat(row_ids), score, torch.cat(probabilities), block_index=block_indices[owner])
                if diagnostics is not None:
                    diagnostics.record_budget(owner, block_indices[owner], pop.name, score)
                controllers[key], applications[key] = (result.controller, result)
                start = 0
                for bank_name, positions in locations:
                    bank = banks[bank_name]
                    masks = bank.masks.index_copy(0, positions, result.mask[start:start + len(positions)])
                    banks[bank_name] = ScoredBank(bank.rows, bank.scores, masks, bank.priors)
                    start += len(positions)
        keep = {name: bank.masks.detach() > 0 for name, bank in banks.items()}
        banks = {name: bank.prune(keep[name]) for name, bank in banks.items()}
        state = OnlineMemory(self.policy, banks['native'], banks['unigram'], controllers)
        return OnlineWriteResult(state, MappingProxyType(applications))

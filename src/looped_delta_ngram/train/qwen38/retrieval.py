"""V7.5 occurrence retrieval over explicit Qwen3.8 owner/address namespaces.

The legacy gate follows V7ReadoutGate/V7Memory in scripts/v7_runtime.py.
The formal gamma-free router adds a zero-valued null candidate with only a
scalar logit. These are routing codes, not expert codes. The frozen native
table is never a candidate or a gate input.

Native callers pass capped complete targets with base_rows so aggregation
precedes subtraction of frozen T0; unigram callers pass capped zero-base targets. Mixed deltas remain in
ActiveRowBank. Source encoding reads only its ordinary masked mixed delta.
Queries route among mixed and two unweighted recent occurrence deltas, applying
the current budget mask once. The caller adds native T0 after this residual.
Query hidden states are explicit inputs with their full graph: this module does
not choose how a native four-stream hidden state is reduced to 2560 features.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .state import COMPLETE_ROW_EMA, ZERO_BASE_BIAS_CORRECTED_EMA, StateCapConfig, _clip_state_delta
from .row_index import positions_in_sorted_pairs, merge_sorted_pairs


_SCHEMA = "qwen38_v75_retrieval_state_v1"
_PAYLOAD_FIELDS = ("owner_ids", "row_ids", "counts", "codes", "weight_sums",
                   "occurrence_values", "occurrence_codes", "occurrence_block_ids")
_STATIC_FIELDS = ("owner_ids", "row_ids", "counts", "occurrence_block_ids")


def _tensor(name: str, value, *, shape, dtype, device) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.shape != shape or value.dtype != dtype or value.device != device):
        raise ValueError(f"{name} has an invalid shape, dtype, layout or device")
    if value.is_floating_point() and not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(f"{name} must be finite")


def _ids(name: str, value, *, device=None) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.dtype != torch.int64 or value.ndim != 1
            or (device is not None and value.device != device) or bool((value < 0).any())):
        raise ValueError(f"{name} must be nonnegative int64 [rows]")


def _positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class _ClipSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clamp(0., 1.)

    @staticmethod
    def backward(ctx, gradient):
        return gradient


class V75ReadoutGate(nn.Module):
    """Exact V7.5 K=2 hard-forward/soft-backward routing and scalar gamma.

    Candidates are [mixed, oldest occurrence, newest occurrence]. Gamma always
    uses the mixed code, even when routing selects an occurrence. The initial
    bias gap is one, temperature one, delta .25, rho_a=log(expm1(1)), tau=-3.
    Code/query projection initialization uses a local CPU RNG fork as V7 does.
    ``hidden`` is not detached. ``force_mixed`` retains the learned gamma;
    ``force_open`` bypasses gamma only, matching the reference diagnostics.
    """

    def __init__(self, feature_dim: int, hidden_size: int = 2560, *, code_dim: int = 64,
                 seed: int = 17):
        super().__init__()
        for name, value in (("feature_dim", feature_dim), ("hidden_size", hidden_size), ("code_dim", code_dim)):
            _positive_int(name, value)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.code_dim, self.slots, self.temperature = code_dim, 2, 1.
        self.delta, self.epsilon = .25, 1e-8
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.code_projection = nn.Linear(feature_dim, code_dim, bias=False, dtype=torch.float32)
            self.query_projection = nn.Linear(hidden_size, code_dim, bias=False, dtype=torch.float32)
        self.rho_a = nn.Parameter(torch.tensor(math.log(math.expm1(1.)), dtype=torch.float32))
        self.tau = nn.Parameter(torch.tensor(-3., dtype=torch.float32))
        self.bias_mixed = nn.Parameter(torch.tensor(1., dtype=torch.float32))
        self.bias_occurrence = nn.Parameter(torch.tensor(0., dtype=torch.float32))
        self.force_open, self.force_mixed = False, False

    def contract(self) -> dict:
        return {"schema": "qwen38_v75_readout_gate_v1", "feature_dim": self.code_projection.in_features,
                "hidden_size": self.query_projection.in_features, "code_dim": self.code_dim,
                "occurrence_slots": 2, "temperature": 1., "initial_bias_gap": 1.,
                "gamma_delta": .25, "normalization_epsilon": 1e-8,
                "routing": "hard_argmax_forward_softmax_ST_backward_first_tie",
                "gamma_code": "mixed", "query_hidden": "full_gradient",
                "code_role": "routing_not_expert"}

    def normalize(self, value):
        value = value.float()
        return value / value.norm(dim=-1, keepdim=True).clamp_min(self.epsilon)

    def encode(self, features):
        if (not isinstance(features, Tensor) or features.ndim != 2
                or features.shape[1] != self.code_projection.in_features
                or not features.is_floating_point() or features.device != self.code_projection.weight.device):
            raise ValueError("routing features must align with code_projection")
        return self.normalize(self.code_projection(features.to(self.code_projection.weight.dtype)))

    def encode_events(self, features, batch, positions, head_features):
        """Project token features once before gathering native head events.

        This is the same linear code as encode(cat(token, head)), without
        materializing and retaining [events,feature_dim+head_dim] for backward.
        Both token pooling and head embeddings keep their full gradients.
        """
        weight = self.code_projection.weight
        if (not isinstance(features, Tensor) or features.ndim != 3
                or not features.is_floating_point() or features.device != weight.device
                or not isinstance(head_features, Tensor) or head_features.ndim != 2
                or not head_features.is_floating_point() or head_features.device != weight.device
                or features.shape[-1] + head_features.shape[-1] != weight.shape[1]):
            raise ValueError("token and head features must partition the bound code input width")
        for name, value in (("batch", batch), ("positions", positions)):
            if (not isinstance(value, Tensor) or value.dtype != torch.int64
                    or value.shape != (len(head_features),) or value.device != weight.device):
                raise ValueError(f"{name} must be aligned int64 event indices on the code device")
        if bool(((batch < 0) | (batch >= features.shape[0])
                 | (positions < 0) | (positions >= features.shape[1])).any()):
            raise ValueError("routing event indices exceed the source feature frame")
        width = features.shape[-1]
        shared = F.linear(features.to(weight.dtype), weight[:, :width])
        headed = F.linear(head_features.to(weight.dtype), weight[:, width:])
        return self.normalize(shared[batch, positions] + headed)

    def probabilities(self, logits):
        shifted = logits - logits.max(dim=-1, keepdim=True).values
        return (shifted / self.temperature).softmax(-1)

    def _query(self, hidden, length):
        if (not isinstance(hidden, Tensor) or hidden.shape != (length, self.query_projection.in_features)
                or not hidden.is_floating_point() or hidden.device != self.query_projection.weight.device):
            raise ValueError("query hidden must have the explicitly bound [queries,hidden_size] shape")
        return self.query_projection(self.normalize(hidden).to(self.query_projection.weight.dtype))

    def route(self, codes, hidden, available):
        if not isinstance(codes, Tensor) or codes.ndim != 3 or codes.shape[1:] != (3, self.code_dim):
            raise ValueError("routing codes must have shape [queries,3,code_dim]")
        _tensor("available", available, shape=codes.shape[:2], dtype=torch.bool, device=codes.device)
        if not bool(available[:, 0].all()):
            raise ValueError("the mixed candidate must be available, including for empty reads")
        query = self._query(hidden, len(codes))
        scores = (self.normalize(codes) * self.normalize(query)[:, None, :]).sum(-1).clamp(-1., 1.)
        biases = torch.cat((self.bias_mixed.reshape(1), self.bias_occurrence.expand(self.slots)))
        logits = (scores + biases).masked_fill(~available, -torch.inf)
        if self.force_mixed:
            selected = torch.zeros(len(codes), device=codes.device, dtype=torch.long)
            weights = F.one_hot(selected, num_classes=3).to(codes.dtype)
        else:
            selected = logits.argmax(-1)
            hard = F.one_hot(selected, num_classes=3).to(codes.dtype)
            probabilities = self.probabilities(logits)
            weights = hard + (probabilities - probabilities.detach())
        return weights, selected, logits

    def openings(self, codes, hidden):
        if not isinstance(codes, Tensor) or codes.ndim != 2 or codes.shape[1] != self.code_dim:
            raise ValueError("gamma codes must have shape [queries,code_dim]")
        query = self._query(hidden, len(codes))
        score = (self.normalize(codes) * self.normalize(query)).sum(-1).clamp(-1., 1.)
        ell = F.softplus(self.rho_a) * (score - self.tau)
        z = -self.delta + (1. + 2. * self.delta) * ell.sigmoid()
        opened = torch.ones_like(z) if self.force_open else _ClipSTE.apply(z)
        return opened, ell

    def forward(self, values, codes, hidden, hits, available, *, record_stats=False,
                return_details=False):
        # record_stats is accepted for reference-call compatibility. No graph or
        # per-query statistics are retained on this module.
        if type(record_stats) is not bool or type(return_details) is not bool:
            raise ValueError("diagnostic flags must be boolean")
        if (not isinstance(values, Tensor) or values.ndim != 3 or values.shape[1] != 3
                or not isinstance(codes, Tensor) or codes.shape != (*values.shape[:2], self.code_dim)):
            raise ValueError("candidate values/codes must align as [queries,3,width]")
        _tensor("values", values, shape=values.shape, dtype=torch.float32, device=self.query_projection.weight.device)
        _tensor("codes", codes, shape=codes.shape, dtype=torch.float32, device=values.device)
        _tensor("hits", hits, shape=(len(values),), dtype=torch.bool, device=values.device)
        weights, selected, logits = self.route(codes, hidden, available)
        gamma, ell = self.openings(codes[:, 0], hidden)
        selected_values = (weights[:, :, None] * values).sum(1)
        result = gamma[:, None] * selected_values
        if return_details:
            return result, {"weights": weights, "selected": selected, "logits": logits,
                            "gamma": gamma, "ell": ell}
        return result


class V75NullReadout(nn.Module):
    """Gamma-free hard-forward/soft-backward [mixed, old, new, null] router.

    Callers keep supplying the same three already-masked values and routing
    codes. Null has exactly zero value and only a learned scalar logit; it has
    no code, query projection or normalization. Its initial logit -1 cannot
    beat the initial mixed logit in [0, 2], preserving the three-way forward.
    Set ``b_null`` to -inf for an inference bypass of the null candidate.

    The old class remains the frozen gamma reference. Reusing its pure code
    helpers does not initialize that class or construct rho_a/tau parameters.
    Returned diagnostics are detached and no per-query tensors are retained.
    """

    normalize = V75ReadoutGate.normalize
    encode = V75ReadoutGate.encode
    encode_events = V75ReadoutGate.encode_events
    probabilities = V75ReadoutGate.probabilities
    _query = V75ReadoutGate._query

    def __init__(self, feature_dim: int, hidden_size: int = 2560, *, code_dim: int = 64,
                 seed: int = 17):
        super().__init__()
        for name, value in (("feature_dim", feature_dim), ("hidden_size", hidden_size), ("code_dim", code_dim)):
            _positive_int(name, value)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.code_dim, self.slots, self.temperature = code_dim, 2, 1.
        self.epsilon = 1e-8
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.code_projection = nn.Linear(feature_dim, code_dim, bias=False, dtype=torch.float32)
            self.query_projection = nn.Linear(hidden_size, code_dim, bias=False, dtype=torch.float32)
        self.bias_mixed = nn.Parameter(torch.tensor(1., dtype=torch.float32))
        self.bias_occurrence = nn.Parameter(torch.tensor(0., dtype=torch.float32))
        self.b_null = nn.Parameter(torch.tensor(-1., dtype=torch.float32))
        self.force_mixed = False

    def contract(self) -> dict:
        return {"schema": "qwen38_v75_null_readout_v1", "feature_dim": self.code_projection.in_features,
                "hidden_size": self.query_projection.in_features, "code_dim": self.code_dim,
                "occurrence_slots": 2, "candidates": ["mixed", "old", "new", "null"],
                "temperature": 1., "initial_bias_gap": 1., "initial_b_null": -1.,
                "null_value": 0., "null_logit": "learnable_scalar_no_query_or_code",
                "gamma": "absent", "normalization_epsilon": 1e-8,
                "routing": "hard_argmax_forward_softmax_ST_backward_first_tie",
                "query_hidden": "full_gradient", "code_role": "routing_not_expert",
                "mask": "caller applies current m once to the three real values",
                "null_bypass": "b_null=-inf; exact three-candidate forward"}

    def _route_details(self, codes, hidden, available):
        if not isinstance(codes, Tensor) or codes.ndim != 3 or codes.shape[1:] != (3, self.code_dim):
            raise ValueError("routing codes must have shape [queries,3,code_dim]")
        _tensor("available", available, shape=codes.shape[:2], dtype=torch.bool, device=codes.device)
        if not bool(available[:, 0].all()):
            raise ValueError("the mixed candidate must be available, including for empty reads")
        if bool(torch.isnan(self.b_null.detach()) | torch.isposinf(self.b_null.detach())):
            raise ValueError("b_null must be finite or -inf for the null bypass")
        query = self._query(hidden, len(codes))
        scores = (self.normalize(codes) * self.normalize(query)[:, None, :]).sum(-1).clamp(-1., 1.)
        biases = torch.cat((self.bias_mixed.reshape(1), self.bias_occurrence.expand(self.slots)))
        real_logits = (scores + biases).masked_fill(~available, -torch.inf)
        logits = torch.cat((real_logits, self.b_null.expand(len(codes), 1)), -1)
        probabilities = self.probabilities(logits)
        if self.force_mixed:
            selected = torch.zeros(len(codes), device=codes.device, dtype=torch.long)
            weights = F.one_hot(selected, num_classes=4).to(codes.dtype)
        else:
            selected = logits.argmax(-1)
            hard = F.one_hot(selected, num_classes=4).to(codes.dtype)
            weights = hard + (probabilities - probabilities.detach())
        return weights, selected, logits, probabilities

    def route(self, codes, hidden, available):
        weights, selected, logits, _ = self._route_details(codes, hidden, available)
        return weights, selected, logits

    def forward(self, values, codes, hidden, hits, available, *, record_stats=False,
                return_details=False):
        if type(record_stats) is not bool or type(return_details) is not bool:
            raise ValueError("diagnostic flags must be boolean")
        if (not isinstance(values, Tensor) or values.ndim != 3 or values.shape[1] != 3
                or not isinstance(codes, Tensor) or codes.shape != (*values.shape[:2], self.code_dim)):
            raise ValueError("candidate values/codes must align as [queries,3,width]")
        _tensor("values", values, shape=values.shape, dtype=torch.float32, device=self.query_projection.weight.device)
        _tensor("codes", codes, shape=codes.shape, dtype=torch.float32, device=values.device)
        _tensor("hits", hits, shape=(len(values),), dtype=torch.bool, device=values.device)
        weights, selected, logits, probabilities = self._route_details(codes, hidden, available)
        # Null contributes zero. Keep the real candidates' three-term reduction
        # unchanged so initial and -inf-bypass forwards are bitwise identical.
        result = (weights[:, :3, None] * values).sum(1)
        if return_details:
            return result, {"weights": weights.detach(), "selected": selected.detach(),
                            "null_selected": (selected == 3).detach(), "logits": logits.detach(),
                            "probabilities": probabilities.detach(), "hits": hits.detach()}
        return result


@dataclass(frozen=True)
class RetrievalCandidates:
    values: Tensor  # Already multiplied by current row mask exactly once.
    codes: Tensor
    hits: Tensor
    available: Tensor


@dataclass(frozen=True)
class RetrievalState:
    """Functional row-aligned routing history, separate from the mixed delta bank.

    Public tensors are read-only by API. At count one, occurrence column zero
    is the pending raw first occurrence and column one is zero/-1. Neither is
    exposed to readers yet. At count >=2, both columns are public oldest/newest
    occurrences. This representation preserves the pending gradient without
    duplicating the first-write candidate. No update implicitly detaches code
    or target history. Physical pruning removes every field and resets rebirth.
    """

    bank: str
    owner_ids: Tensor
    row_ids: Tensor
    counts: Tensor
    codes: Tensor
    weight_sums: Tensor
    occurrence_values: Tensor
    occurrence_codes: Tensor
    occurrence_block_ids: Tensor

    def __post_init__(self):
        if self.bank not in ("native", "unigram"):
            raise ValueError("retrieval bank must be native or unigram")
        _ids("owner_ids", self.owner_ids)
        n, device = len(self.owner_ids), self.owner_ids.device
        for name in ("row_ids", "counts"):
            _tensor(name, getattr(self, name), shape=(n,), dtype=torch.int64, device=device)
        if bool((self.row_ids < (1 if self.bank == "native" else 0)).any()) or bool((self.counts < 1).any()):
            raise ValueError("active addresses and write counts must be positive in their declared namespace")
        if (not isinstance(self.codes, Tensor) or self.codes.ndim != 2 or self.codes.shape[1] < 1
                or not isinstance(self.occurrence_values, Tensor) or self.occurrence_values.ndim != 3
                or self.occurrence_values.shape[-1] < 1):
            raise ValueError("retrieval values and codes must have explicit positive widths")
        _tensor("codes", self.codes, shape=(n, self.code_dim), dtype=torch.float32, device=device)
        _tensor("weight_sums", self.weight_sums, shape=(n,), dtype=torch.float32, device=device)
        _tensor("occurrence_values", self.occurrence_values, shape=(n, 2, self.width), dtype=torch.float32, device=device)
        _tensor("occurrence_codes", self.occurrence_codes, shape=(n, 2, self.code_dim), dtype=torch.float32, device=device)
        _tensor("occurrence_block_ids", self.occurrence_block_ids, shape=(n, 2), dtype=torch.int64, device=device)
        first = self.counts == 1
        if (bool((self.occurrence_block_ids[:, 0] < 0).any())
                or bool((self.occurrence_block_ids[first, 1] != -1).any())
                or bool((self.occurrence_values[first, 1] != 0).any())
                or bool((self.occurrence_codes[first, 1] != 0).any())
                or bool((self.occurrence_block_ids[~first, 1] <= self.occurrence_block_ids[~first, 0]).any())):
            raise ValueError("occurrence pending/public slot metadata is inconsistent")
        if bool(((self.weight_sums.detach() < 0) | (self.weight_sums.detach() > 1.00001)).any()):
            raise ValueError("code weight sums must lie in [0,1] up to FP32 rounding")
        if n > 1:
            ordered = ((self.owner_ids[1:] > self.owner_ids[:-1])
                       | ((self.owner_ids[1:] == self.owner_ids[:-1]) & (self.row_ids[1:] > self.row_ids[:-1])))
            if not bool(ordered.all()):
                raise ValueError("retrieval addresses must be sorted and unique")

    @property
    def width(self):
        return self.occurrence_values.shape[-1]

    @property
    def code_dim(self):
        return self.codes.shape[-1]

    @property
    def device(self):
        return self.owner_ids.device

    def __len__(self):
        return len(self.owner_ids)

    @classmethod
    def empty(cls, bank: str, width: int, *, code_dim: int = 64, device="cpu") -> RetrievalState:
        _positive_int("width", width)
        _positive_int("code_dim", code_dim)
        ids = torch.empty(0, dtype=torch.int64, device=device)
        return cls(bank, ids, ids.clone(), ids.clone(), torch.empty(0, code_dim, device=device, dtype=torch.float32),
                   torch.empty(0, device=device, dtype=torch.float32), torch.empty(0, 2, width, device=device, dtype=torch.float32),
                   torch.empty(0, 2, code_dim, device=device, dtype=torch.float32), torch.empty(0, 2, dtype=torch.int64, device=device))

    def _keys(self):
        return torch.stack((self.owner_ids, self.row_ids), 1)

    def _queries(self, owners, rows):
        _ids("query owner_ids", owners, device=self.device)
        _ids("query row_ids", rows, device=self.device)
        if owners.shape != rows.shape:
            raise ValueError("owner and row IDs must align")
        return torch.stack((owners, rows), 1)

    def _positions(self, keys):
        return positions_in_sorted_pairs(self.owner_ids, self.row_ids, keys)

    def _gather(self, value, positions):
        if not len(self):
            return value.new_zeros((len(positions), *value.shape[1:]))
        present = (positions >= 0).reshape((-1,) + (1,) * (value.ndim - 1))
        return torch.where(present, value[positions.clamp_min(0)], torch.zeros_like(value[positions.clamp_min(0)]))

    def write_counts(self, owner_ids: Tensor, row_ids: Tensor) -> Tensor:
        """Exact current-lifetime write counts in read order; missing rows are 0.

        Callers must pass the actual addresses chosen by exact/expert lookup.
        Counts advance once per source block touching an address, and reset
        after pruning/rebirth, matching the occurrence availability rule.
        """
        return self._gather(self.counts, self._positions(self._queries(owner_ids, row_ids))).detach()

    def write_block(self, owner_ids: Tensor, row_ids: Tensor, occurrence_values: Tensor,
                    event_codes: Tensor, *, block_indices: Mapping[int, int], mode: str,
                    alpha: float, base_rows: Tensor | None = None,
                    state_cap: StateCapConfig | None = None, diagnostics=None) -> RetrievalState:
        """Average raw capped residual targets/codes once per (owner,row) block.

        Native mixed codes use alpha=.99 without bias correction; unigram uses
        w_n=(1-alpha)/(1-alpha**n), with w_1=1. The caller explicitly selects
        alpha and must match the mixed-value bank's rule. Alpha/new-code weights
        are constants, as reference coefficient.detach(); code/features retain
        their entire graph. No budget mask or gamma enters persistent state.
        For native complete targets, supply base_rows: we first average targets
        in FP32 then subtract each row's detached T0, as the mixed bank does.
        Without base_rows the inputs are already in residual coordinates.
        Cross-block frozen-base identity is owned by the matching ActiveRowBank.
        An explicitly enabled state cap also projects each stored occurrence
        after block averaging, so slot routing cannot bypass the residual bound.
        With no state cap, the original V7.5 raw occurrence rule is unchanged.
        """
        expected = COMPLETE_ROW_EMA if self.bank == "native" else ZERO_BASE_BIAS_CORRECTED_EMA
        if mode != expected:
            raise ValueError("retrieval EMA mode differs from the declared bank")
        if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 <= alpha < 1:
            raise ValueError("alpha must be finite in [0,1)")
        state_cap = StateCapConfig() if state_cap is None else state_cap
        if not isinstance(state_cap, StateCapConfig):
            raise TypeError("occurrence state cap must be explicit")
        allowed_caps = ("none", "native_relative") if self.bank == "native" else ("none", "absolute")
        if state_cap.mode not in allowed_caps or (state_cap.mode == "native_relative" and base_rows is None):
            raise ValueError("occurrence cap must use the bank's declared base coordinates")
        keys = self._queries(owner_ids, row_ids)
        if self.bank == "native" and bool((row_ids == 0).any()):
            raise ValueError("native physical padding row zero cannot be written")
        n = len(keys)
        _tensor("occurrence_values", occurrence_values, shape=(n, self.width), dtype=torch.float32, device=self.device)
        _tensor("event_codes", event_codes, shape=(n, self.code_dim), dtype=torch.float32, device=self.device)
        if base_rows is not None:
            if self.bank != "native":
                raise ValueError("base_rows are only valid for native complete targets")
            _tensor("base_rows", base_rows, shape=(n, self.width), dtype=torch.float32, device=self.device)
        if (not isinstance(block_indices, Mapping)
                or any(type(owner) is not int or owner < 0 or type(block) is not int
                       or not 0 <= block <= torch.iinfo(torch.int64).max for owner, block in block_indices.items())
                or not set(owner_ids.tolist()) <= set(block_indices)):
            raise ValueError("block_indices must explicitly cover every written owner")
        if not n:
            return self
        touched, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        positions = self._positions(touched)
        present = positions >= 0
        old_counts = self._gather(self.counts, positions)
        if bool((old_counts == torch.iinfo(torch.int64).max).any()):
            raise OverflowError("retrieval write count would overflow int64")
        counts = old_counts + 1
        blocks = torch.tensor([block_indices[owner] for owner in touched[:, 0].tolist()], device=self.device)
        old_blocks = self._gather(self.occurrence_block_ids, positions)
        last_column = (old_counts > 1).long()
        previous_block = old_blocks.gather(1, last_column[:, None]).squeeze(1)
        if bool((present & (blocks <= previous_block)).any()):
            raise ValueError("each row may be updated only once in a strictly later source block")
        multiplicity = torch.bincount(inverse, minlength=len(touched)).float()
        aggregate = occurrence_values.double() if state_cap.mode != "none" else occurrence_values
        means = aggregate.new_zeros(len(touched), self.width).index_add(0, inverse, aggregate) / multiplicity[:, None]
        bases = torch.zeros_like(means)
        if base_rows is not None:
            first = inverse.new_full((len(touched),), len(inverse)).scatter_reduce(
                0, inverse, torch.arange(len(inverse), device=self.device), reduce="amin", include_self=True)
            bases = base_rows.detach()[first]
            if not torch.equal(base_rows.detach(), bases[inverse]):
                raise ValueError("native base rows must agree for every same-address event")
            means = means - bases
        observer = (None if diagnostics is None else
                    lambda triggered: diagnostics.record_projection(self.bank, "occ", triggered))
        if state_cap.mode != "none":
            means = _clip_state_delta(means.double(), bases, state_cap, projection_observer=observer)
        elif observer is not None:
            observer(torch.zeros(len(touched), dtype=torch.bool, device=self.device))
        mean_codes = event_codes.new_zeros(len(touched), self.code_dim).index_add(0, inverse, event_codes) / multiplicity[:, None]
        old_codes = self._gather(self.codes, positions)
        old_sums = self._gather(self.weight_sums, positions)
        if mode == COMPLETE_ROW_EMA:
            codes = alpha * old_codes + (1. - alpha) * mean_codes
            sums = alpha * old_sums + (1. - alpha)
        else:
            if alpha == 0:
                weight = torch.ones_like(counts, dtype=torch.float64)
            else:
                weight = (1. - alpha) / -torch.expm1(counts.double() * math.log(alpha))
                weight = torch.where(counts == 1, torch.ones_like(weight), weight)
            weight = weight.float().detach()
            codes = (1. - weight[:, None]) * old_codes + weight[:, None] * mean_codes
            sums = (1. - weight) * old_sums + weight
        old_values = self._gather(self.occurrence_values, positions)
        old_occurrence_codes = self._gather(self.occurrence_codes, positions)
        row_index = torch.arange(len(touched), device=self.device)
        previous_values = old_values[row_index, last_column]
        previous_codes = old_occurrence_codes[row_index, last_column]
        values = torch.stack((torch.where(present[:, None], previous_values, means),
                              torch.where(present[:, None], means, torch.zeros_like(means))), 1)
        slots = torch.stack((torch.where(present[:, None], previous_codes, mean_codes),
                             torch.where(present[:, None], mean_codes, torch.zeros_like(mean_codes))), 1)
        ids = torch.stack((torch.where(present, previous_block, blocks),
                           torch.where(present, blocks, torch.full_like(blocks, -1))), 1)
        union, old_at, new_at = merge_sorted_pairs(self.owner_ids, self.row_ids, touched)

        def combine(old, new):
            return old.new_zeros((len(union), *old.shape[1:])).index_copy(0, old_at, old).index_copy(0, new_at, new)

        return RetrievalState(self.bank, union[:, 0], union[:, 1], combine(self.counts, counts),
            combine(self.codes, codes), combine(self.weight_sums, sums), combine(self.occurrence_values, values),
            combine(self.occurrence_codes, slots), combine(self.occurrence_block_ids, ids))

    def candidates(self, owner_ids: Tensor, row_ids: Tensor, mixed_delta_values: Tensor, *, mask: Tensor) -> RetrievalCandidates:
        """Read in query order, with missing/padding addresses forced to zero.

        Mixed deltas are supplied unmasked from the matching ActiveRowBank.
        ``mask`` is a query-order FP32 [queries] tensor; this method applies it
        once to all value candidates and never to codes or the stored history.
        """
        keys = self._queries(owner_ids, row_ids)
        n = len(keys)
        _tensor("mixed_delta_values", mixed_delta_values, shape=(n, self.width), dtype=torch.float32, device=self.device)
        _tensor("mask", mask, shape=(n,), dtype=torch.float32, device=self.device)
        if bool(((mask.detach() < 0) | (mask.detach() > 1)).any()):
            raise ValueError("read masks must lie in [0,1]")
        positions = self._positions(keys)
        hits = positions >= 0
        if bool((mixed_delta_values[~hits].detach() != 0).any()):
            raise ValueError("mixed delta and retrieval address presence disagree")
        counts = self._gather(self.counts, positions)
        public = hits & (counts >= 2)
        values = self._gather(self.occurrence_values, positions)
        codes = self._gather(self.occurrence_codes, positions)
        values = torch.where(public[:, None, None], values, torch.zeros_like(values))
        codes = torch.where(public[:, None, None], codes, torch.zeros_like(codes))
        values = torch.cat((mixed_delta_values[:, None], values), 1)
        current_mask = torch.where(hits, mask, torch.zeros_like(mask))
        values = values * current_mask[:, None, None]
        codes = torch.cat((self._gather(self.codes, positions)[:, None], codes), 1)
        available = torch.stack((torch.ones_like(hits), public, public), 1)
        return RetrievalCandidates(values, codes, hits, available)

    def prune(self, keep: Tensor) -> RetrievalState:
        _tensor("keep", keep, shape=(len(self),), dtype=torch.bool, device=self.device)
        return RetrievalState(self.bank, **{name: getattr(self, name)[keep] for name in _PAYLOAD_FIELDS})

    def prune_to(self, owner_ids: Tensor, row_ids: Tensor) -> RetrievalState:
        """Keep sorted post-budget active keys; unknown/duplicate keys fail."""
        keys = self._queries(owner_ids, row_ids)
        if len(keys) > 1:
            increasing = ((keys[1:, 0] > keys[:-1, 0])
                          | ((keys[1:, 0] == keys[:-1, 0]) & (keys[1:, 1] > keys[:-1, 1])))
            if not bool(increasing.all()):
                raise ValueError("post-prune active keys must be sorted and unique")
        positions = self._positions(keys)
        if bool((positions < 0).any()):
            raise ValueError("post-prune active key has no retrieval state")
        keep = torch.zeros(len(self), dtype=torch.bool, device=self.device)
        keep[positions] = True
        return self.prune(keep)

    def metadata(self) -> dict:
        return {"schema": _SCHEMA, "bank": self.bank, "row_width": self.width, "code_dim": self.code_dim,
                "occurrence_slots": 2, "occurrence_values": "raw_delta_unweighted",
                "first_occurrence": "pending_until_second_write"}

    def reader_payload(self) -> Mapping[str, Tensor]:
        return MappingProxyType({name: getattr(self, name) for name in _PAYLOAD_FIELDS})

    @classmethod
    def from_reader_payload(cls, metadata: dict, payload: Mapping[str, Tensor]) -> RetrievalState:
        if type(metadata) is not dict or set(metadata) != {"schema", "bank", "row_width", "code_dim",
                "occurrence_slots", "occurrence_values", "first_occurrence"}:
            raise ValueError("invalid retrieval metadata schema")
        if (metadata["schema"] != _SCHEMA or type(metadata["occurrence_slots"]) is not int
                or metadata["occurrence_slots"] != 2 or metadata["occurrence_values"] != "raw_delta_unweighted"
                or metadata["first_occurrence"] != "pending_until_second_write"):
            raise ValueError("unsupported retrieval metadata semantics")
        _positive_int("row_width", metadata["row_width"])
        _positive_int("code_dim", metadata["code_dim"])
        if not isinstance(payload, Mapping) or set(payload) != set(_PAYLOAD_FIELDS):
            raise ValueError("retrieval reader payload must contain exactly the flat tensor fields")
        state = cls(metadata["bank"], **dict(payload))
        if (state.width, state.code_dim) != (metadata["row_width"], metadata["code_dim"]):
            raise ValueError("retrieval payload dimensions disagree with metadata")
        return state

    def reader_view(self, payload: Mapping[str, Tensor]) -> RetrievalState:
        view = self.from_reader_payload(self.metadata(), payload)
        for name in _PAYLOAD_FIELDS:
            original, reader = getattr(self, name), getattr(view, name)
            if reader.shape != original.shape or reader.device != original.device:
                raise ValueError("retrieval reader payload shape/device changed")
            if name in _STATIC_FIELDS and not torch.equal(original, reader):
                raise ValueError("retrieval reader static metadata changed")
        return view

    def detach(self) -> RetrievalState:
        """Explicit truncation only; normal updates/reads never call this."""
        return RetrievalState(self.bank, **{name: getattr(self, name).detach() for name in _PAYLOAD_FIELDS})

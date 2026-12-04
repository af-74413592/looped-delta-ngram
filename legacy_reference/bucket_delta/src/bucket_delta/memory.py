"""Functional sparse memory. Neural weights and episode state are separate.

Writes commit once per source block. Different keys that hash to one physical
row use the last-key-wins policy; events for that final key run in text order.
Rows never contain routing slots or a mixed-value fallback.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable

import torch
from torch import Tensor, nn

from .addressing import ExactAddressing, TokenNormalizer
from .budget import solve_write_budget
from .config import MemoryConfig
from .attention import ShortConvState
from .modules import DeltaReader, DeltaWriter


Row = tuple[int, int]
Key = tuple[str, ...]


@dataclass(frozen=True)
class RowState:
    key: Key
    matrix: Tensor
    blocks: int
    cap: float
    frequency: float
    score: Tensor
    mask: Tensor
    occupancy: Tensor
    mean: Tensor
    event_counts: Tensor


@dataclass(frozen=True)
class MemoryState:
    rows: dict[Row, RowState] = field(default_factory=dict)
    write_blocks: int = 0
    events: int = 0
    collision_dropped: int = 0
    collision_replacements: int = 0
    pruned_rows: int = 0

    def detached(self) -> "MemoryState":
        """Explicit truncation for external persistence, never implicit in writes."""
        return replace(self, rows={key: replace(row, matrix=row.matrix.detach(), occupancy=row.occupancy.detach(),
            mean=row.mean.detach(), event_counts=row.event_counts.detach(), score=row.score.detach(), mask=row.mask.detach()) for key, row in self.rows.items()})


@dataclass(frozen=True)
class ReadResult:
    residual: Tensor
    pool_state: Any
    hits: Tensor
    rows: tuple[Row | None, ...]
    diagnostics: dict


@dataclass(frozen=True)
class WriteResult:
    state: MemoryState
    beta: Tensor
    touched_rows: tuple[Row, ...]
    budget: Any
    beta_logits: Tensor | None = None
    keys: Tensor | None = None
    events: tuple = ()
    value_diagnostics: dict | None = None
    beta_mode: str = "fixed"
    beta_configured: tuple[float, ...] | None = (0.5, 0.06)
    targets: Tensor | None = None


class BucketMemory(nn.Module):
    def __init__(self, config: MemoryConfig, normalizer: TokenNormalizer,
                 frequencies, *, source_features: nn.Module | None = None):
        super().__init__()
        self.config = config
        self.addressing = ExactAddressing(normalizer, buckets=config.buckets, orders=config.orders)
        self.frequencies = frequencies
        self.source_features = source_features
        # One isolated stream for the complete trainable memory, independent of
        # backbone construction and without changing the caller's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            self.writer = DeltaWriter(config)
            self.reader = DeltaReader(config)
        self.register_buffer("_empty_matrix", torch.zeros(config.state_shape), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._empty_matrix.device

    def empty(self) -> MemoryState:
        return MemoryState()

    def _frequency(self, key: Key) -> float:
        result = float(self.frequencies.probability(key))
        if not 0 < result <= 1:
            raise ValueError("row frequencies must be in (0, 1]")
        return result

    def write(self, state: MemoryState, token_ids: Iterable[int],
              context_quadruples: Tensor, successors: Tensor, *,
              key_hidden: Tensor) -> WriteResult:
        tokens = tuple(token_ids)
        if context_quadruples.shape != (len(tokens), 4 * self.config.hidden_size):
            raise ValueError("context_quadruples must be [source tokens, 4 * hidden_size]")
        if successors.shape != (len(tokens), self.config.hidden_size):
            raise ValueError("successors must be [source tokens, hidden_size]")
        if key_hidden.shape != (len(tokens), self.config.hidden_size):
            raise ValueError("key_hidden must cover exactly the source body [T,D]")
        if context_quadruples.device != self.device or successors.device != self.device:
            raise ValueError("source features and memory must share a device")
        resolution = self.addressing.resolve_writes(tokens)
        events = resolution.events
        rows = dict(state.rows)
        if not events:
            return WriteResult(replace(state, write_blocks=state.write_blocks + 1),
                self._empty_matrix.new_empty((0, self.config.heads)), (), None,
                None,
                self._empty_matrix.new_empty((0, self.config.heads, self.config.key_dim)), (),
                beta_mode="fixed", beta_configured=self.config.fixed_write_beta,
                targets=self._empty_matrix.new_empty((0, self.config.stored_value_dim)))

        grouped: dict[Row, list[int]] = {}
        for index, event in enumerate(events):
            grouped.setdefault(event.row, []).append(index)
        row_frequencies = {row_id: self._frequency(events[indices[0]].key)
                           for row_id, indices in grouped.items()}
        row_caps = {row_id: min(self.config.cap_max, self.config.cap_frequency_scale / frequency)
                    for row_id, frequency in row_frequencies.items()}
        event_caps = self._empty_matrix.new_tensor([row_caps[event.row] for event in events])
        positions = torch.tensor([event.position for event in events], device=self.device)
        orders = torch.tensor([event.order_index for event in events], device=self.device)
        features, targets, value_diagnostics = self.writer.encode_values(
            context_quadruples[positions], orders, successors[positions],
            caps=event_caps, up=self.reader.up, return_diagnostics=True)
        keys = self.reader.keys(key_hidden)[positions]
        all_beta = [None] * len(events)
        event_scores = [None] * len(events)
        replacements = 0
        current_states: dict[Row, Tensor] = {}
        current_occupancy: dict[Row, Tensor] = {}
        empty_occupancy = self._empty_matrix.new_zeros(
            (self.config.heads, self.config.key_dim, self.config.key_dim), dtype=torch.float32)
        current_means: dict[Row, Tensor] = {}
        current_event_counts: dict[Row, Tensor] = {}
        empty_mean = self._empty_matrix.new_zeros((self.config.heads, self.config.stored_value_dim))
        empty_event_counts = torch.zeros(self.config.heads, device=self.device, dtype=torch.int64)
        counts: dict[Row, int] = {}
        previous_rows: dict[Row, RowState | None] = {}
        for row_id, indices in grouped.items():
            key = events[indices[0]].key
            previous = state.rows.get(row_id)
            matching = previous is not None and previous.key == key
            if previous is not None and not matching:
                replacements += 1
            current_states[row_id] = previous.matrix if matching else self._empty_matrix
            current_occupancy[row_id] = previous.occupancy if matching else empty_occupancy
            current_means[row_id] = previous.mean if matching else empty_mean
            current_event_counts[row_id] = previous.event_counts if matching else empty_event_counts
            counts[row_id] = previous.blocks if matching else 0
            previous_rows[row_id] = previous if matching else None

        # A wave contains at most one event from each physical row. Rows are
        # independent, so batching their kth events preserves each row's exact
        # text order while replacing one gate call per event with one per wave.
        for depth in range(max(len(indices) for indices in grouped.values())):
            wave = [(row_id, indices[depth]) for row_id, indices in grouped.items()
                    if depth < len(indices)]
            indices = torch.tensor([index for _, index in wave], dtype=torch.long,
                                   device=self.device)
            states = torch.stack([current_states[row_id] for row_id, _ in wave])
            occupancy = torch.stack([current_occupancy[row_id] for row_id, _ in wave])
            wave_keys = keys[indices]
            occupancy, rates = self.writer.update_occupancy(occupancy, wave_keys)
            means = torch.stack([current_means[row_id] for row_id, _ in wave])
            event_counts = torch.stack([current_event_counts[row_id] for row_id, _ in wave])
            wave_targets = targets[indices]
            means, event_counts = self.writer.update_mean(means, event_counts, wave_targets, rates)
            block_counts = torch.tensor([counts[row_id] for row_id, _ in wave],
                                        dtype=torch.long, device=self.device)
            updated, beta, score = self.writer.step(states, features[indices],
                wave_keys, wave_targets, block_counts, effective_beta=rates)
            for offset, (row_id, index) in enumerate(wave):
                current_states[row_id] = updated[offset]
                current_occupancy[row_id] = occupancy[offset]
                current_means[row_id] = means[offset]
                current_event_counts[row_id] = event_counts[offset]
                all_beta[index] = beta[offset]
                event_scores[index] = score[offset]

        for row_id, indices in grouped.items():
            key = events[indices[0]].key
            previous = previous_rows[row_id]
            current = current_states[row_id]
            block_score = torch.stack([event_scores[index] for index in indices]).mean()
            score = torch.maximum(previous.score, block_score) if previous is not None else block_score
            frequency = row_frequencies[row_id]
            cap = row_caps[row_id]
            rows[row_id] = RowState(key, current, counts[row_id] + 1, cap, frequency,
                                   score, current.new_ones(()), current_occupancy[row_id],
                                   current_means[row_id], current_event_counts[row_id])

        ordered_rows = sorted(rows)
        scores = torch.stack([rows[row].score for row in ordered_rows])
        # Frequencies are fixed corpus probabilities, not model activations.
        # Keep their Python/FP64 precision so the budget also holds when the
        # persisted row metadata is used to audit the returned FP32 masks.
        frequencies = torch.tensor([rows[row].frequency for row in ordered_rows],
                                   device=self.device, dtype=torch.float64)
        budget = solve_write_budget(scores, frequencies, self.config.budget)
        pruned = 0
        # A zero mask is a physical eviction: all per-key metadata goes with it.
        live = (budget.m.detach() > 0).cpu().tolist()
        for index, row_id in enumerate(ordered_rows):
            if live[index]:
                rows[row_id] = replace(rows[row_id], mask=budget.m[index])
            else:
                del rows[row_id]
                pruned += 1
        updated = MemoryState(rows=rows, write_blocks=state.write_blocks + 1,
            events=state.events + len(events),
            collision_dropped=state.collision_dropped + resolution.dropped_events,
            collision_replacements=state.collision_replacements + replacements,
            pruned_rows=state.pruned_rows + pruned)
        return WriteResult(updated, torch.stack(all_beta), tuple(grouped), budget,
                           None, keys.detach(), tuple(events), value_diagnostics,
                           beta_mode="fixed", beta_configured=self.config.fixed_write_beta,
                           targets=targets.detach())

    def read(self, state: MemoryState, token_ids: Iterable[int], hidden: Tensor, *,
             address_start: int = 0, pool_state=None) -> ReadResult:
        """Read current hidden positions using the full token prefix for keys.

        `hidden` may be only the newest cached-decoding chunk. `address_start`
        excludes source scaffolding from both n-gram keys and query pooling.
        This method is pure and safe to replay under activation checkpointing.
        """
        tokens = tuple(token_ids)
        if hidden.ndim != 2 or hidden.shape[1] != self.config.hidden_size:
            raise ValueError("hidden must be [current tokens, hidden_size]")
        if len(hidden) > len(tokens) or type(address_start) is not int or not 0 <= address_start <= len(tokens):
            raise ValueError("invalid read prefix or address_start")
        if hidden.device != self.device:
            raise ValueError("reader hidden states and memory must share a device")
        if pool_state is not None and not isinstance(pool_state, ShortConvState):
            raise ValueError("read cache must be a ShortConvState")
        row_keys = {row_id: row.key for row_id, row in state.rows.items()}
        current_start = len(tokens) - len(hidden)
        active_start = max(address_start, current_start)
        context_start = max(address_start, active_start - max(self.config.orders) + 1)
        # A cached chunk needs only its own positions and at most max_order-1
        # preceding tokens. Passing start alone would still normalize the full
        # prefix in read_rows, so trim the addressing context as well.
        body_rows = self.addressing.read_rows(tokens[context_start:], row_keys,
                                             start=active_start - context_start)
        skipped = max(0, address_start - current_start)
        selected = (None,) * skipped + tuple(body_rows[active_start - context_start:])
        if skipped < len(hidden):
            directions, gates, new_pool_state = self.reader.query_components(hidden[skipped:], pool_state)
            if skipped:
                directions = torch.cat((directions.new_zeros((skipped, *directions.shape[1:])), directions))
                gates = torch.cat((gates.new_zeros((skipped, self.config.heads)), gates))
        else:
            directions = self._empty_matrix.new_zeros((len(hidden), self.config.heads, self.config.key_dim))
            gates = self._empty_matrix.new_zeros((len(hidden), self.config.heads))
            new_pool_state = pool_state
        if not len(hidden):
            return ReadResult(hidden.new_empty((0, self.config.hidden_size)), new_pool_state,
                              torch.empty(0, dtype=torch.bool, device=hidden.device), (), {})
        matrices = torch.stack([state.rows[row].matrix if row is not None else self._empty_matrix
                                for row in selected])
        empty_mean = matrices.new_zeros((self.config.heads, self.config.stored_value_dim))
        means = torch.stack([state.rows[row].mean if row is not None else empty_mean for row in selected])
        caps = matrices.new_tensor([state.rows[row].cap if row is not None else 1.0 for row in selected])
        masks = torch.stack([state.rows[row].mask if row is not None else matrices.new_zeros(())
                             for row in selected])
        residual, diagnostics = self.reader.read(matrices, directions, caps, masks, means=means, gates=gates)
        hits = torch.tensor([row is not None for row in selected], dtype=torch.bool, device=self.device)
        return ReadResult(residual, new_pool_state, hits, selected, diagnostics)

    def state_statistics(self, state: MemoryState) -> dict:
        with torch.no_grad():
            if state.rows:
                norms = torch.stack([row.matrix[..., :-1, :].norm(dim=(-2, -1)) for row in state.rows.values()])
                norm_mean, norm_max = float(norms.mean()), float(norms.max())
                mass = sum(float(row.mask.double()) * row.frequency for row in state.rows.values())
            else:
                norm_mean = norm_max = mass = 0.0
        return {"active_rows": len(state.rows), "state_elements": len(state.rows) * self.config.state_elements,
                "baseline_elements": len(state.rows) * self.config.heads * self.config.stored_value_dim,
                "event_count_elements": len(state.rows) * self.config.heads,
                "occupancy_elements": len(state.rows) * self.config.heads * self.config.key_dim ** 2,
                "state_frobenius_mean": norm_mean, "state_frobenius_max": norm_max,
                "budget_mass": mass, "write_blocks": state.write_blocks, "events": state.events,
                "collision_dropped": state.collision_dropped,
                "collision_replacements": state.collision_replacements, "pruned_rows": state.pruned_rows}

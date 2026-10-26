"""Differentiable external hash table, writer ownership, and native fixed-hash reads.

Mixin methods add no nn.Module nesting. Parameter registration, random draws,
state-dict names, and every numerical method body match the frozen reference.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import Tensor, nn

from .m1 import M1LoaderMixin
from .retrieval import RetrievalMixin
from .state import MemoryConfig, MemoryState, Row, STAGES
from .writers import RowWriter


class LoopedMemory(M1LoaderMixin, RetrievalMixin, nn.Module):
    def __init__(self, config: MemoryConfig | None = None) -> None:
        super().__init__()
        self.config = config or MemoryConfig()
        c = self.config
        # M1 has an implicit zero base. This buffer uses one row rather than
        # allocating a 2 * 16384 * 1024 tensor; the virtual view below is free.
        self.register_buffer("_zero_row", torch.zeros(c.row_dim))
        self.W1, self.W2, self.W3 = (RowWriter(c) for _ in range(3))
        self.query_net = nn.Linear(c.hidden_size, c.key_dim, bias=False)
        self.key_head_embedding = nn.Embedding(c.num_heads, c.head_dim)
        self.key_net = nn.Sequential(
            nn.Linear(c.row_dim + c.head_dim, c.key_dim), nn.SiLU(),
            nn.Linear(c.key_dim, c.key_dim, bias=False),
        )
        self.memory_gate = nn.Linear(c.hidden_size, 1)
        self.initialization_receipt = None

    @property
    def base_table(self) -> Tensor:
        return self._zero_row.view(1, 1, -1).expand(
            self.config.num_heads, self.config.buckets, -1)

    def empty(self, owner: str) -> MemoryState:
        return MemoryState(owner=owner)

    def _writer(self, stage: str) -> RowWriter:
        if stage not in STAGES:
            raise ValueError(f"unknown stage: {stage}")
        return {"D1": self.W1, "D2": self.W2, "D3": self.W3}[stage]

    def order(self, head: int) -> int:
        if not 0 <= head < self.config.num_heads:
            raise ValueError("head out of range")
        return 2 if head < self.config.num_heads // 2 else 3

    def hash_row(self, token_ids: Iterable[int], head: int) -> int:
        """Fixed integer suffix hash, independent of Python's randomized hash."""
        tokens = list(token_ids)
        order = self.order(head)
        if len(tokens) < order:
            raise ValueError("not enough tokens for this head's ngram")
        value = 0
        for token in tokens[-order:]:
            value = (value * 1000003 + int(token) + 1) % 2147483647
        return value % self.config.buckets

    def events_for(self, token_ids: Iterable[int]) -> list[tuple[int, int, int]]:
        tokens = list(token_ids)
        return [
            (position, head, self.hash_row(tokens[max(0, position - 2):position + 1], head))
            for position in range(len(tokens))
            for head in range(self.config.num_heads)
            if position + 1 >= self.order(head)
        ]

    def _validate_row(self, row: Row) -> None:
        if not (0 <= row[0] < self.config.num_heads and 0 <= row[1] < self.config.buckets):
            raise ValueError(f"physical row out of range: {row}")

    def _apply_rows(
        self, state: MemoryState, stage: str, rows: list[Row],
        hidden: Tensor, observed: Tensor, gate: Tensor | float | None,
        active: bool,
        feature_triples: Tensor | None = None,
    ) -> None:
        """Mutate only an already-forked state; rows in this batch are distinct."""
        if len(rows) != len(set(rows)):
            raise ValueError("one batch must have distinct rows; collisions must be sequential")
        for row in rows:
            self._validate_row(row)
        if (not active and self.config.retrieval_space == "registered"
                and any(row not in state.delta for row in rows)):
            raise ValueError("an inactive gated write cannot register new rows")
        device = self.base_table.device
        heads = torch.tensor([row[0] for row in rows], device=device, dtype=torch.long)
        base = self._zero_row.expand(len(rows), -1)
        old = torch.stack([
            state.delta.get(row, torch.zeros_like(base[index]))
            for index, row in enumerate(rows)
        ])
        counts = torch.tensor([state.counts.get(row, 0) for row in rows],
                              device=device, dtype=base.dtype)
        proposal, beta = self._writer(stage)(hidden, observed, heads, base, old, counts,
                                            feature_triples=feature_triples)
        if gate is not None:
            if stage != "D2":
                raise ValueError("outer recall gate is only valid for D2")
            # Keep the graph when the ST gate is forward-zero. Apply it outside
            # the whole capped proposal so zero is exactly an identity update.
            proposal = old + gate * (proposal - old)
        for index, row in enumerate(rows):
            state.delta[row] = proposal[index]
            if active:
                state.counts[row] = state.counts.get(row, 0) + 1
        if active:
            state.events[stage] += len(rows)
            state.beta_values[stage].append(beta.detach())

    def _apply_block_mean(
        self, state: MemoryState, stage: str, events: list[tuple[int, int, int]],
        hidden: Tensor, observed: Tensor, triples: Tensor,
        gate: Tensor | float | None, active: bool,
    ) -> None:
        """Historical M1 block update, evaluated on a single old snapshot."""
        if not events:
            return
        event_rows = [(head, row) for _, head, row in events]
        touched = sorted(set(event_rows))
        if (not active and self.config.retrieval_space == "registered"
                and any(row not in state.delta for row in touched)):
            raise ValueError("an inactive gated write cannot register new rows")
        device = self._zero_row.device
        positions = torch.tensor([position for position, _, _ in events], device=device)
        heads = torch.tensor([head for _, head, _ in events], device=device)
        mapping = {row: index for index, row in enumerate(touched)}
        inverse = torch.tensor([mapping[row] for row in event_rows], device=device)
        old = torch.stack([state.delta.get(row, self._zero_row) for row in touched])
        counts = torch.tensor([state.counts.get(row, 0) for row in touched],
                              device=device, dtype=old.dtype)
        targets, beta = self._writer(stage).event_outputs(
            hidden[positions], observed[positions], heads,
            torch.zeros_like(old[inverse]), old[inverse], counts[inverse],
            feature_triples=triples[positions],
        )
        # Keep the historical beta*(target-old) arithmetic, without subtracting
        # old back out of a rounded proposal.
        changes = beta[:, None] * (targets - old[inverse])
        summed = torch.zeros_like(old).index_add(0, inverse, changes)
        multiplicity = torch.bincount(inverse, minlength=len(touched)).to(old.dtype)
        updated = old + summed / multiplicity[:, None]
        if self.config.delta_cap is not None:
            updated = updated * (self.config.delta_cap / updated.norm(dim=-1, keepdim=True)
                                 .clamp_min(1e-12)).clamp(max=1.0)
        if gate is not None:
            if stage != "D2":
                raise ValueError("outer recall gate is only valid for D2")
            updated = old + gate * (updated - old)
        for index, row in enumerate(touched):
            state.delta[row] = updated[index]
            if active:
                state.counts[row] = state.counts.get(row, 0) + 1
        if active:
            state.events[stage] += len(events)
            state.beta_values[stage].append(beta.detach())

    def write(
        self, state: MemoryState, stage: str, token_ids: Iterable[int],
        hidden: Tensor, observed_embeddings: Tensor,
        gate: Tensor | float | None = None, active: bool = True,
    ) -> MemoryState:
        """Commit one complete body, with no cross-body ngram construction.

        Default legacy_mean retains M1's common old block snapshot, mean of
        repeated-row changes, and once-per-block counts. The explicitly named
        sequential variant changes those rules. D2 normally uses write_row.
        """
        self._writer(stage)
        tokens = list(token_ids)
        expected = (len(tokens), self.config.hidden_size)
        if tuple(hidden.shape) != expected or tuple(observed_embeddings.shape) != expected:
            raise ValueError(f"writer features must both have shape {expected}")
        if gate is not None and stage != "D2":
            raise ValueError("outer recall gate is only valid for D2")
        result = state.fork()
        if not active and gate is None:
            return result
        events = self.events_for(tokens)
        triples = self._writer(stage).block_features(hidden)
        if self.config.update_mode == "legacy_mean":
            self._apply_block_mean(result, stage, events, hidden, observed_embeddings,
                                   triples, gate, active)
            if active:
                result.commits[stage] += 1
            return result
        cursor = 0
        while cursor < len(events):
            position = events[cursor][0]
            rows = []
            while cursor < len(events) and events[cursor][0] == position:
                _, head, index = events[cursor]
                rows.append((head, index))
                cursor += 1
            n = len(rows)
            self._apply_rows(
                result, stage, rows, hidden[position].expand(n, -1),
                observed_embeddings[position].expand(n, -1), gate, active,
                feature_triples=triples[position].expand(n, -1),
            )
        if active:
            result.commits[stage] += 1
        return result

    def write_row(
        self, state: MemoryState, stage: str, row: Row, hidden: Tensor,
        observed_embedding: Tensor, gate: Tensor | float | None = None,
        active: bool = True,
    ) -> MemoryState:
        """One D2 commit to the top-weighted retrieved row, not eight commits."""
        self._writer(stage)
        if tuple(hidden.shape) != (self.config.hidden_size,) or tuple(observed_embedding.shape) != (self.config.hidden_size,):
            raise ValueError("write_row expects two hidden_size feature vectors")
        result = state.fork()
        if not active and gate is None:
            return result
        self._apply_rows(result, stage, [row], hidden.unsqueeze(0),
                         observed_embedding.unsqueeze(0), gate, active)
        if active:
            result.commits[stage] += 1
        return result

    def native(self, state: MemoryState, token_ids: Iterable[int], start: int = 0) -> Tensor:
        """External per-token fixed-hash features; this does not claim native PLE.

        Pass the complete already-observed body and start at its new suffix for
        incremental decoding. Hashing can then include earlier body tokens.
        """
        tokens = list(token_ids)
        if not 0 <= start <= len(tokens):
            raise ValueError("start must fall within the provided token sequence")
        if start == len(tokens):
            return self.base_table.new_empty((0, self.config.num_heads * self.config.row_dim))
        zero = self.base_table.new_zeros(self.config.row_dim)
        positions = []
        for position in range(start, len(tokens)):
            slots = []
            for head in range(self.config.num_heads):
                if position + 1 < self.order(head):
                    slots.append(zero)
                else:
                    row = self.hash_row(tokens[max(0, position - 2):position + 1], head)
                    slots.append(state.delta.get((head, row), zero))
            positions.append(torch.cat(slots))
        return torch.stack(positions)

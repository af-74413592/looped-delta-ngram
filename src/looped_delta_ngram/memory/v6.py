"""V6 random four-slot writer with unchanged V4 verified-key read/write rules."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
from torch import Tensor, nn

from .v4 import V4Config, V4Memory, V4State, KeyFrequency, TokenNormalizer, smooth_target_cap


@dataclass(frozen=True)
class V6Config(V4Config):
    hidden_size: int = 4096
    row_dim: int = 4096
    seed: int = 17

    def __post_init__(self):
        super().__post_init__()
        if self.row_dim != self.hidden_size:
            raise ValueError("V6 row_dim must equal the frozen backbone hidden_size")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("writer seed must be a nonnegative integer")


class BidirectionalRowWriter(nn.Module):
    """The M1 MLP widths, with a fourth detached-H feature slot and random weights.

No checkpoint is migrated.  All three order embeddings are initialized using
the same distribution.  The unused historical pool_score remains frozen.
"""
    def __init__(self, config: V6Config):
        super().__init__()
        self.config = config
        self.pool_score = nn.Linear(config.hidden_size, 1, bias=False)
        self.head_embedding = nn.Embedding(config.num_heads, config.head_dim)
        feature_size = 4 * config.hidden_size + config.head_dim
        self.target_head = nn.Sequential(
            nn.Linear(feature_size, config.writer_width), nn.SiLU(),
            nn.Linear(config.writer_width, config.row_dim))
        self.gate_head = nn.Sequential(
            nn.Linear(feature_size + 2 * config.row_dim + 1, config.writer_width),
            nn.SiLU(), nn.Linear(config.writer_width, 1))
        nn.init.zeros_(self.pool_score.weight)
        self.pool_score.requires_grad_(False)
        nn.init.normal_(self.head_embedding.weight, std=0.02)
        nn.init.normal_(self.target_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.target_head[-1].bias)
        nn.init.normal_(self.gate_head[-1].weight, std=1e-3)
        nn.init.constant_(self.gate_head[-1].bias, math.log(0.05 / 0.95))

    @property
    def target_net(self):
        return self.target_head

    @property
    def gate_net(self):
        return self.gate_head

    def block_features(self, hidden):
        raise ValueError("V6 requires explicit bidirectional feature_quadruples from captured attention")


class V6Memory(V4Memory):
    def __init__(self, config: V6Config, normalizer: TokenNormalizer,
                 frequencies: KeyFrequency | None = None):
        nn.Module.__init__(self)
        if not isinstance(config, V6Config):
            raise TypeError("V6Memory requires V6Config")
        if config.idf_enabled and frequencies is None:
            raise ValueError("IDF-enabled caps require normalized-key document frequencies")
        if (frequencies is not None and frequencies.vocabulary_sha256 is not None
                and frequencies.vocabulary_sha256 != normalizer.vocabulary_fingerprint()):
            raise ValueError("frequency tokenizer vocabulary differs from the runtime")
        self.config, self.normalizer, self.frequencies = config, normalizer, frequencies
        self.register_buffer("_zero_row", torch.zeros(config.row_dim))
        # Isolate initialization from model-loading RNG and from the other arm.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config.seed)
            self.W1 = BidirectionalRowWriter(config)
        self.initialization_receipt = {
            "schema": "v6_random_bidirectional_writer_v1", "seed": config.seed,
            "orders": [1, 2, 3], "feature_slots": 4, "M1_migrated": False,
            "gate_bias": math.log(0.05 / 0.95), "base_table": "implicit_zero",
            "target_cap_before_gate": True, "pool_score_active": False,
        }

    @classmethod
    def from_m1(cls, *args, **kwargs):
        raise ValueError("V6 uses identical random writer initialization, not M1 migration")

    def migrate_m1_writer(self, *args, **kwargs):
        raise ValueError("V6 uses identical random writer initialization, not M1 migration")

    def write(self, state: V4State, stage: str, token_ids: Iterable[int],
              hidden: Tensor, observed_embeddings: Tensor, *,
              feature_quadruples: Tensor | None = None) -> V4State:
        if stage != "D1":
            raise ValueError("V6 source memory implements D1 writes only")
        if not isinstance(state, V4State):
            raise TypeError("V6 writes require a V4State with verified row keys")
        tokens = list(token_ids)
        expected = (len(tokens), self.config.hidden_size)
        if tuple(hidden.shape) != expected or tuple(observed_embeddings.shape) != expected:
            raise ValueError(f"writer features must have shape {expected}")
        if (feature_quadruples is None or
                tuple(feature_quadruples.shape) != (len(tokens), 4 * self.config.hidden_size)):
            raise ValueError("feature_quadruples must have shape [tokens, 4 * hidden_size]")
        result = state.fork()
        all_events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in all_events}
        events = [event for event in all_events if event[3] == winners[(event[1], event[2])]]
        result.collision_dropped_events += len(all_events) - len(events)
        result.commits["D1"] += 1
        if not events:
            return result
        rows = sorted(winners)
        mapping = {row: i for i, row in enumerate(rows)}
        device = self._zero_row.device
        inverse = torch.tensor([mapping[(h, b)] for _, h, b, _ in events], device=device)
        positions = torch.tensor([p for p, _, _, _ in events], device=device)
        heads = torch.tensor([h for _, h, _, _ in events], device=device)
        same = [state.row_keys.get(row) == winners[row] for row in rows]
        old = torch.stack([state.delta.get(row, self._zero_row) if keep else self._zero_row
                           for row, keep in zip(rows, same)])
        counts = old.new_tensor([state.counts.get(row, 0) if keep else 0
                                 for row, keep in zip(rows, same)])
        caps_by_row = [self.cap_for_key(winners[row]) for row in rows]
        caps = old.new_tensor(caps_by_row)[inverse]
        dtype = self.W1.head_embedding.weight.dtype
        features = torch.cat((feature_quadruples[positions].to(dtype), self.W1.head_embedding(heads)), -1)
        raw_target = self.W1.target_head(features).float()
        target = smooth_target_cap(raw_target, caps)
        beta = self.W1.gate_head(torch.cat((features, old[inverse].to(dtype),
                    (target - old[inverse]).to(dtype), counts[inverse].to(dtype).log1p()[:, None]), -1))
        beta = beta.sigmoid().float().squeeze(-1)
        changes = beta[:, None] * (target - old[inverse])
        sums = torch.zeros_like(old).index_add(0, inverse, changes)
        multiplicity = torch.bincount(inverse, minlength=len(rows)).to(old.dtype)
        updated = old + sums / multiplicity[:, None]
        for i, row in enumerate(rows):
            if row in state.row_keys and not same[i]:
                result.collision_replacements += 1
            result.delta[row] = updated[i]
            result.row_keys[row] = winners[row]
            result.row_caps[row] = caps_by_row[i]
            result.counts[row] = (state.counts.get(row, 0) if same[i] else 0) + 1
        result.events["D1"] += len(events)
        result.beta_values["D1"].append(beta.detach())
        result.cap_observations.append((raw_target.detach().norm(dim=-1), caps.detach()))
        return result

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import hashlib, json, math
import torch
from torch import Tensor, nn
from ...common.addressing import TokenNormalizer
from ...common.budget import solve_write_budget

Key = tuple[str, ...]
Row = tuple[int, int]

@dataclass(frozen=True)
class MeanSlotConfig:
    hidden_size: int = 4096
    row_dim: int = 4096
    buckets: int = 16384
    writer_width: int = 128
    head_dim: int = 32
    right_window: int = 4
    c_max: float = 11.764791488647461
    epsilon: float = 0.11764791488647461
    idf_enabled: bool = True
    num_heads: int = field(default=3, init=False)
    seed: int = 17
    def __post_init__(self):
        if self.row_dim != self.hidden_size:
            raise ValueError('row width must equal the frozen hidden width')
        if any(getattr(self,k)<=0 for k in ('hidden_size','row_dim','buckets','writer_width','head_dim','c_max','epsilon')):
            raise ValueError('dimensions and cap parameters must be positive')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')

@dataclass
class MeanSlotState:
    owner: str = 'content_only'
    delta: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    commits: dict = field(default_factory=lambda: dict(D1=0,D2=0,D3=0))
    events: dict = field(default_factory=lambda: dict(D1=0,D2=0,D3=0))
    beta_values: dict = field(default_factory=lambda: dict(D1=[],D2=[],D3=[]))
    row_keys: dict = field(default_factory=dict)
    row_caps: dict = field(default_factory=dict)
    collision_replacements: int = 0
    collision_dropped_events: int = 0
    cap_observations: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    masks: dict = field(default_factory=dict)
    last_budget: dict = field(default_factory=dict)
    expert_index: object = None
    def fork(self):
        return MeanSlotState(owner=self.owner, delta=dict(self.delta), counts=dict(self.counts),
            commits=dict(self.commits),events=dict(self.events),beta_values={k:list(v) for k,v in self.beta_values.items()},
            row_keys=dict(self.row_keys),row_caps=dict(self.row_caps),collision_replacements=self.collision_replacements,
            collision_dropped_events=self.collision_dropped_events,cap_observations=list(self.cap_observations),
            scores=dict(self.scores),masks=dict(self.masks),last_budget=dict(self.last_budget),expert_index=self.expert_index)
    def detach(self):
        result=self.fork()
        for name in ('delta','scores','masks'):
            setattr(result,name,{k:v.detach() for k,v in getattr(self,name).items()})
        return result
    def metadata(self):
        return dict(owner=self.owner,registered_rows=len(self.delta),commits=dict(self.commits),events=dict(self.events),
                    collision_replacements=self.collision_replacements,collision_dropped_events=self.collision_dropped_events,
                    budget=dict(self.last_budget))

class RowWriter(nn.Module):
    """Four calibrated features and the order embedding feed the target and score heads.

All three order embeddings share the same initialization distribution.
"""
    def __init__(self, config: MeanSlotConfig):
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


def smooth_target_cap(target: Tensor, caps: Tensor) -> Tensor:
    """C*tanh(||x||/C)*x/||x||, with identity derivative at the origin."""
    values = target.float()
    caps = caps.to(device=values.device, dtype=values.dtype).reshape(-1, 1)
    norms = values.norm(dim=-1, keepdim=True)
    scale = caps * torch.tanh(norms / caps) / norms.clamp_min(torch.finfo(values.dtype).tiny)
    return values * torch.where(norms > 0, scale, torch.ones_like(scale))
class MeanSlotMemory(nn.Module):
    budget = 10.
    def __init__(self, config, normalizer, frequencies=None, *, pool=None):
        super().__init__()
        if config.idf_enabled and frequencies is None:
            raise ValueError('frequency-capped writes require normalized-key priors')
        self.config,self.normalizer,self.frequencies=config,normalizer,frequencies
        self.register_buffer('_zero_row',torch.zeros(config.row_dim))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config.seed)
            self.W1=RowWriter(config)
        if pool is not None:
            self.W1.add_module('excess_pool',pool)
        with torch.random.fork_rng(devices=[]):
            projection=nn.Linear(config.hidden_size,config.writer_width,bias=False)
            nn.init.zeros_(projection.weight)
        self.W1.add_module('next_token_projection',projection)
        self.write_observer=None

    def hash_key(self, key: Key) -> int:
        packed = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(packed, digest_size=8).digest(), "little") % self.config.buckets

    def cap_for_key(self, key: Key) -> float:
        if not self.config.idf_enabled:
            return self.config.c_max
        return min(self.config.c_max, self.config.epsilon / self.frequencies.probability(key))

    def events_for(self, token_ids: Iterable[int]) -> list[tuple[int, int, int, Key]]:
        pieces = self.normalizer(token_ids)
        return [(pos, order - 1, self.hash_key(pieces[pos + 1 - order:pos + 1]),
                 pieces[pos + 1 - order:pos + 1])
                for pos in range(len(pieces)) for order in (1, 2, 3) if pos + 1 >= order]

    def write_block(self, state: MeanSlotState, token_ids: Iterable[int], hidden: Tensor,
                    observed_embeddings: Tensor, **kwargs) -> MeanSlotState:
        return self.write(state, "D1", token_ids, hidden, observed_embeddings, **kwargs)

    def read_trace(self, state: MeanSlotState, token_ids: Iterable[int], start: int = 0,
                   allowed_orders: Iterable[int] = (1, 2, 3)) -> list[dict]:
        pieces = self.normalizer(token_ids)
        if not 0 <= start <= len(pieces):
            raise ValueError("start must fall within the token sequence")
        orders = sorted(set(allowed_orders), reverse=True)
        if any(order not in (1, 2, 3) for order in orders):
            raise ValueError("read orders must be a subset of 1,2,3")
        traces = []
        for pos in range(start, len(pieces)):
            item = {"position": pos, "order": 0, "row": None, "key": None,
                    "collision_rejections": 0}
            for order in orders:
                if pos + 1 < order:
                    continue
                key = pieces[pos + 1 - order:pos + 1]
                row = (order - 1, self.hash_key(key))
                if row not in state.delta:
                    continue
                if state.row_keys.get(row) != key:
                    item["collision_rejections"] += 1
                    continue
                item.update(order=order, row=row, key=key)
                break
            traces.append(item)
        return traces
    def empty(self, owner="content_only"):
        return MeanSlotState(owner=owner)

    def write(self, state, stage, token_ids, hidden, observed_embeddings, *, feature_quadruples=None):
        if stage != "D1" or not isinstance(state, MeanSlotState):
            raise ValueError("mean_slot clean requires a source write into its own state")
        tokens = list(token_ids)
        shape = (len(tokens), self.config.hidden_size)
        if hidden.shape != shape or observed_embeddings.shape != shape:
            raise ValueError("hidden and frozen input embeddings must align with the source block")
        if feature_quadruples is None or feature_quadruples.shape != (len(tokens), 4 * self.config.hidden_size):
            raise ValueError("mean_slot clean requires calibrated bidirectional source features")
        result = state.fork()
        result.commits["D1"] += 1
        all_events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in all_events}
        events = [event for event in all_events if winners[(event[1], event[2])] == event[3]]
        if events:
            result.collision_dropped_events += len(all_events) - len(events)
            result.events["D1"] += len(events)
            self._write_rows(result, winners, events, observed_embeddings, feature_quadruples)
        return self._budget(result)

    def _write_rows(self, result, winners, events, embeddings, features):
        rows = sorted(winners)
        lookup = {row: i for i, row in enumerate(rows)}
        device = self._zero_row.device
        inverse = torch.tensor([lookup[(h, b)] for _, h, b, _ in events], device=device)
        positions = torch.tensor([p for p, _, _, _ in events], device=device)
        heads = torch.tensor([h for _, h, _, _ in events], device=device)
        same = [result.row_keys.get(row) == winners[row] for row in rows]
        previous = torch.stack([result.delta[row] if keep else self._zero_row for row, keep in zip(rows, same)])
        counts = [result.counts[row] if keep else 0 for row, keep in zip(rows, same)]
        pre_counts = previous.new_tensor(counts)
        limits = [self.cap_for_key(winners[row]) for row in rows]
        caps = previous.new_tensor(limits)[inverse]
        writer = self.W1
        dtype = writer.head_embedding.weight.dtype
        source = torch.cat((features[positions].to(dtype), writer.head_embedding(heads)), dim=-1)
        # Project each source successor once; all orders at a position share it.
        frozen = embeddings.detach()
        successors = torch.cat((frozen[1:], torch.zeros_like(frozen[:1])), dim=0)
        hidden = writer.target_head[0](source) + writer.next_token_projection(successors.to(dtype))[positions]
        raw = writer.target_head[2](writer.target_head[1](hidden)).float()
        target = smooth_target_cap(raw, caps)
        if self.write_observer is not None:
            self.write_observer(rows, inverse, target)
        old = previous[inverse].detach()
        score_input = torch.cat((source, old.to(dtype), (target - old).to(dtype),
                                 pre_counts[inverse, None].log1p().to(dtype)), dim=-1)
        scores = writer.gate_head(score_input).float().squeeze(-1)
        multiplicity = torch.bincount(inverse, minlength=len(rows))
        block_mean = torch.zeros_like(previous).index_add(0, inverse, target) / multiplicity[:, None]
        block_score = torch.zeros_like(pre_counts).index_add(0, inverse, scores) / multiplicity
        weight = (pre_counts + 1).reciprocal()
        updated = (1. - weight[:, None]) * previous + weight[:, None] * block_mean
        zero_score = block_score.new_zeros(())
        previous_score = torch.stack([result.scores[row] if keep else zero_score
                                      for row, keep in zip(rows, same)])
        updated_score = (1. - weight) * previous_score + weight * block_score
        for i, row in enumerate(rows):
            result.collision_replacements += int(row in result.row_keys and not same[i])
            result.delta[row] = updated[i].clone()
            result.counts[row] = counts[i] + 1
            result.row_keys[row] = winners[row]
            result.row_caps[row] = limits[i]
            result.scores[row] = updated_score[i].clone()
        result.beta_values["D1"].append(weight.detach())
        result.cap_observations.append((raw.detach().norm(dim=-1), caps.detach()))

    def _budget(self, state):
        rows = sorted(state.delta)
        if not rows:
            state.last_budget = {"rows_before": 0, "rows_after": 0, "weighted_sum": 0.}
            return state
        scores = torch.stack([state.scores[row] for row in rows])
        probabilities = torch.tensor([self.frequencies.probability(state.row_keys[row]) for row in rows],
                                     device=scores.device, dtype=torch.float64)
        result = solve_write_budget(scores, probabilities, budget=self.budget)
        keep = (result.m.detach() > 0).tolist()
        state.last_budget = {"rows_before": len(rows), "rows_after": sum(keep),
                             "weighted_sum": float(result.weighted_sum.detach()), "bound": result.bound}
        for i, row in enumerate(rows):
            if keep[i]:
                state.masks[row] = result.m[i].clone()
            else:
                for mapping in (state.delta, state.row_keys, state.counts, state.row_caps, state.scores, state.masks):
                    mapping.pop(row, None)
        return state

    def read(self, state, token_ids, start=0, allowed_orders=(1, 2, 3)):
        trace = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        if not trace:
            return self._zero_row.new_empty((0, self.config.row_dim))
        return torch.stack([self._zero_row if item["row"] is None else
                            state.delta[item["row"]] * state.masks[item["row"]] for item in trace])
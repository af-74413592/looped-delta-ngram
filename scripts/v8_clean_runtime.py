"""8B V8 clean: one budget-masked full-width residual per verified key."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from looped_delta_ngram.memory.v4 import V4State, smooth_target_cap
from looped_delta_ngram.memory.v6 import V6Memory
from train_v4_e01 import core_writer_hash, tensor_hash
from v6_runtime import V6Runner
from v7_budget import SCHEMA as BUDGET_SCHEMA, solve_write_budget
from v7_runtime import _build_v6_with_full_frequency, full_frequency_contract, load_full_frequency, state_fingerprint
from v7_text_contract import render_question, text_contract, tokenize_source_blocks


RUNTIME_SCHEMA = "v8_clean_8b_single_row_runtime_v1"
INITIALIZATION_SCHEMA = "v8_clean_8b_fresh_writer_v1"


def protocol_contract():
    return {"schema": RUNTIME_SCHEMA, "seed": 17,
        "orders": [1, 2, 3], "buckets_per_order": 16384,
        "row_dim": 4096, "writer_width": 128, "budget": 10., "write_budget_schema": BUDGET_SCHEMA,
        "address": "verified normalized key; last key at each physical row wins within the block",
        "successor": "frozen next input embedding within this block; zero at block end",
        "target": "smooth-capped full-width target, then mean over surviving events per row and block",
        "write": "arithmetic mean of block targets in current key lifetime; weight 1/n including first write",
        "score": "arithmetic mean of per-block mean event scores within the key lifetime; "
                 "weight 1/n (first write 1); score head inputs use the detached old row",
        "prune": "zero mask removes row, key, count, cap, score and mask together",
        "read": "longest exact key; m * raw residual in source, QA and continuation",
        "injection": "add before decoder layers[1]", "loss": "full target-token cross entropy",
        "empty_source_cache": "lossless hidden states and input embeddings; FP32 summed attention",
        "text": text_contract()}


@dataclass
class V8CleanState(V4State):
    scores: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    masks: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    last_budget: dict = field(default_factory=dict)

    def fork(self):
        return V8CleanState(**vars(super().fork()), scores=dict(self.scores), masks=dict(self.masks),
                            last_budget=dict(self.last_budget))

    def detach(self):
        result = super().detach()
        result.scores = {row: score.detach() for row, score in self.scores.items()}
        result.masks = {row: mask.detach() for row, mask in self.masks.items()}
        return result


class V8CleanMemory(V6Memory):
    budget = 10.

    def empty(self, owner="content_only"):
        return V8CleanState(owner=owner)

    def write(self, state, stage, token_ids, hidden, observed_embeddings, *, feature_quadruples=None):
        if stage != "D1" or not isinstance(state, V8CleanState):
            raise ValueError("V8 clean requires a source write into its own state")
        tokens = list(token_ids)
        shape = (len(tokens), self.config.hidden_size)
        if hidden.shape != shape or observed_embeddings.shape != shape:
            raise ValueError("hidden and frozen input embeddings must align with the source block")
        if feature_quadruples is None or feature_quadruples.shape != (len(tokens), 4 * self.config.hidden_size):
            raise ValueError("V8 clean requires calibrated bidirectional source features")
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


class V8CleanRunner(V6Runner):
    readout_mode = "v8_clean"
    readout_condition = "normal"

    def encode(self, body_ids, state):
        calls = self.encoder_calls
        hidden, embeddings = super().encode(body_ids, state)
        if not self.cache_sources or state.delta or self.encoder_calls == calls:
            return hidden, embeddings
        # The inherited encoder puts a newly encoded empty-memory source at
        # the LRU tail. Its BF16 cache is lossless for native BF16 outputs.
        # A wider output needs its original bits so eviction or resume cannot
        # change the next write. Keep the independently captured FP32 attention.
        key = next(reversed(self.sources))
        cached_hidden, cached_embeddings, attention = self.sources[key]
        def exact(original, compact):
            if torch.equal(original, original.bfloat16().to(original.dtype)):
                return compact
            return original.to(device="cpu", copy=True)
        self.sources[key] = (exact(hidden, cached_hidden), exact(embeddings, cached_embeddings), attention)
        return hidden, embeddings

    def set_readout_condition(self, condition):
        if condition != "normal":
            raise ValueError("V8 clean training and generation use the exact main row")

    def source_blocks(self, world):
        return tokenize_source_blocks(self.pilot.tokenizer, world["blocks"], max_block_tokens=self.max_block_tokens)

    def target_encoding(self, question):
        return super().target_encoding(render_question(question, arm=self.readout_arm))

    def question_loss(self, state, question, *, action_supervised=True):
        return super().question_loss(state, render_question(question, arm=self.readout_arm),
                                     action_supervised=action_supervised)

    @torch.no_grad()
    def generate_question(self, state, question, limit=256):
        before = state_fingerprint(state)
        result = super().generate_question(state, question, limit=limit)
        if state_fingerprint(state) != before:
            raise RuntimeError("generation changed the historical V8 clean state")
        return result

    def write_world(self, world):
        state = super().write_world(world)
        self.last_write_diagnostics = {"world_id": world.get("id"), "family": world.get("family", world.get("kind")),
            "difficulty": world.get("difficulty"), "active_rows": len(state.delta), "commits": state.commits["D1"],
            "budget": dict(state.last_budget), "collision_replacements": state.collision_replacements,
            "collision_dropped_events": state.collision_dropped_events}
        return state


def attach_v8_clean(runner, *, seed=17):
    """Bind a fresh ordinary V6 writer and its native ungated residual path."""
    if type(runner) is not V6Runner or type(runner.memory) is not V6Memory:
        raise TypeError("V8 clean requires a fresh V6 runner and memory")
    config = runner.memory.config
    if seed != 17 or config.seed != 17 or runner.memory.frequencies is None:
        raise ValueError("V8 clean requires seed 17 and frozen full-key frequencies")
    writer = runner.writer
    if hasattr(writer, "readout_gate") or hasattr(writer, "next_token_projection"):
        raise ValueError("V8 clean must start with the original fresh writer")
    first = writer.target_head[0].weight
    with torch.random.fork_rng(devices=[]):
        projection = nn.Linear(config.hidden_size, config.writer_width, bias=False, device="cpu", dtype=first.dtype)
        nn.init.zeros_(projection.weight)
    writer.add_module("next_token_projection", projection.to(first.device))
    runner.memory.__class__ = V8CleanMemory
    runner.memory.initialization_receipt = {"schema": INITIALIZATION_SCHEMA, "seed": seed,
        "initial_writer_sha256": tensor_hash(writer.state_dict().items()), "fresh": True,
        "next_projection_shape": list(projection.weight.shape), "next_projection_init": "zero"}
    runner.__class__ = V8CleanRunner
    runner.sources.clear()
    runner.last_write_diagnostics = None
    return runner


def build_runner(config):
    if config.get("seed", 17) != 17:
        raise ValueError("V8 clean requires the common seed 17")
    frequencies = load_full_frequency(config["frequencies"])
    runner, base_contract = _build_v6_with_full_frequency(config)
    try:
        if runner.memory.frequencies is not frequencies:
            raise RuntimeError("the clean writer must retain the verified frequency table")
        attach_v8_clean(runner)
        return runner, {**base_contract, "schema": RUNTIME_SCHEMA, "v8_clean": protocol_contract(),
            "initial_core_writer_sha256": core_writer_hash(runner.writer),
            "v8_clean_initialization": runner.memory.initialization_receipt,
            "v7_frequency": full_frequency_contract(frequencies)}
    except BaseException:
        runner.close()
        raise

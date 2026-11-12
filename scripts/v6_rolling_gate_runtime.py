"""Local experimental V6 reader with one mixed row and bounded recent slots.

Slots contain actual block-update additions, not empty-table counterfactuals.
Writing/encoding always reads the ordinary mixed row. Only post-write reads
route among the mixed row and at most K occurrence slots, then apply a scalar
opening. This module does not deploy, launch or schedule an experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from looped_delta_ngram.memory.v4 import smooth_target_cap
from looped_delta_ngram.memory.v6 import V6Memory
from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
from v6_runtime import V6Runner
from v6_single_gate_runtime import (GatedResidual, SingleGateMemory, SingleGatePilot,
                                    SingleGateRunner, SingleGateState, SingleReadoutGate)


def validate_routing_config(slots, temperature, initial_bias_gap):
    """Validate before any model load; the runtime scores and biases are FP32."""
    if type(slots) is not int or not 1 <= slots <= 16:
        raise ValueError("occurrence-slot count must be an integer from 1 through 16")
    fp32 = torch.finfo(torch.float32)
    if not math.isfinite(temperature) or not fp32.tiny <= temperature <= fp32.max:
        raise ValueError("routing temperature must be positive, normal and finite in FP32")
    if (not math.isfinite(initial_bias_gap) or not 2 < initial_bias_gap <= fp32.max
            or float(torch.tensor(initial_bias_gap, dtype=torch.float32, device="cpu")) <= 2):
        raise ValueError("initial bias gap must be finite in FP32 and remain above 2 after rounding")


class RollingReadoutGate(SingleReadoutGate):
    def __init__(self, feature_dim, hidden_size, *, code_dim=64, slots=3, seed=17,
                 temperature=1., initial_bias_gap=3.):
        validate_routing_config(slots, temperature, initial_bias_gap)
        super().__init__(feature_dim, hidden_size, code_dim=code_dim, seed=seed)
        self.slots, self.temperature = slots, float(temperature)
        self.bias_mixed = nn.Parameter(torch.tensor(float(initial_bias_gap)))
        self.bias_occurrence = nn.Parameter(torch.tensor(0.))
        self.force_mixed = False

    def probabilities(self, logits):
        # Shift before dividing: large positive logits / small T must not
        # overflow before softmax can apply its own max subtraction.
        shifted = logits - logits.max(dim=-1, keepdim=True).values
        return (shifted / self.temperature).softmax(-1)

    def route(self, codes, hidden, available):
        query = self.query_projection(self.normalize(hidden).to(self.query_projection.weight.dtype))
        scores = (self.normalize(codes) * self.normalize(query)[:, None, :]).sum(-1).clamp(-1., 1.)
        biases = torch.cat((self.bias_mixed.reshape(1), self.bias_occurrence.expand(self.slots)))
        logits = (scores + biases).masked_fill(~available, -torch.inf)
        if self.force_mixed:
            selected = torch.zeros(len(codes), device=codes.device, dtype=torch.long)
            weights = F.one_hot(selected, num_classes=self.slots + 1).to(codes.dtype)
        else:
            # Candidates are [mixed, oldest occurrence, ..., newest]. argmax
            # picks the first maximum; it never picks slot zero below the max.
            selected = logits.argmax(-1)
            hard = F.one_hot(selected, num_classes=self.slots + 1).to(codes.dtype)
            probabilities = self.probabilities(logits)
            # Algebraically detach(hard-p)+p. Parentheses make the forward
            # exactly one-hot instead of relying on floating cancellation.
            weights = hard + (probabilities - probabilities.detach())
        return weights, selected, logits

    def forward(self, values, codes, hidden, hits, available, *, record_stats=True):
        if (values.ndim != 3 or codes.ndim != 3 or values.shape[:2] != codes.shape[:2]
                or values.shape[1] != self.slots + 1 or available.shape != values.shape[:2]
                or available.dtype != torch.bool):
            raise ValueError("rolling reads require [positions, 1+K, width] and a boolean candidate mask")
        weights, selected, logits = self.route(codes, hidden, available)
        openings, ell = self.openings(codes[:, 0], hidden)
        selected_values = (weights[:, :, None] * values).sum(1)
        result = openings[:, None] * selected_values
        if record_stats:
            self._record(openings.detach(), ell.detach(), hits)
            self._record_routes(selected, available, hits, logits.detach(), selected_values.detach(), result.detach())
        return result

    def reset_stats(self):
        super().reset_stats()
        self._route_stats = None

    @torch.no_grad()
    def _record_routes(self, selected, available, hits, logits, selected_values, injected):
        choices = selected[hits]
        if not choices.numel():
            return
        counts = available[hits].sum(-1) - 1
        # Scalar statistics stay on-device until stats() is requested.
        dtype = self.code_projection.weight.dtype
        row = torch.cat(((choices == 0).sum().reshape(1),
                         torch.bincount(choices, minlength=self.slots + 1),
                         torch.bincount(counts, minlength=self.slots + 1),
                         self.probabilities(logits[hits])[:, 0].sum().reshape(1),
                         selected_values[hits].norm(dim=-1).sum().reshape(1),
                         injected[hits].norm(dim=-1).sum().reshape(1))).to(dtype)
        self._route_stats = row if self._route_stats is None else self._route_stats + row

    def stats(self):
        result = super().stats()
        count = result["matched_read_positions"]
        values = None if self._route_stats is None else self._route_stats.cpu().tolist()
        result.update(occurrence_slot_limit=self.slots, temperature=self.temperature,
            forced_mixed=self.force_mixed,
            bias_gap=float((self.bias_mixed - self.bias_occurrence).detach().cpu()),
            mixed_selection_fraction=None if not count else values[0] / count,
            occurrence_selection_fraction=None if not count else 1. - values[0] / count,
            selected_index_counts=[0] * (self.slots + 1) if values is None else
                                  [int(v) for v in values[1:self.slots + 2]],
            available_occurrence_count_histogram=[0] * (self.slots + 1) if values is None else
                                                 [int(v) for v in values[self.slots + 2:-3]],
            mean_soft_mixed_probability=None if not count else values[-3] / count,
            mean_selected_value_norm=None if not count else values[-2] / count,
            mean_injected_norm=None if not count else values[-1] / count)
        return result


@dataclass(frozen=True)
class AppearanceSlot:
    block_id: int
    value: Tensor
    code: Tensor


@dataclass
class RollingGateState(SingleGateState):
    appearance_slots: dict[tuple[int, int], tuple[AppearanceSlot, ...]] = field(default_factory=dict)
    last_block_ids: dict[tuple[int, int], int] = field(default_factory=dict)

    def fork(self):
        original = super().fork()
        return RollingGateState(**vars(original), appearance_slots=dict(self.appearance_slots),
                                last_block_ids=dict(self.last_block_ids))

    def detach(self):
        result = super().detach()
        result.appearance_slots = {row: tuple(AppearanceSlot(slot.block_id, slot.value.detach(),
                                                           slot.code.detach()) for slot in slots)
                                   for row, slots in self.appearance_slots.items()}
        return result

    def storage_stats(self):
        """Table tensor bytes only, both logical elements and unique storage.

        Autograd graphs, temporary reads, original diagnostic histories and
        Python container/ID overhead are explicitly outside this measurement.
        """
        groups = {"mixed_values": list(self.delta.values()), "mixed_codes": list(self.codes.values()),
            "weight_sums": list(self.weight_sums.values()),
            "occurrence_values": [s.value for slots in self.appearance_slots.values() for s in slots],
            "occurrence_codes": [s.code for slots in self.appearance_slots.values() for s in slots]}
        logical = {name: sum(t.numel() * t.element_size() for t in tensors) for name, tensors in groups.items()}
        stores = {}
        for tensors in groups.values():
            for tensor in tensors:
                storage = tensor.untyped_storage()
                stores[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        counts = [len(slots) for slots in self.appearance_slots.values()]
        return {"mixed_rows": len(self.delta), "rows_with_occurrence_slots": len(counts),
            "occurrence_slots": sum(counts), "max_occurrence_slots_per_row": max(counts, default=0),
            "logical_bytes_by_component": logical, "logical_table_tensor_bytes": sum(logical.values()),
            "unique_table_tensor_storage_bytes": sum(stores.values()),
            "excludes": ["autograd_graph", "temporary_read_candidates", "diagnostic_histories", "python_metadata"]}

    def metadata(self):
        result = super().metadata()
        result.pop("single_gate", None)
        result["rolling_gate"] = self.storage_stats()
        return result


class RollingGateMemory(SingleGateMemory):
    def empty(self, owner="content_only"):
        return RollingGateState(owner=owner)

    def write(self, state, stage, token_ids, hidden, observed_embeddings, *, feature_quadruples=None):
        if not isinstance(state, RollingGateState):
            raise TypeError("rolling memory requires a fresh RollingGateState")
        tokens, captured = list(token_ids), {}
        gate = self.W1.readout_gate
        feature_dim = gate.code_projection.in_features

        def capture_gate(module, inputs, output):
            captured["features"], captured["logits"] = inputs[0][:, :feature_dim], output

        def capture_target(module, inputs, output):
            captured["raw_target"] = output

        handles = [self.W1.gate_head.register_forward_hook(capture_gate),
                   self.W1.target_head.register_forward_hook(capture_target)]
        try:
            # The original method owns all mixed-row arithmetic and collision
            # accounting. Its unchanged write is used exactly once.
            result = V6Memory.write(self, state, stage, tokens, hidden, observed_embeddings,
                                    feature_quadruples=feature_quadruples)
        finally:
            for handle in handles:
                handle.remove()
        if not captured:
            return result
        events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in events}
        events = [event for event in events if event[3] == winners[(event[1], event[2])]]
        rows = sorted(winners)
        mapping = {row: i for i, row in enumerate(rows)}
        features = captured["features"]
        inverse = torch.tensor([mapping[(head, bucket)] for _, head, bucket, _ in events], device=features.device)
        beta = captured["logits"].sigmoid().float().squeeze(-1)
        detached_beta = beta.detach()
        caps = beta.new_tensor([self.cap_for_key(winners[row]) for row in rows])[inverse]
        targets = smooth_target_cap(captured["raw_target"].float(), caps)
        codes = gate.encode(features)
        multiplicity = torch.bincount(inverse, minlength=len(rows)).to(codes.dtype)
        beta_means = codes.new_zeros(len(rows)).index_add(0, inverse, detached_beta) / multiplicity
        code_additions = codes.new_zeros(len(rows), codes.shape[-1]).index_add(
            0, inverse, detached_beta[:, None] * codes) / multiplicity[:, None]
        value_additions = targets.new_zeros(len(rows), targets.shape[-1]).index_add(
            0, inverse, beta[:, None] * targets) / multiplicity[:, None]
        block_id = state.commits[stage]  # zero-based actual write-block index
        for i, row in enumerate(rows):
            same = state.row_keys.get(row) == winners[row]
            old_code = state.codes[row] if same else codes.new_zeros(codes.shape[-1])
            old_sum = state.weight_sums[row] if same else codes.new_zeros(())
            result.codes[row] = (1 - beta_means[i]) * old_code + code_additions[i]
            result.weight_sums[row] = (1 - beta_means[i]) * old_sum + beta_means[i]
            result.last_block_ids[row] = block_id
            if not same:
                # First occurrence of this key identity: its mixed row is
                # already exactly the one-block addition; do not duplicate it.
                result.appearance_slots.pop(row, None)
                continue
            previous = state.appearance_slots.get(row, ())
            if state.counts[row] == 1 and gate.slots > 1:
                previous = (AppearanceSlot(state.last_block_ids[row], state.delta[row].clone(),
                                           state.codes[row].clone()),)
            current = AppearanceSlot(block_id, value_additions[i].clone(), code_additions[i].clone())
            result.appearance_slots[row] = (previous + (current,))[-gate.slots:]
        return result

    def gated_read(self, state, token_ids, start=0, allowed_orders=(1, 2, 3)):
        traces = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        gate = self.W1.readout_gate
        zero_value = self._zero_row
        zero_code = gate.code_projection.weight.new_zeros(gate.code_dim)
        values, codes, masks = [], [], []
        for item in traces:
            row = item["row"]
            slots = () if row is None else state.appearance_slots.get(row, ())
            values.append(torch.stack([zero_value if row is None else state.delta[row]] +
                          [s.value for s in slots] + [zero_value] * (gate.slots - len(slots))))
            codes.append(torch.stack([zero_code if row is None else state.codes[row]] +
                         [s.code for s in slots] + [zero_code] * (gate.slots - len(slots))))
            masks.append([True] + [True] * len(slots) + [False] * (gate.slots - len(slots)))
        all_values = torch.stack(values) if values else zero_value.new_empty((0, gate.slots + 1, len(zero_value)))
        all_codes = torch.stack(codes) if codes else zero_code.new_empty((0, gate.slots + 1, len(zero_code)))
        available = torch.tensor(masks, device=zero_value.device, dtype=torch.bool).reshape(-1, gate.slots + 1)
        hits = torch.tensor([item["row"] is not None for item in traces], device=zero_value.device, dtype=torch.bool)
        return RollingResidual(all_values, all_codes, hits, gate, available)


@dataclass
class RollingResidual(GatedResidual):
    available: Tensor

    @property
    def shape(self):
        return (self.values.shape[0], self.values.shape[-1])

    def __call__(self, hidden, *, record_stats=True):
        return self.gate(self.values, self.codes, hidden, self.hits, self.available, record_stats=record_stats)


class RollingGatePilot(SingleGatePilot):
    def run_base(self, embeddings, cache=None, residual=None, base_override=None, capture_entry=None):
        if not isinstance(residual, RollingResidual):
            return super().run_base(embeddings, cache, residual, base_override, capture_entry)
        recompute = self.qa_checkpointing and torch.is_grad_enabled() and cache is None and residual.requires_grad
        if not recompute:
            return self._forward(embeddings, cache, residual, base_override, capture_entry, use_cache=True)
        if base_override is not None or capture_entry is not None:
            raise ValueError("QA recomputation cannot combine diagnostic entry capture/override")
        calls = 0

        def forward(emb, values, codes):
            nonlocal calls
            calls += 1
            injected = RollingResidual(values, codes, residual.hits, residual.gate, residual.available)
            return self._forward(emb, None, injected, None, None, use_cache=False,
                                 record_gate_stats=calls == 1)[0]

        hidden = checkpoint(forward, embeddings, residual.values, residual.codes,
                            use_reentrant=False, preserve_rng_state=True)
        return hidden, None


def attach_rolling_gate(runner, *, code_dim=64, slots=3, seed=17, temperature=1., initial_bias_gap=3.):
    """Attach to a loaded ordinary V6 runner; add gate parameters to Adam."""
    if type(runner) is not V6Runner or type(runner.memory) is not V6Memory or type(runner.pilot) is not FrozenQwenPilot:
        raise TypeError("attach requires an ordinary V6 runner and cannot be applied twice")
    if hasattr(runner.writer, "readout_gate"):
        raise ValueError("writer already contains a readout gate")
    config = runner.memory.config
    gate = RollingReadoutGate(4 * config.hidden_size + config.head_dim, config.hidden_size,
        code_dim=code_dim, slots=slots, seed=seed, temperature=temperature,
        initial_bias_gap=initial_bias_gap).to(runner.pilot.device)
    runner.writer.add_module("readout_gate", gate)
    runner.memory.__class__ = RollingGateMemory
    runner.pilot.__class__ = RollingGatePilot
    runner.__class__ = SingleGateRunner
    runner._gate_encoding_depth = 0
    return runner

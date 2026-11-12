"""Isolated, single-slot readout-gate extension of the frozen V6 runtime.

Attach only after loading an ordinary V6 writer checkpoint. No V6 source file
is changed: source encoding uses the original values, while post-write reads
compute their gate at the decoder-block-one pre-hook in the same forward.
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

from looped_delta_ngram.memory.v4 import V4State
from looped_delta_ngram.memory.v6 import V6Memory
from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
from v6_runtime import V6Runner


class _ClipSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clamp(0., 1.)

    @staticmethod
    def backward(ctx, gradient):
        return gradient


class SingleReadoutGate(nn.Module):
    """Bounded scalar gate; initial forward is exactly one for every score."""
    def __init__(self, feature_dim, hidden_size, *, code_dim=64, seed=17,
                 delta=.25, epsilon=1e-8):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (feature_dim, hidden_size, code_dim)):
            raise ValueError("gate dimensions must be positive integers")
        if type(seed) is not int or seed < 0:
            raise ValueError("gate seed must be a nonnegative integer")
        if not math.isfinite(delta) or delta <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("gate delta and epsilon must be finite and positive")
        self.code_dim, self.delta, self.epsilon = code_dim, float(delta), float(epsilon)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.code_projection = nn.Linear(feature_dim, code_dim, bias=False)
            self.query_projection = nn.Linear(hidden_size, code_dim, bias=False)
        self.rho_a = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        self.tau = nn.Parameter(torch.tensor(-3.))
        self.force_open = False
        self.reset_stats()

    def normalize(self, value):
        value = value.float()
        return value / value.norm(dim=-1, keepdim=True).clamp_min(self.epsilon)

    def encode(self, features):
        return self.normalize(self.code_projection(features.to(self.code_projection.weight.dtype)))

    def openings(self, codes, hidden):
        query = self.query_projection(self.normalize(hidden).to(self.query_projection.weight.dtype))
        score = (self.normalize(codes) * self.normalize(query)).sum(-1).clamp(-1., 1.)
        ell = F.softplus(self.rho_a) * (score - self.tau)
        z = -self.delta + (1. + 2. * self.delta) * ell.sigmoid()
        opened = torch.ones_like(z) if self.force_open else _ClipSTE.apply(z)
        return opened, ell

    def forward(self, values, codes, hidden, hits, *, record_stats=True):
        openings, ell = self.openings(codes, hidden)
        if record_stats:
            self._record(openings.detach(), ell.detach(), hits)
        return values * openings[:, None]

    def reset_stats(self):
        self._stats = None

    @torch.no_grad()
    def _record(self, openings, ell, hits):
        # Keep only detached scalar tensors; synchronize once when stats() is requested.
        selected, selected_ell = openings[hits], ell[hits]
        if not selected.numel():
            return
        row = torch.stack((selected.new_tensor(selected.numel()), selected.sum(),
            (selected == 0).sum().to(selected.dtype), (selected == 1).sum().to(selected.dtype),
            selected_ell.min(), selected_ell.max()))
        if self._stats is None:
            self._stats = row
        else:
            self._stats = torch.cat((self._stats[:4] + row[:4],
                torch.minimum(self._stats[4:5], row[4:5]),
                torch.maximum(self._stats[5:6], row[5:6])))

    def stats(self):
        values = None if self._stats is None else self._stats.cpu().tolist()
        count = 0 if values is None else int(values[0])
        return {"matched_read_positions": count,
            "mean_opening": None if not count else values[1] / count,
            "closed_fraction": None if not count else values[2] / count,
            "fully_open_fraction": None if not count else values[3] / count,
            "ell_min": None if not count else values[4],
            "ell_max": None if not count else values[5], "forced_open": self.force_open}


@dataclass
class SingleGateState(V4State):
    codes: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    weight_sums: dict[tuple[int, int], Tensor] = field(default_factory=dict)

    def fork(self):
        original = super().fork()
        return SingleGateState(**vars(original), codes=dict(self.codes), weight_sums=dict(self.weight_sums))

    def detach(self):
        result = super().detach()
        result.codes = {row: code.detach() for row, code in self.codes.items()}
        result.weight_sums = {row: value.detach() for row, value in self.weight_sums.items()}
        return result

    def metadata(self):
        result = super().metadata()
        result["single_gate"] = {"code_rows": len(self.codes), "appearance_slots": 0}
        return result


class SingleGateMemory(V6Memory):
    def empty(self, owner="content_only"):
        return SingleGateState(owner=owner)

    def write(self, state, stage, token_ids, hidden, observed_embeddings, *, feature_quadruples=None):
        if not isinstance(state, SingleGateState):
            raise TypeError("single-gate memory requires a fresh SingleGateState")
        tokens, captured = list(token_ids), []
        feature_dim = self.W1.readout_gate.code_projection.in_features

        def capture_features(module, inputs, output):
            captured.append(inputs[0][:, :feature_dim])

        # Reuse the original update and its actual beta values, rather than
        # reimplementing or rerunning either writer network.
        handle = self.W1.gate_head.register_forward_hook(capture_features)
        try:
            result = super().write(state, stage, tokens, hidden, observed_embeddings,
                                   feature_quadruples=feature_quadruples)
        finally:
            handle.remove()
        if not captured:
            return result
        if len(captured) != 1:
            raise RuntimeError("expected exactly one batched V6 writer evaluation")
        events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in events}
        events = [event for event in events if event[3] == winners[(event[1], event[2])]]
        rows = sorted(winners)
        mapping = {row: i for i, row in enumerate(rows)}
        features = captured[0]
        inverse = torch.tensor([mapping[(head, bucket)] for _, head, bucket, _ in events],
                               device=features.device)
        beta = result.beta_values[stage][-1].detach()
        codes = self.W1.readout_gate.encode(features)
        multiplicity = torch.bincount(inverse, minlength=len(rows)).to(codes.dtype)
        beta_sums = codes.new_zeros(len(rows)).index_add(0, inverse, beta)
        beta_means = beta_sums / multiplicity
        additions = codes.new_zeros(len(rows), codes.shape[-1]).index_add(0, inverse, beta[:, None] * codes)
        additions = additions / multiplicity[:, None]
        for i, row in enumerate(rows):
            same = state.row_keys.get(row) == winners[row]
            old_code = state.codes[row] if same else codes.new_zeros(codes.shape[-1])
            old_sum = state.weight_sums[row] if same else codes.new_zeros(())
            result.codes[row] = (1 - beta_means[i]) * old_code + additions[i]
            result.weight_sums[row] = (1 - beta_means[i]) * old_sum + beta_means[i]
        return result

    def gated_read(self, state, token_ids, start=0, allowed_orders=(1, 2, 3)):
        traces = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        values = self.read(state, token_ids, start=start, allowed_orders=allowed_orders)
        zero = self.W1.readout_gate.code_projection.weight.new_zeros(self.W1.readout_gate.code_dim)
        codes = torch.stack([zero if item["row"] is None else state.codes[item["row"]]
                             for item in traces]) if traces else zero.new_empty((0, len(zero)))
        hits = torch.tensor([item["row"] is not None for item in traces], device=values.device, dtype=torch.bool)
        return GatedResidual(values, codes, hits, self.W1.readout_gate)


@dataclass
class GatedResidual:
    values: Tensor
    codes: Tensor
    hits: Tensor
    gate: SingleReadoutGate

    @property
    def shape(self):
        return self.values.shape

    @property
    def requires_grad(self):
        return self.values.requires_grad or self.codes.requires_grad or any(p.requires_grad for p in self.gate.parameters())

    def __call__(self, hidden, *, record_stats=True):
        return self.gate(self.values, self.codes, hidden, self.hits, record_stats=record_stats)


class SingleGatePilot(FrozenQwenPilot):
    def _forward(self, embeddings, cache, residual, base_override, capture_entry, *, use_cache,
                 record_gate_stats=True):
        if not isinstance(residual, GatedResidual):
            return super()._forward(embeddings, cache, residual, base_override, capture_entry, use_cache=use_cache)

        def inject(module, positional, keyword):
            current = positional[0] if positional else keyword["hidden_states"]
            if residual.shape != current.shape[1:]:
                raise ValueError("gated residual must match current positions and hidden width")
            if capture_entry is not None:
                capture_entry["base"] = current[0].float()
            chosen = current if base_override is None else base_override[None].to(current.dtype)
            chosen = chosen + residual(current[0].float(), record_stats=record_gate_stats)[None].to(current.dtype)
            if positional:
                return (chosen,) + positional[1:], keyword
            return positional, {**keyword, "hidden_states": chosen}

        handle = self.base.model.layers[1].register_forward_pre_hook(inject, with_kwargs=True)
        try:
            dtype = self.base.get_input_embeddings().weight.dtype
            output = self.base.model(inputs_embeds=embeddings[None].to(dtype),
                                     past_key_values=cache, use_cache=use_cache, return_dict=True)
            return output.last_hidden_state[0].float(), output.past_key_values
        finally:
            handle.remove()

    def run_base(self, embeddings, cache=None, residual=None, base_override=None, capture_entry=None):
        if not isinstance(residual, GatedResidual):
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
            injected = GatedResidual(values, codes, residual.hits, residual.gate)
            return self._forward(emb, None, injected, None, None, use_cache=False,
                                 record_gate_stats=calls == 1)[0]

        hidden = checkpoint(forward, embeddings, residual.values, residual.codes,
                            use_reentrant=False, preserve_rng_state=True)
        return hidden, None


class SingleGateRunner(V6Runner):
    def encode(self, body_ids, state):
        self._gate_encoding_depth += 1
        try:
            return super().encode(body_ids, state)
        finally:
            self._gate_encoding_depth -= 1

    def native(self, state, ids, start=0, orders=(1, 2, 3)):
        if self._gate_encoding_depth:
            return super().native(state, ids, start=start, orders=orders)
        return self.memory.gated_read(state, ids, start=start, allowed_orders=orders)


def attach_single_gate(runner, *, code_dim=64, seed=17):
    """Extend a loaded V6 runner in place, preserving writer parameter objects.

    Existing optimizer state can stay attached to the original parameters;
    the caller must add readout_gate.parameters() as a new optimizer group.
    A resumed gate checkpoint should first attach, then load its whole writer.
    """
    if type(runner) is not V6Runner or type(runner.memory) is not V6Memory or type(runner.pilot) is not FrozenQwenPilot:
        raise TypeError("attach requires an ordinary V6 runner and cannot be applied twice")
    if hasattr(runner.writer, "readout_gate"):
        raise ValueError("writer already contains a readout gate")
    config = runner.memory.config
    gate = SingleReadoutGate(4 * config.hidden_size + config.head_dim, config.hidden_size,
                            code_dim=code_dim, seed=seed).to(runner.pilot.device)
    runner.writer.add_module("readout_gate", gate)
    runner.memory.__class__ = SingleGateMemory
    runner.pilot.__class__ = SingleGatePilot
    runner.__class__ = SingleGateRunner
    runner._gate_encoding_depth = 0
    return runner

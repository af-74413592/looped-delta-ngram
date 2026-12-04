"""V8 reader for every non-source read, attached to a restored V7.5 runner.

No V7.5 source is changed. Source encoding keeps mask*M. QA, raw LM, and
other memory reads use the new selector. The attraction tensor is an explicit
forward/checkpoint return value, never module state.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from train_v5_curriculum import QuestionLoss
from v6_readout_contract import target_text
from v6_rolling_gate_runtime import RollingGatePilot, RollingResidual
from v7_runtime import V7ReadoutGate, V7Runner, render_question, state_fingerprint


V8_MARGIN = 0.1
V8_MU = 0.1
V8_SCHEMA = "v8_all_read_prefix_age_margin_v2"


@dataclass(frozen=True)
class PrefixState:
    """One sequence's stable FP32 attention state; no module-owned cache."""
    maximum: Tensor
    normalizer: Tensor
    weighted_sum: Tensor
    count: int = 0


def _combine_prefix_triples(left, right):
    """Stable associative merge, broadcasting a saved prefix over positions."""
    left_max, left_sum, left_weighted = left
    right_max, right_sum, right_weighted = right
    maximum = torch.maximum(left_max, right_max)
    left_scale = torch.exp(left_max - maximum)
    right_scale = torch.exp(right_max - maximum)
    return (maximum,
            left_scale * left_sum + right_scale * right_sum,
            left_scale[..., None] * left_weighted + right_scale[..., None] * right_weighted)


def _inclusive_prefix_triples(triples):
    """Work-efficient inclusive scan: pair reduction and parallel prefix fill.

    Each recursive level combines adjacent pairs, then fills the missing even
    positions from the scanned pairs. The two passes have O(log T) depth and
    O(T*H) total tensor work/storage; no Python loop visits individual tokens.
    Every level creates new tensors, keeping the autograd inputs immutable.
    """
    length = triples[0].shape[0]
    if length <= 1:
        return triples
    pairs = length // 2
    paired = _combine_prefix_triples(tuple(value[:2*pairs:2] for value in triples),
                                     tuple(value[1:2*pairs:2] for value in triples))
    odd_prefixes = _inclusive_prefix_triples(paired)
    missing = (length - 1) // 2
    if missing:
        even_tail = _combine_prefix_triples(tuple(value[:missing] for value in odd_prefixes),
                                            tuple(value[2::2] for value in triples))
        even_prefixes = tuple(torch.cat((original[:1], tail), dim=0)
                              for original, tail in zip(triples, even_tail))
    else:
        even_prefixes = tuple(value[:1] for value in triples)
    interleaved = tuple(torch.stack((even[:pairs], odd), dim=1).flatten(0, 1)
                        for even, odd in zip(even_prefixes, odd_prefixes))
    if length % 2:
        interleaved = tuple(torch.cat((value, even[-1:]), dim=0)
                            for value, even in zip(interleaved, even_prefixes))
    return interleaved


def causal_prefix_summary(normalized_hidden: Tensor, attention: Tensor,
                          prefix: PrefixState | None = None):
    """Return every causal prefix mean and a new, immutable online state.

    Full forwards use a differentiable associative scan. Single-token decode
    keeps the original online update operation order. Exponent arguments are
    always nonpositive for finite FP32 scores; no global maximum can underflow
    an earlier prefix. Text markers never reset the carried sequence state.
    """
    if normalized_hidden.ndim != 2 or attention.shape != normalized_hidden.shape[1:]:
        raise ValueError("prefix attention requires [positions, hidden] and [hidden]")
    x, a = normalized_hidden.float(), attention.float()
    if x.device != a.device:
        raise ValueError("prefix attention and hidden states must share a device")
    if prefix is None:
        prefix = PrefixState(x.new_tensor(-torch.inf), x.new_zeros(()),
                             x.new_zeros(x.shape[1]), 0)
    if (type(prefix.count) is not int or prefix.count < 0
            or prefix.maximum.shape != () or prefix.normalizer.shape != ()
            or prefix.weighted_sum.shape != x.shape[1:]
            or any(v.dtype != torch.float32 or v.device != x.device for v in
                   (prefix.maximum, prefix.normalizer, prefix.weighted_sum))):
        raise ValueError("invalid FP32 prefix state")
    if len(x) == 0:
        return x.new_empty(x.shape), prefix
    scores = (x * a).sum(-1)
    if len(x) == 1:
        # Preserve the deployed incremental-generation arithmetic exactly.
        maximum, total, weighted, count = (prefix.maximum, prefix.normalizer,
                                           prefix.weighted_sum, prefix.count)
        value, score = x[0], scores[0]
        if count == 0:
            maximum, total, weighted = score, score.new_ones(()), value
        else:
            next_maximum = torch.maximum(maximum, score)
            previous_scale = torch.exp(maximum - next_maximum)
            current_scale = torch.exp(score - next_maximum)
            total = previous_scale * total + current_scale
            weighted = previous_scale * weighted + current_scale * value
            maximum = next_maximum
        return torch.stack((weighted / total,)), PrefixState(maximum, total, weighted, count + 1)
    triples = _inclusive_prefix_triples((scores, torch.ones_like(scores), x))
    if prefix.count:
        triples = _combine_prefix_triples((prefix.maximum, prefix.normalizer, prefix.weighted_sum), triples)
    maximum, total, weighted = triples
    summaries = weighted / total[:, None]
    # A no-grad prefill cache must own only its final O(H) state, not a view of
    # the entire O(T*H) scan. Cloning also preserves autograd for chunked training.
    return summaries, PrefixState(maximum[-1].clone(), total[-1].clone(),
                                  weighted[-1].clone(), prefix.count + len(x))


def margin_weights(scores: Tensor, hits: Tensor, available: Tensor):
    """Fixed hard margin, detached mixed mass, and differentiable binary split."""
    if (scores.ndim != 2 or scores.shape[1] != 2
            or hits.shape != scores.shape[:1] or hits.dtype != torch.bool
            or available.shape != (len(scores), 3) or available.dtype != torch.bool):
        raise ValueError("margin routing requires old/new scores and boolean candidate masks")
    if not bool(available[:, 0].all()):
        raise ValueError("mixed column zero must remain available")
    if bool((hits & (available[:, 1] ^ available[:, 2])).any()):
        raise ValueError("V8 requires either one mixed row or both public occurrence slots")
    two_slots = hits & available[:, 1] & available[:, 2]
    delta = scores[:, 1] - scores[:, 0]
    selected = torch.zeros_like(delta, dtype=torch.long)
    selected = torch.where(two_slots & (delta >= V8_MARGIN), 2, selected)
    selected = torch.where(two_slots & (delta <= -V8_MARGIN), 1, selected)
    hard = F.one_hot(selected, num_classes=3).to(scores.dtype)
    # This log-sum-exp form equals exp(m/2)/(exp(m/2)+2*cosh(delta/2)).
    proxy_logits = torch.stack((torch.full_like(delta, V8_MARGIN / 2),
                                -delta / 2, delta / 2), dim=-1)
    p0 = proxy_logits.softmax(-1)[:, 0].detach()
    soft = torch.stack((p0, (1 - p0) * torch.sigmoid(-delta),
                        (1 - p0) * torch.sigmoid(delta)), dim=-1)
    single = F.one_hot(torch.zeros_like(selected), num_classes=3).to(scores.dtype)
    soft = torch.where(two_slots[:, None], soft, single)
    weights = hard + (soft - soft.detach())
    attraction = (V8_MU / 2) * delta[two_slots].square().sum()
    return weights, selected, delta, two_slots, attraction, proxy_logits


class V8ReadoutGate(V7ReadoutGate):
    """Every forward uses V8; obsolete scalars remain registered only for Adam."""
    def reset_stats(self):
        super().reset_stats()
        self._v8_two_slot_reads = None

    def reset_window_diagnostics(self):
        """Start a training-log window independently of legacy per-update stats."""
        self._v8_window_totals = None

    @torch.no_grad()
    def window_diagnostics(self, *, reset=False):
        """Position-weighted detached totals; checkpoint replay is never counted.

        The caller snapshots after the last update of a log window. Keeping raw
        counts/sums permits exact window aggregation and exposes the denominator.
        An empty window has null rates, rather than a synthetic zero rate.
        """
        if type(reset) is not bool:
            raise TypeError("reset must be bool")
        values = ([0., 0., 0.] if self._v8_window_totals is None
                  else self._v8_window_totals.detach().cpu().tolist())
        eligible, mixed, absolute_sum = int(values[0]), int(values[1]), float(values[2])
        result = {"schema": "v8_read_window_diagnostics_v1",
            "eligible_two_slot_read_positions": eligible,
            "mixed_selected_two_slot_read_positions": mixed,
            "abs_delta_sum": absolute_sum,
            "mixed_fraction": mixed / eligible if eligible else None,
            "mean_abs_delta": absolute_sum / eligible if eligible else None,
            "aggregation": "position_weighted",
            "scope": "non-source reads with hits & available[:,1] & available[:,2]"}
        if reset:
            self.reset_window_diagnostics()
        return result

    @torch.no_grad()
    def parameter_norms(self):
        """Snapshot current parameters, after the caller's optimizer update."""
        return {"wp_frobenius_norm": float(self.context_projection.weight.detach().float().norm()),
                "e_old_l2_norm": float(self.e_old.detach().float().norm()),
                "e_new_l2_norm": float(self.e_new.detach().float().norm())}

    def stats(self):
        result = super().stats()
        result.update(v8_schema=V8_SCHEMA, v8_margin=V8_MARGIN, v8_mu=V8_MU,
            v8_qa_gamma_enabled=False, v8_read_gamma_enabled=False,
            v8_two_slot_reads=0 if self._v8_two_slot_reads is None else int(self._v8_two_slot_reads))
        return result

    def forward(self, values, codes, hidden, hits, available, *, record_stats=True):
        return self.read_forward(values, codes, hidden, hits, available,
                                 record_stats=record_stats)[0]

    def route(self, codes, hidden, available):
        raise RuntimeError("legacy route is unavailable in V8; use read_forward")

    def openings(self, codes, hidden):
        raise RuntimeError("legacy read gamma is unavailable in V8; use read_forward")

    def qa_forward(self, values, codes, hidden, hits, available, *, prefix=None,
                   record_stats=True):
        """Compatibility name; QA and raw use the same selector."""
        return self.read_forward(values, codes, hidden, hits, available,
                                 prefix=prefix, record_stats=record_stats)

    def read_forward(self, values, codes, hidden, hits, available, *, prefix=None,
                     record_stats=True):
        if (values.ndim != 3 or codes.ndim != 3 or values.shape[:2] != codes.shape[:2]
                or values.shape[1] != 3 or len(hidden) != len(values)):
            raise ValueError("V8 read candidates must retain [M, old, new] order")
        if self.force_mixed or self.force_open:
            raise ValueError("V8 reads use only the fixed normal selector")
        normalized_hidden = self.normalize(hidden)
        summaries, next_prefix = causal_prefix_summary(normalized_hidden,
                                                       self.context_attention, prefix)
        old_query = self.query_projection(normalized_hidden.to(self.query_projection.weight.dtype))
        context_query = self.context_projection(self.normalize(summaries).to(self.context_projection.weight.dtype))
        query = old_query + context_query
        normalized_query = self.normalize(query)
        # Keep the original cosine arithmetic/shape at initialization. Column
        # zero's computed value is discarded and has no selection/gradient role.
        cosine = (self.normalize(codes) * normalized_query[:, None, :]).sum(-1).clamp(-1., 1.)
        u = cosine[:, 1:]
        ages = torch.stack((self.e_old, self.e_new)).float()
        bounded_ages = ages / ages.norm(dim=-1, keepdim=True).clamp_min(1.)
        age_score = (normalized_query[:, None, :] * bounded_ages[None, :, :]).sum(-1)
        scores = u + u.clamp_min(0.) * age_score
        weights, selected, delta, two_slots, aux, proxy_logits = margin_weights(scores, hits, available)
        injected = (weights[:, :, None] * values).sum(1)
        if record_stats:
            with torch.no_grad():
                openings, ell = torch.ones_like(delta), torch.zeros_like(delta)
                self._record(openings, ell, hits)
                self._record_routes(selected, available, hits,
                    proxy_logits.masked_fill(~available, -torch.inf), injected.detach(), injected.detach())
                count = two_slots.sum()
                self._v8_two_slot_reads = count if self._v8_two_slot_reads is None else self._v8_two_slot_reads + count
                totals = torch.stack((count.to(torch.float64),
                    (two_slots & (selected == 0)).sum().to(torch.float64),
                    delta.detach()[two_slots].abs().to(torch.float64).sum()))
                self._v8_window_totals = (totals if self._v8_window_totals is None
                                         else self._v8_window_totals + totals)
        diagnostics = {"q": query, "u": u, "s": scores, "delta": delta,
                       "selected": selected, "two_slots": two_slots}
        return injected, aux, next_prefix, diagnostics


@dataclass
class QAContext:
    prefix: PrefixState | None = None
    read_positions: int = 0
    read_hits: int = 0


@dataclass
class V8Residual(RollingResidual):
    context: QAContext | None = None
    observer: Callable | None = None
    traces: list | None = None
    state: object | None = None
    start: int = 0


class V8Pilot(RollingGatePilot):
    def _read_forward(self, embeddings, cache, residual, prefix, base_override=None,
                      capture_entry=None, *, use_cache, record_stats):
        # This local result belongs to exactly one forward invocation. It is
        # returned through checkpoint; it is neither a module attribute nor an
        # accumulator shared with checkpoint replay.
        result = {}

        def inject(module, positional, keyword):
            current = positional[0] if positional else keyword["hidden_states"]
            if residual.shape != current.shape[1:]:
                raise ValueError("V8 residual must match read positions and hidden width")
            if capture_entry is not None:
                capture_entry["base"] = current[0].float()
            value, aux, updated_prefix, diagnostics = residual.gate.read_forward(
                residual.values, residual.codes, current[0].float(), residual.hits,
                residual.available, prefix=prefix, record_stats=record_stats)
            result.update(aux=aux, prefix=updated_prefix)
            if record_stats:
                if residual.context is not None:
                    residual.context.read_positions += len(current[0])
                    residual.context.read_hits += int(residual.hits.sum())
                if residual.observer is not None:
                    payload = {name: tensor.detach() for name, tensor in diagnostics.items()}
                    payload.update(position=torch.arange(residual.start, residual.start + len(current[0]),
                        device=current.device), hits=residual.hits.detach(),
                        available=residual.available.detach(), traces=residual.traces, state=residual.state)
                    residual.observer(payload)
            chosen = current if base_override is None else base_override[None].to(current.dtype)
            chosen = chosen + value[None].to(current.dtype)
            if positional:
                return (chosen,) + positional[1:], keyword
            return positional, {**keyword, "hidden_states": chosen}

        handle = self.base.model.layers[1].register_forward_pre_hook(inject, with_kwargs=True)
        try:
            dtype = self.base.get_input_embeddings().weight.dtype
            output = self.base.model(inputs_embeds=embeddings[None].to(dtype),
                                     past_key_values=cache, use_cache=use_cache, return_dict=True)
            if "aux" not in result:
                raise RuntimeError("V8 read injection hook was not called")
            return output.last_hidden_state[0].float(), output.past_key_values, result["aux"], result["prefix"]
        finally:
            handle.remove()

    def run_read_base(self, embeddings, residual, cache=None, *, prefix=None,
                      base_override=None, capture_entry=None, record_stats=True):
        """Return hidden, cache, differentiable attraction sum, and prefix state.

        A default call starts a fresh causal prefix. Incremental callers supply
        the returned prefix; run_base carries it only inside an explicit scope.
        Outer checkpoint callers disable record_stats on replay. Inner activation
        checkpointing also returns the attraction tensor and records only once.
        """
        if not isinstance(residual, V8Residual):
            raise TypeError("run_read_base requires a V8 residual from a non-source read")
        if type(record_stats) is not bool:
            raise TypeError("record_stats must be bool")
        recompute = (self.qa_checkpointing and torch.is_grad_enabled() and cache is None
                     and residual.requires_grad)
        if not recompute:
            return self._read_forward(embeddings, cache, residual, prefix, base_override,
                                     capture_entry, use_cache=True, record_stats=record_stats)
        if prefix is not None or base_override is not None or capture_entry is not None:
            raise ValueError("read checkpoint replay requires a fresh full prefix without diagnostic overrides")
        calls = 0

        def forward(emb, values, codes):
            nonlocal calls
            calls += 1
            local = V8Residual(values, codes, residual.hits, residual.gate, residual.available,
                residual.context, residual.observer, residual.traces, residual.state, residual.start)
            hidden, _, aux, _ = self._read_forward(emb, None, local, None,
                use_cache=False, record_stats=record_stats and calls == 1)
            return hidden, aux

        hidden, aux = checkpoint(forward, embeddings, residual.values, residual.codes,
                                 use_reentrant=False, preserve_rng_state=True)
        return hidden, None, aux, None

    def run_qa_base(self, embeddings, residual, cache=None, *, prefix=None,
                    base_override=None, capture_entry=None, record_stats=True):
        """Backward-compatible explicit-return alias for QA callers."""
        return self.run_read_base(embeddings, residual, cache, prefix=prefix,
            base_override=base_override, capture_entry=capture_entry, record_stats=record_stats)

    def run_base(self, embeddings, cache=None, residual=None, base_override=None, capture_entry=None):
        if isinstance(residual, RollingResidual) and not isinstance(residual, V8Residual):
            # Direct memory.gated_read consumers must not fall back to V7 math.
            residual = V8Residual(residual.values, residual.codes, residual.hits,
                                  residual.gate, residual.available)
        if not isinstance(residual, V8Residual):
            return super().run_base(embeddings, cache, residual, base_override, capture_entry)
        context = residual.context
        prefix = None if context is None else context.prefix
        hidden, cache, _, updated = self.run_read_base(embeddings, residual, cache,
            prefix=prefix, base_override=base_override, capture_entry=capture_entry)
        if context is not None and updated is not None:
            context.prefix = updated
        return hidden, cache


@contextmanager
def qa_scope(runner):
    """One incremental read sequence; control runners remain unchanged.

    This carries causal prefix state across decode calls. It does not enable V8:
    all non-source reads already use V8, even when no scope is active.
    """
    if not isinstance(runner, V8Runner):
        yield None
        return
    previous = runner._v8_qa_context
    current = QAContext()
    runner._v8_qa_context = current
    try:
        yield current
    finally:
        runner._v8_qa_context = previous


@contextmanager
def observe_v8_reads(runner, callback):
    """Stream detached per-forward read observations; retain nothing by default."""
    if not isinstance(runner, V8Runner):
        raise TypeError("V8 read observation requires an attached V8 runner")
    if callback is not None and not callable(callback):
        raise TypeError("read observer must be callable or None")
    previous = runner.v8_read_observer
    runner.v8_read_observer = callback
    try:
        yield
    finally:
        runner.v8_read_observer = previous


class V8Runner(V7Runner):
    auxiliary_loss_kind = "v8_slot_attraction"

    def native(self, state, ids, start=0, orders=(1, 2, 3)):
        original = super().native(state, ids, start=start, orders=orders)
        if self._gate_encoding_depth:
            return original
        if not isinstance(original, RollingResidual):
            raise TypeError("non-source read must retain the V7 candidate tensor contract")
        observer = self.v8_read_observer
        traces = self.memory.read_trace(state, ids, start=start, allowed_orders=orders) if observer else None
        return V8Residual(original.values, original.codes, original.hits, original.gate,
            original.available, self._v8_qa_context, observer, traces, state if observer else None, start)

    def question_loss(self, state, question, *, action_supervised=True):
        if action_supervised is not True:
            raise ValueError("V8 supervises every QA target token")
        question = render_question(question, arm=self.readout_arm)
        encoded = self.target_encoding(question)
        prompt, target = encoded["prompt_ids"], encoded["target_ids"]
        ids = prompt + target[:-1]
        with qa_scope(self):
            residual = self.native(state, ids)
            hidden, _, aux, _ = self.pilot.run_qa_base(self.pilot.embeddings(ids), residual)
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        if len(logits) != len(target):
            raise RuntimeError("V8 continuation prediction positions are misaligned")
        gold = torch.tensor(target, device=self.pilot.device)
        losses = F.cross_entropy(logits, gold, reduction="none")
        values = losses.detach().tolist()
        diagnostics = {"first_token_id": encoded["first_token_id"],
                       "first_token_text": encoded["first_token_text"], "groups": {}}
        for name, indices in (("first_token", [0]), ("format_suffix", encoded["format_suffix_indices"]),
                              ("recall_newline", encoded["recall_newline_indices"])):
            diagnostics["groups"][name] = {"tokens": len(indices),
                "loss_sum": sum(values[i] for i in indices), "supervised_tokens": len(indices)}
        continuation = target_text(question, arm=self.readout_arm)
        answer_start = len(continuation) - len(question["answer"])
        answer_indices = [i for i, (_, right) in enumerate(encoded["target_offsets"]) if right > answer_start]
        if not answer_indices:
            raise ValueError("answer-token diagnostic span is empty")
        with torch.no_grad():
            correct = (logits[answer_indices].argmax(-1) == gold[answer_indices]).tolist()
        diagnostics["answer_tokens"] = {"indices": answer_indices, "tokens": len(answer_indices),
            "loss_sum": sum(values[i] for i in answer_indices),
            "ce_nats_per_token": sum(values[i] for i in answer_indices) / len(answer_indices),
            "top1_correct": sum(correct), "top1_rate": sum(correct) / len(correct),
            "all_top1_correct": all(correct), "excludes_eos": True,
            "conditioning": "teacher-forced target prefix; R answer sees gold Recall"}
        markers = sorted({0, *encoded["format_suffix_indices"], *encoded["recall_newline_indices"]})
        diagnostics["prefix_tokens"] = [{"index": i, "id": target[i],
            "text": self.pilot.tokenizer.decode([target[i]], skip_special_tokens=False),
            "span": encoded["target_offsets"][i], "ce_nats": values[i], "supervised": True}
            for i in markers]
        two_slots = residual.hits & residual.available[:, 1] & residual.available[:, 2]
        diagnostics.update(auxiliary_loss_kind=self.auxiliary_loss_kind,
            aux_loss_sum=float(aux.detach()), two_slot_reads=int(two_slots.sum()),
            auxiliary_denominator="same update-wide supervised target-token denominator as CE",
            v8_margin=V8_MARGIN, v8_mu=V8_MU)
        ce = losses.sum()
        hits = sum(row["order"] > 0 for row in self.trace(state, prompt))
        return QuestionLoss(ce + aux, ce, len(target), losses[:1].sum(), 1, True,
                            len(prompt), hits, diagnostics)

    @torch.no_grad()
    def generate_question(self, state, question, limit=256):
        if type(limit) is not int or limit < 1:
            raise ValueError("generation limit must be a positive integer")
        if isinstance(question, dict):
            question = render_question(question, arm=self.readout_arm)["question"]
        before = state_fingerprint(state)
        ids = self.pilot.ids(self.prompt_text(question))
        prompt_tokens = len(ids)
        output, completed, first_token = [], False, None
        with qa_scope(self) as context:
            hidden, cache = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
            for _ in range(limit):
                token = int(self.pilot.logit(hidden[-1]).argmax())
                if first_token is None:
                    first_token = token
                if token == self.pilot.eos:
                    completed = True
                    break
                output.append(token)
                ids.append(token)
                hidden, cache = self.pilot.run_base(self.pilot.embeddings([token]), cache,
                    residual=self.native(state, ids, start=len(ids)-1))
        if state_fingerprint(state) != before:
            raise RuntimeError("V8 decoding changed the historical memory state")
        result = {"text": self.pilot.tokenizer.decode(output, skip_special_tokens=True),
            "tokens": output, "completed": completed, "prompt_tokens": prompt_tokens,
            "first_generated_token_id": first_token,
            "first_generated_token_text": self.pilot.tokenizer.decode([first_token], skip_special_tokens=False),
            "generated_tokens": len(output), "read_positions": context.read_positions,
            "read_hits": context.read_hits, "memory_readonly": True,
            "provided_action_prefix": "", "vocabulary_mask": False,
            "v8_selector_schema": V8_SCHEMA}
        if self.v8_collect_read_trace:
            result["read_trace"] = self.trace(state, ids)
        return result


def attach_v8(runner):
    """Attach after legacy restore; return new parameters for one Adam group.

    Existing gate/parameter objects, state tensors and RNG are preserved. Old
    bias/gamma parameters stay registered only to preserve parent Adam mapping;
    neither QA nor raw reads use them or produce their gradients.
    Nothing is loaded, migrated, optimized, launched or evaluated here.
    """
    if (type(runner) is not V7Runner or type(runner.pilot) is not RollingGatePilot
            or type(runner.writer.readout_gate) is not V7ReadoutGate):
        raise TypeError("attach_v8 requires one restored, unmodified V7.5 runtime")
    gate = runner.writer.readout_gate
    if gate.slots != 2 or any(hasattr(gate, name) for name in
                              ("context_projection", "context_attention", "e_old", "e_new")):
        raise ValueError("V8 requires exactly two legacy slots and attaches only once")
    if gate.force_open or gate.force_mixed or getattr(runner, "readout_condition", "normal") != "normal":
        raise ValueError("V8 attachment requires normal legacy readout")
    existing = dict(runner.writer.named_parameters())
    hidden_size = gate.query_projection.in_features
    weight = gate.query_projection.weight
    with torch.random.fork_rng(devices=[]):
        projection = nn.Linear(hidden_size, gate.code_dim, bias=False,
                               device="cpu", dtype=weight.dtype)
        with torch.no_grad():
            projection.weight.zero_()
    gate.add_module("context_projection", projection.to(weight.device))
    gate.register_parameter("context_attention", nn.Parameter(torch.zeros(hidden_size,
        device=weight.device, dtype=torch.float32)))
    gate.register_parameter("e_old", nn.Parameter(torch.zeros(gate.code_dim,
        device=weight.device, dtype=torch.float32)))
    gate.register_parameter("e_new", nn.Parameter(torch.zeros(gate.code_dim,
        device=weight.device, dtype=torch.float32)))
    gate.__class__ = V8ReadoutGate
    gate.reset_stats()
    gate.reset_window_diagnostics()
    runner.pilot.__class__ = V8Pilot
    runner.__class__ = V8Runner
    runner._v8_qa_context = None
    runner.v8_read_observer = None
    runner.v8_collect_read_trace = False
    names = ("readout_gate.context_projection.weight", "readout_gate.context_attention",
             "readout_gate.e_old", "readout_gate.e_new")
    current = dict(runner.writer.named_parameters())
    if any(current[name] is not parameter for name, parameter in existing.items()):
        raise RuntimeError("V8 attachment replaced an inherited parameter")
    new_parameters = tuple(current[name] for name in names)
    receipt = {"schema": V8_SCHEMA, "new_parameter_names": list(names),
        "new_parameter_count": sum(p.numel() for p in new_parameters),
        "all_new_parameters_zero": all(not bool(torch.count_nonzero(p)) for p in new_parameters),
        "inherited_parameter_objects_preserved": True, "query_and_code_projection_preserved": True,
        "source_encoding": "unchanged mask*raw_mixed", "raw_lm": "V8 reader with explicit attraction return",
        "qa_only": False, "read_scope": "all non-source reads",
        "legacy_bias_gamma": "registered only for parent optimizer identity; unused in forward",
        "margin": V8_MARGIN, "mu": V8_MU,
        "initialization_parity": "old query component and old/new content cosines; hard selection changes immediately",
        "optimizer_action_required": "add only new_parameters after restoring the legacy optimizer"}
    return {"new_parameters": new_parameters, "receipt": receipt}

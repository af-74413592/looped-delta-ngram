"""Read-only probes for the two frozen 8B chain adapters.

Callers supply already rendered prompts as token IDs. A query owns its decoder
KV cache and its Bucket-Delta short-convolution history. Nothing persists into
the next query. Chunking limits temporary activations; KV storage still grows
with context length. No sliding window or silent truncation is used.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch.nn import functional as F


from .prompts import STOP

STOP_IDS = tuple(STOP.values())


class ContextOverflow(ValueError):
    """The requested prompt and answer do not fit the native context."""


@dataclass
class _Cursor:
    kv: object = None
    pool: object = None


class FrozenForward:
    """Single-sequence native read path. A runner cannot be used concurrently."""

    def __init__(self, chain, prefill_chunk=512):
        if type(prefill_chunk) is not int or prefill_chunk < 1:
            raise ValueError("prefill_chunk must be a positive integer")
        self.prefill_chunk = prefill_chunk
        self.runner = chain.runner
        self.method = chain.method
        if self.method == "mean_slot":
            self.backbone = self.runner.pilot
            self._logits = self.backbone.logit
        elif self.method == "bucket_delta":
            self.backbone = self.runner.backbone
            self._logits = self.backbone.logits
        else:
            raise ValueError("expected a MeanSlotChain or BucketDeltaChain")
        base = self.backbone.base
        if base.training or any(p.requires_grad for p in base.parameters()):
            raise ValueError("expected a frozen backbone in evaluation mode")
        self.tokenizer = self.backbone.tokenizer
        self.eos = self.backbone.eos
        self.vocab_size = base.config.vocab_size
        self.max_context = base.config.max_position_embeddings
        self._layers = base.model.layers
        if type(self.eos) is not int or not 0 <= self.eos < self.vocab_size:
            raise ValueError("invalid EOS token")

    def ids(self, text):
        """Tokenize exactly the supplied text, without adding a template or EOS."""
        return list(self.backbone.ids(text))

    def _tokens(self, values, *, prompt=False):
        if isinstance(values, torch.Tensor):
            if values.ndim != 1:
                raise ValueError("expected a one-dimensional sequence")
            values = values.tolist()
        ids = list(values)
        if prompt and not ids:
            raise ValueError("empty prompt")
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in ids):
            raise ValueError("expected integer token IDs in the model vocabulary")
        return ids

    def _check_budget(self, n, extra):
        if n + extra > self.max_context:
            raise ContextOverflow(
                f"prompt ({n}) plus answer budget ({extra}) exceeds context ({self.max_context})")

    def _step(self, state, cursor, ids, start, stop):
        # Feed only the new chunk to the model. Both readers still need the
        # previous two token pieces to form keys across a chunk boundary.
        current = ids[start:stop]
        if self.method == "mean_slot":
            offset = max(0, start - 2)
            residual = self.runner.native(state, ids[offset:stop], start=start - offset)
            hidden, cursor.kv = self.backbone.run_base(
                self.backbone.embeddings(current), cache=cursor.kv, residual=residual)
        else:
            output, read = self.runner._forward(
                state, current, all_ids=ids[:stop], pool_state=cursor.pool, cache=cursor.kv, use_cache=True)
            hidden, cursor.kv, cursor.pool = output.hidden, output.cache, read.pool_state
        if cursor.kv is None or len(hidden) != len(current):
            raise RuntimeError("incomplete decoder output or missing KV cache")
        return hidden

    def _prefill(self, state, cursor, ids, positions=(), layers=False):
        heads, blocks = {}, {}
        for start in range(0, len(ids), self.prefill_chunk):
            stop = min(len(ids), start + self.prefill_chunk)
            requested = sorted({p for p in positions if start <= p < stop})
            local = [p - start for p in requested]
            captured = []

            def observe(_module, _args, output):
                # Decoder layer outputs precede the final model RMSNorm.
                data = output[0] if isinstance(output, tuple) else output
                captured.append(data[0, local, :].detach().float())

            with ExitStack() as stack:
                if requested and layers:
                    for layer in self._layers:
                        stack.callback(layer.register_forward_hook(observe).remove)
                hidden = self._step(state, cursor, ids, start, stop)
            if requested:
                selected = hidden[local].detach().float()
                heads.update(zip(requested, selected.unbind()))
                if layers:
                    if len(captured) != len(self._layers):
                        raise RuntimeError("incomplete decoder layer observations")
                    blocks.update(zip(requested, torch.stack(captured, dim=1).unbind()))
        return hidden[-1].clone(), heads, blocks

    def _loss(self, hidden, targets):
        values = []
        # Restrict vocabulary projection even for long code continuations.
        for start in range(0, len(targets), 32):
            batch = hidden[start:start + 32]
            gold = torch.tensor(targets[start:start + len(batch)], device=hidden.device)
            values.append(F.cross_entropy(self._logits(batch), gold, reduction="none"))
        return torch.cat(values)

    def _nll(self, state, cursor, prompt, last, targets):
        if not targets:
            return []
        # Keep prompt observations independent of the reference continuation.
        # The final prompt token predicts y[0]. Never feed y[-1] to score itself.
        losses = [self._loss(last[None], targets[:1])]
        ids = prompt + targets[:-1]
        for start in range(len(prompt), len(ids), self.prefill_chunk):
            stop = min(len(ids), start + self.prefill_chunk)
            hidden = self._step(state, cursor, ids, start, stop)
            offset = start - len(prompt) + 1
            losses.append(self._loss(hidden, targets[offset:offset + len(hidden)]))
        result = torch.cat(losses).cpu()
        if len(result) != len(targets) or not torch.isfinite(result).all():
            raise FloatingPointError("invalid teacher-forced losses")
        return result.tolist()

    @torch.no_grad()
    def probe(self, state, prompt_ids, continuation_ids=(), *, positions=(-1,), layers=False):
        """Observe prompt positions and score exactly the supplied continuation.

        Positions use Python indexing into the prompt. CPU float32 results are
        head [P,H] after RMSNorm, logits [P,V] and optionally layer outputs
        [P,L,H]. Select positions=() for likelihood only. NLL is in nats and
        includes EOS only if its ID is explicitly supplied.
        """
        prompt = self._tokens(prompt_ids, prompt=True)
        targets = self._tokens(continuation_ids)
        n = len(prompt)
        self._check_budget(n, len(targets))
        pos = list(positions)
        if any(type(p) is not int or not -n <= p < n for p in pos):
            raise ValueError("positions must index the prompt")
        pos = [p % n for p in pos]
        cursor = _Cursor()
        last, heads, blocks = self._prefill(state, cursor, prompt, pos, layers)
        if pos:
            selected = torch.stack([heads[p] for p in pos])
            logits = torch.cat([self._logits(chunk).cpu() for chunk in selected.split(32)])
            head = selected.cpu()
            residuals = torch.stack([blocks[p] for p in pos]).cpu() if layers else None
            for value in (head, logits, residuals):
                if value is not None and not torch.isfinite(value).all():
                    raise FloatingPointError("nonfinite prompt observation")
        else:
            head = torch.empty((0, last.numel()), dtype=torch.float32)
            logits = torch.empty((0, self.vocab_size), dtype=torch.float32)
            residuals = torch.empty((0, len(self._layers), last.numel()), dtype=torch.float32) if layers else None
        losses = self._nll(state, cursor, prompt, last, targets)
        total = sum(losses, 0.0)
        return dict(head=head, logits=logits, layers=residuals, positions=pos, prompt_tokens=n,
                    nll_sum=total, nll=total / len(losses) if losses else None,
                    token_nll=losses, target_tokens=len(losses))

    @torch.no_grad()
    def generate(self, state, prompt_ids, *, max_new_tokens=256, stop_strings=(), stop_token_ids=None):
        """Cached greedy generation, stopping on EOS or the earliest decoded stop.

        The returned text excludes the stop marker. Token IDs include all emitted
        non-EOS tokens, including tokens needed to complete a textual stop.
        """
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if isinstance(stop_strings, str):
            raise ValueError("stop_strings must be a sequence of nonempty strings")
        stops = tuple(stop_strings)
        if any(not isinstance(s, str) or not s for s in stops):
            raise ValueError("stop_strings must be a sequence of nonempty strings")
        ids = self._tokens(prompt_ids, prompt=True)
        n = len(ids)
        self._check_budget(n, max_new_tokens)
        cursor = _Cursor()
        last, _, _ = self._prefill(state, cursor, ids)
        stop = marker = text = None
        emitted = []
        end_ids = {self.eos} if stop_token_ids is None else set(self._tokens(stop_token_ids))
        if self.eos not in end_ids:
            raise ValueError("missing tokenizer EOS")
        for step in range(max_new_tokens):
            logits = self._logits(last if self.method == "mean_slot" else last[None])
            token = int(logits.argmax())
            if token in end_ids:
                stop = token
                break
            emitted.append(token)
            if stops:
                decoded = self.tokenizer.decode(emitted, skip_special_tokens=True)
                matches = [(decoded.find(s), i) for i, s in enumerate(stops) if s in decoded]
                if matches:
                    index, which = min(matches)
                    text, marker = decoded[:index], stops[which]
                    break
            if step + 1 < max_new_tokens:
                ids.append(token)
                last = self._step(state, cursor, ids, len(ids) - 1, len(ids))[-1]
        if text is None:
            text = self.tokenizer.decode(emitted, skip_special_tokens=True)
        complete = stop is not None or marker is not None
        return dict(text=text, token_ids=emitted, prompt_tokens=n, generated_tokens=len(emitted),
                    completed=complete, truncated=not complete, stopped_on_eos=stop is not None,
                    stop_token_id=stop, stop_string=marker)


    def answer(self, state, question, *, budget=256, stop_strings=()):
        """Decode one already-rendered Qwen prompt. Never pass a reference here."""
        out = self.generate(state, question["ids"], max_new_tokens=budget,
                            stop_token_ids=STOP_IDS, stop_strings=stop_strings)
        return dict(task_id=question["id"], completion=out.pop("text"),
                    prompt_sha256=question["prompt_sha256"],
                    rendered_prompt_sha256=question["rendered_prompt_sha256"],
                    input_ids_sha256=question["input_ids_sha256"], **out)

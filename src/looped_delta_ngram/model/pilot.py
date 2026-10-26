"""Frozen backbone and shared conversational execution primitives."""
from __future__ import annotations
import math
import re
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from looped_delta_ngram.memory import LoopedMemory, MemoryConfig
from .gate import recall_gate
from .episode import run_episode

REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'

def token_rank(logits, token):
    """Descending logit rank with token-ID tie breaking, consistent with argmax."""
    values = logits.detach()
    target = values[token]
    lower_id = torch.arange(values.numel(),device=values.device) < token
    return ((values > target) | ((values == target) & lower_id)).sum()+1

def grad_norm(parameters):
    values = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


class Pilot(nn.Module):
    def __init__(self, model_path, device, input_mode, seed=17, writer_bundle=None,
                 score_mode='scaled_dot', temperature=1.0, gate_policy='learned', diagnostics=False,
                 retrieval_space='full_table'):
        super().__init__()
        torch.manual_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa').to(device).eval()
        self.base.requires_grad_(False)
        h = self.base.config.hidden_size
        self.mem = LoopedMemory(MemoryConfig(hidden_size=h, seed=seed, score_mode=score_mode,
                                             retrieval_space=retrieval_space)).to(device)
        self.writer_receipt = self.mem.load_m1(writer_bundle) if writer_bundle else None
        nn.init.zeros_(self.mem.memory_gate.weight)
        nn.init.constant_(self.mem.memory_gate.bias, 2.0)
        self.recall_projection = nn.Linear(h, h, bias=False).to(device)
        # Recalled rows already live in the old residual space. Start from its
        # existing readout, with an identity trainable association adapter.
        nn.init.eye_(self.recall_projection.weight)
        # Useful diagnostic only; feedback aligns to the actual block-1 input.
        with torch.no_grad():
            self.embed_rms = float(self.base.get_input_embeddings().weight[:2048].float().square().mean().sqrt())
        self.input_mode = input_mode
        self.device = torch.device(device)
        self.eos = self.tokenizer.eos_token_id
        self.no_d2 = False
        self.no_d3 = False
        self.no_recall = False
        self.gate_policy = gate_policy
        self.mem.memory_gate.requires_grad_(gate_policy == 'learned')
        self.gate_warmup = False
        self.gate_threshold = 0.5
        self.read_temperature = temperature
        self.diagnostics = diagnostics
        self.last_trace = []
        self.last_loss_breakdown = {}

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def embeddings(self, ids):
        return self.base.get_input_embeddings()(torch.tensor(ids, device=self.device)).float()

    def run_base(self, embeddings, cache=None, residual=None, base_override=None,
                 capture_entry=None):
        """Exactly the old readout boundary: add residual before decoder block 1."""
        handle = None
        if residual is not None or base_override is not None or capture_entry is not None:
            def inject(module, positional, keyword):
                current = positional[0] if positional else keyword['hidden_states']
                if capture_entry is not None:
                    capture_entry['base'] = current[0].float()
                chosen = current if base_override is None else base_override[None].to(current.dtype)
                if residual is not None:
                    chosen = chosen + residual[None].to(current.dtype)
                if positional:
                    return (chosen,)+positional[1:], keyword
                return positional, {**keyword, 'hidden_states':chosen}
            handle = self.base.model.layers[1].register_forward_pre_hook(inject, with_kwargs=True)
        try:
            out = self.base.model(inputs_embeds=embeddings[None].to(torch.bfloat16),
                                  past_key_values=cache, use_cache=True, return_dict=True)
        finally:
            if handle is not None:
                handle.remove()
        return out.last_hidden_state[0].float(), out.past_key_values

    def logit(self, hidden):
        return self.base.lm_head(hidden.to(torch.bfloat16)).float()

    def native(self, state, all_ids, start=0):
        slots = self.mem.native(state, all_ids, start=start)
        return self.reduce_slots(slots)

    def reduce_slots(self, slots):
        c = self.mem.config
        return slots.reshape(*slots.shape[:-1], c.num_heads, c.row_dim).sum(-2)/math.sqrt(c.num_heads)

    def ingest(self, state, text):
        ids = self.ids(text)
        emb = self.embeddings(ids)
        # Preserve the published writer's unpatched evidence encoder.
        with torch.no_grad():
            hidden, _ = self.run_base(emb)
        return self.mem.write(state, 'D1', ids, hidden, emb)

    def _recall_gate(self, h1_last, gate_value=None):
        return recall_gate(self, h1_last, gate_value)

    def prepare(self, state, question, retrieval_mode='hard', alpha=1.0,
                gate_value=None, trace=False):
        prefix = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = self.ids(prefix)
        # Format-stripped writing selects the body from the actual chat token stream.
        encoded = self.tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
        lo = prefix.index(question)
        hi = lo + len(question)
        # Retain boundary tokens containing both body and whitespace; never splice
        # across a removed role/control token. Here the body is one contiguous span.
        body_positions = [i for i,(a,b) in enumerate(encoded['offset_mapping']) if a < hi and b > lo and b > a]
        body_ids = [ids[i] for i in body_positions]
        self.last_user_rows = {(head,row) for _,head,row in self.mem.events_for(body_ids)}
        self.last_new_user_rows = self.last_user_rows-set(state.delta)
        self.last_read_result = None
        emb = self.embeddings(ids)
        native_snapshot = self.native(state, ids)
        entry = {}
        h1, cache1 = self.run_base(emb, residual=native_snapshot, capture_entry=entry)
        state = self.mem.write(state, 'D1', body_ids, h1[body_positions], emb[body_positions])
        gate, probability, active, gate_reason = self._recall_gate(h1[-1], gate_value)
        # Training keeps the complete gated F2 graph even when hard_active=False.
        # At inference a learned closed gate skips Q/K scoring, F2 and D2.
        # Explicit gate overrides retain F2 for the zero-gate identity tests.
        controlled_off = (gate_value is None and getattr(self,'gate_policy','learned') == 'question_only' and not active)
        no_candidates = self.mem.config.retrieval_space == 'registered' and not state.delta
        skip_recall = self.no_recall or no_candidates or controlled_off or (
            gate_value is None and not torch.is_grad_enabled() and not active)
        if skip_recall:
            reason = 'disabled' if self.no_recall else ('no_candidates' if no_candidates else gate_reason)
            if trace:
                self.last_trace.append({
                    'h1': h1, 'read': None, 'h2': None,
                    'h1_last_logits': self.logit(h1[-1]), 'h2_last_logits': None,
                    'pre_d2': state, 'post_d2': state,
                    'h1_rms': float(h1.detach().square().mean().sqrt()),
                    'injection_rms': 0.0,
                    'gate_probability': float(probability.detach()),
                    'gate_hard': active, 'gate_executed': False, 'gate_reason': reason,
                    'gate_probability_tensor': probability, 'gate_tensor': gate,
                })
            return h1[-1], cache1, state, ids
        read = self.mem.retrieve(state, h1[-1], mode=retrieval_mode, alpha=alpha,
                                 temperature=getattr(self,'read_temperature',1.0))
        self.last_read_result = read
        second = entry['base']
        if self.input_mode == 'hidden_feedback':
            entry_rms = second.detach().square().mean(-1, keepdim=True).add(1e-8).sqrt()
            aligned = h1 * (entry_rms / h1.square().mean(-1, keepdim=True).add(1e-8).sqrt())
            second = second + gate * (aligned - second)
        injection = self.recall_projection(self.reduce_slots(read.value))
        onehot = torch.zeros(len(ids), 1, device=self.device)
        onehot[-1] = 1
        h2, cache2 = self.run_base(emb, residual=native_snapshot + onehot*gate*injection,
                                  base_override=second)
        pre_d2 = state
        if not self.no_d2 and read.rows:
            best = int(read.weights.detach().argmax())
            # W2 gets detached H2 and the old parameter-free readout of recall.
            # No future answer token enters these features.
            state = self.mem.write_row(state, 'D2', read.rows[best], h2[-1],
                                       self.reduce_slots(read.value), gate=gate,
                                       active=active)
        if trace:
            if h1.requires_grad:
                h1.retain_grad()
            if read.scores.requires_grad:
                read.scores.retain_grad()
            self.last_trace.append({'h1': h1, 'read': read, 'h2': h2,
                                    'h1_last_logits': self.logit(h1[-1]),
                                    'h2_last_logits': self.logit(h2[-1]),
                                    'pre_d2': pre_d2, 'post_d2': state,
                                    'h1_rms': float(h1.detach().square().mean().sqrt()),
                                    'injection_rms': float(injection.detach().square().mean().sqrt()),
                                    'gate_probability': float(probability.detach()),
                                    'gate_hard': active, 'gate_executed': True, 'gate_reason': gate_reason,
                                    'gate_probability_tensor': probability, 'gate_tensor': gate})
        return h2[-1], cache2, state, ids

    def answer(self, state, qa, training, retrieval_mode='hard', alpha=1.0,
               max_tokens=18, trace=False):
        self.turn_recall_allowed = qa.get('turn_type','question') == 'question'
        hidden, cache, state, ids = self.prepare(state, qa['question'], retrieval_mode, alpha, trace=trace)
        targets = self.ids(qa['target'])+[self.eos] if training else None
        color_positions = set()
        if training and qa.get('color') and getattr(self,'diagnostics',False):
            match = re.search(r'\b'+re.escape(qa['color'])+r'\b',qa['target'])
            if match:
                offsets = self.tokenizer(qa['target'],add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
                color_positions = {i for i,(a,b) in enumerate(offsets) if a < match.end() and b > match.start()}
        color_losses, other_losses, color_ranks = [], [], []
        generated, features, losses = [], [], []
        completed = False
        limit = len(targets) if training else max_tokens
        for t in range(limit):
            logits = self.logit(hidden)
            token = targets[t] if training else int(logits.argmax())
            if training:
                token_loss = F.cross_entropy(logits[None], torch.tensor([token], device=self.device))
                losses.append(token_loss)
                if getattr(self,'diagnostics',False):
                    if t in color_positions:
                        color_losses.append(token_loss.detach())
                        color_ranks.append(token_rank(logits,token))
                    else:
                        other_losses.append(token_loss.detach())
            if token == self.eos:
                completed = True
                break
            generated.append(token)
            ids = ids+[token]
            next_emb = self.embeddings([token])
            next_h, cache = self.run_base(next_emb, cache, residual=self.native(state, ids, start=len(ids)-1))
            hidden = next_h[-1]
            # The reused M1 writer consumes arrived-token hidden features. Save
            # the already computed post-observation state, including the final
            # body token; no extra forward and no persistent write before EOS.
            features.append(hidden.detach())
        if completed and not self.no_d3:
            if generated:
                state = self.mem.write(state, 'D3', generated, torch.stack(features), self.embeddings(generated))
            else:
                state = self.mem.write(state, 'D3', [], hidden.new_empty(0, hidden.numel()), hidden.new_empty(0, hidden.numel()))
        loss = torch.stack(losses).mean() if losses else None
        self.last_reply_ids = tuple(generated)
        token_metrics = {}
        for name,values in [('color_ce',color_losses),('other_ce',other_losses),('color_rank',color_ranks)]:
            if values:
                token_metrics[name] = float(torch.stack(values).float().mean())
        if color_ranks:
            token_metrics['color_top1'] = float((torch.stack(color_ranks)==1).float().mean())
        return state, loss, {'text': self.tokenizer.decode(generated, skip_special_tokens=True),
                             'completed': completed, 'tokens': len(generated), 'token_metrics':token_metrics}

    def episode(self, sample, training=True, retrieval_mode='hard', alpha=1.0,
                trace=False, evidence_mode='correct', *, condition=None, max_tokens=None):
        return run_episode(self, sample, training, retrieval_mode, alpha, trace,
                           condition or evidence_mode, max_tokens)

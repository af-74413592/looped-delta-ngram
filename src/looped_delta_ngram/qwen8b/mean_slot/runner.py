from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import copy, hashlib, json
import torch
from torch.nn import functional as F
from ...common.text import ENCODING_PREFIX, question_prompt, target_text, encode_target, render_question, tokenize_source_blocks
from .memory import MeanSlotMemory, MeanSlotState

def state_fingerprint(state):
    digest=hashlib.sha256()
    for name in ('delta','scores','masks'):
        for key,value in sorted(getattr(state,name).items()):
            digest.update(repr((name,key)).encode()); digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(repr((state.counts,state.row_keys)).encode())
    return digest.hexdigest()

@dataclass
class QuestionLoss:
    loss_sum: torch.Tensor
    full_loss_sum: torch.Tensor
    target_tokens: int
    action_loss_sum: torch.Tensor
    action_tokens: int
    action_supervised: bool
    prompt_tokens: int
    prompt_read_hits: int
    format_diagnostics: dict
class MeanSlotRunner:
    readout_mode='mean_slot'
    readout_condition='normal'
    def __init__(self,pilot,memory,*,arm,attention_capture,cache_sources=256):
        if arm not in ('R','X'):raise ValueError('arm must be R or X')
        self.pilot,self.memory,self.readout_arm=pilot,memory,arm
        self.attention_capture=attention_capture
        self.cache_sources,self.sources=cache_sources,OrderedDict()
        self.encoder_calls=self.encoder_tokens=self.memory_encoder_calls=self.cache_hits=0
        self.pool_features,self.pool_diagnostics=[],[]
        self.last_attention=None
        self.max_block_tokens=128
        self.expert=None
        self._in_source=False
    @property
    def writer(self): return self.memory.W1
    def empty(self): return self.memory.empty('content_only')
    def close(self): self.attention_capture.close()
    def trace(self,state,ids,start=0,orders=(1,2,3)):
        return self.memory.read_trace(state,ids,start=start,allowed_orders=orders)
    def native(self,state,ids,start=0,orders=(1,2,3)):
        residual=self.memory.read(state,ids,start=start,allowed_orders=orders)
        if self.expert is not None and not self._in_source:
            return self.expert.read(state,ids,residual,start=start,orders=orders)
        return residual
    def encode(self,body_ids,state):
        self._in_source=True
        try:return self._encode_source(body_ids,state)
        finally:self._in_source=False

    def _encode_source(self, body_ids, state):
        """Only empty-memory encodings may be reused across episodes/updates.

        An existing row, even if numerically zero, disables the cross-state
        cache. Memory-aware encoder features are detached, while the prior
        differentiable rows remain in the write update graph.
        """
        prefix = self.pilot.ids(ENCODING_PREFIX)
        ids = prefix + list(body_ids)
        has_memory = bool(state.delta)
        key = tuple(ids)
        if not has_memory and key in self.sources:
            values = self.sources.pop(key)
            self.sources[key] = values
            hidden, emb = values[:2]
            self.last_attention = values[2].to(self.pilot.device).float()
            self.cache_hits += 1
            return hidden.to(self.pilot.device).float(), emb.to(self.pilot.device).float()
        with torch.no_grad():
            emb = self.pilot.embeddings(ids)
            residual = None
            if has_memory:
                # The fixed sink prefix is encoding scaffolding, never an
                # address. Body position zero has no cross-prefix suffix.
                body_residual = self.native(state, body_ids)
                residual = torch.cat((body_residual.new_zeros(len(prefix), body_residual.shape[-1]),
                                      body_residual), dim=0)
            with self.attention_capture:
                hidden, _ = self.pilot.run_base(emb, residual=residual)
            self.last_attention = self.attention_capture.sum.detach()
            hidden = hidden[len(prefix):].detach()
            emb = emb[len(prefix):].detach()
        self.encoder_calls += 1
        self.encoder_tokens += len(ids)
        self.memory_encoder_calls += int(has_memory)
        if not has_memory and self.cache_sources > 0:
            def compact(x):
                return x.to(device='cpu',dtype=torch.bfloat16) if torch.equal(x,x.bfloat16().to(x.dtype)) else x.to(device='cpu',copy=True)
            self.sources[key]=(compact(hidden),compact(emb),self.last_attention.to(device='cpu',dtype=torch.float32))
            while len(self.sources) > self.cache_sources:
                self.sources.popitem(last=False)
        return hidden, emb
    def prompt_text(self, question):
        return question_prompt(self.pilot.tokenizer, question, arm=self.readout_arm)

    def target_encoding(self, question):
        question = render_question(question, arm=self.readout_arm)
        return encode_target(self.pilot.tokenizer, self.prompt_text(question["question"]),
                             target_text(question, arm=self.readout_arm), arm=self.readout_arm,
                             eos_token_id=self.pilot.eos)

    def question_loss(self, state, question, *, action_supervised=True):
        if action_supervised is not True:
            raise ValueError("mean_slot supervises every target token in both arms")
        question = render_question(question, arm=self.readout_arm)
        encoded = self.target_encoding(question)
        prompt, target = encoded["prompt_ids"], encoded["target_ids"]
        ids = prompt + target[:-1]
        hidden, _ = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        if len(logits) != len(target):
            raise RuntimeError("continuation prediction positions are misaligned")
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
            "ce_nats_per_token": sum(values[i] for i in answer_indices)/len(answer_indices),
            "top1_correct": sum(correct), "top1_rate": sum(correct)/len(correct),
            "all_top1_correct": all(correct), "excludes_eos": True,
            "conditioning": "teacher-forced target prefix; R answer sees gold Recall"}
        marker_indices = sorted({0, *encoded["format_suffix_indices"], *encoded["recall_newline_indices"]})
        diagnostics["prefix_tokens"] = [{"index": i, "id": target[i],
            "text": self.pilot.tokenizer.decode([target[i]], skip_special_tokens=False),
            "span": encoded["target_offsets"][i], "ce_nats": values[i], "supervised": True}
            for i in marker_indices]
        full_loss = losses.sum()
        hits = sum(row["order"] > 0 for row in self.trace(state, prompt))
        return QuestionLoss(full_loss, full_loss, len(target), losses[:1].sum(), 1, True,
                            len(prompt), hits, diagnostics)

    def write_blocks(self, blocks):
        state = self.empty()
        self.pool_features, self.pool_diagnostics = [], []
        prefix_length = len(self.pilot.ids(ENCODING_PREFIX))
        for ids in blocks:
            hidden, embeddings = self.encode(ids, state)
            features = self.writer.excess_pool.feature_quadruples(
                hidden, self.last_attention, prefix_length=prefix_length,
                right_window=self.writer.config.right_window,
                dtype=self.writer.head_embedding.weight.dtype)
            if torch.is_grad_enabled() and features.requires_grad:
                features.retain_grad()
                self.pool_features.append(features)
            self.pool_diagnostics.append(copy.deepcopy(self.writer.excess_pool.last_stats))
            state = self.write_encoded_block(state, ids, hidden, embeddings, feature_quadruples=features)
        return state
    def write_encoded_block(self,state,ids,hidden,embeddings,*,feature_quadruples):
        if self.expert is not None:
            return self.expert.write(state,ids,hidden,embeddings,feature_quadruples=feature_quadruples)
        return self.memory.write_block(state,ids,hidden,embeddings,feature_quadruples=feature_quadruples)
    def write_world(self,world): return self.write_blocks(self.source_blocks(world))

    def source_blocks(self, world):
        return tokenize_source_blocks(self.pilot.tokenizer, world["blocks"], max_block_tokens=self.max_block_tokens)
    @torch.no_grad()
    def generate_question(self, state, question, limit=256):
        if type(limit) is not int or limit < 1:
            raise ValueError('generation limit must be a positive integer')
        before = state_fingerprint(state)
        ids = self.pilot.ids(self.prompt_text(question))
        prompt_tokens = len(ids)
        hidden, cache = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
        output, completed, first_token = [], False, None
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
            raise RuntimeError('decoding changed the historical memory state')
        return {'text': self.pilot.tokenizer.decode(output, skip_special_tokens=True),
            'tokens': output, 'completed': completed, 'prompt_tokens': prompt_tokens,
            'first_generated_token_id': first_token,
            'first_generated_token_text': self.pilot.tokenizer.decode([first_token], skip_special_tokens=False),
            'generated_tokens': len(output), 'read_trace': self.trace(state, ids),
            'memory_readonly': True, 'provided_action_prefix': '', 'vocabulary_mask': False}
"""One read path for source encoding, teacher forcing, raw LM and generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .features import successor_embeddings
from .key_diagnostics import TrainingKeyCosines
from .diagnostics import WriteMetrics, read_scopes, merge_read_scopes
from .memory import BucketMemory, MemoryState, ReadResult
from ...common.text import ENCODING_PREFIX, encode_target, question_prompt, target_text, tokenize_source_blocks


@dataclass(frozen=True)
class LossResult:
    loss_sum: Tensor
    target_tokens: int
    state: MemoryState
    metrics: dict

    @property
    def loss(self) -> Tensor:
        return self.loss_sum / self.target_tokens


class MemoryRunner:
    def __init__(self, backbone, memory: BucketMemory, *, source_prefix: str = ENCODING_PREFIX,
                 write_block_tokens: int = 128, checkpoint_reader: bool = False,
                 lm_head_chunk_tokens: int = 64, readout_arm: str = "R"):
        if memory.config.hidden_size != backbone.hidden_size:
            raise ValueError("memory and frozen backbone hidden widths differ")
        if not 1 <= write_block_tokens <= 128 or lm_head_chunk_tokens < 1:
            raise ValueError("invalid write/logit block size")
        if memory.source_features is None:
            raise ValueError("a calibrated source feature pool is required")
        if backbone.tokenizer is None:
            raise ValueError("a tokenizer is required")
        self.backbone, self.memory = backbone, memory
        self.source_prefix = source_prefix
        self.prefix_ids = tuple(backbone.ids(source_prefix))
        self.write_block_tokens = write_block_tokens
        self.checkpoint_reader = bool(checkpoint_reader)
        self.lm_head_chunk_tokens = lm_head_chunk_tokens
        if readout_arm not in ("R", "X"):
            raise ValueError("readout_arm must be R or X")
        self.readout_arm = readout_arm
        self._write_metrics = WriteMetrics(memory.config.heads, memory.device,
            beta_mode="fixed", beta_configured=memory.config.fixed_write_beta)

    def reset_write_metrics(self):
        self._write_metrics.reset()

    def write_metrics(self):
        return self._write_metrics.summary()

    def _forward(self, state, input_ids, *, all_ids=None, address_start=0,
                 pool_state=None, cache=None, use_cache=False, capture_attention=False):
        ids = tuple(input_ids)
        full_ids = tuple(all_ids) if all_ids is not None else ids
        if not torch.is_grad_enabled() and not state.rows:
            output = self.backbone.forward(ids, None, cache=cache, use_cache=use_cache,
                capture_attention=capture_attention, checkpoint=False)
            hidden = output.hidden
            read = ReadResult(torch.zeros_like(hidden), pool_state,
                torch.zeros(len(ids), dtype=torch.bool, device=hidden.device),
                (None,) * len(ids), {})
            return output, read
        # Each invocation, including recomputation, starts from the identical
        # immutable pool state. No persistent module statistic is incremented.
        captured: dict[str, ReadResult] = {}
        def inject(hidden):
            result = self.memory.read(state, full_ids, hidden,
                                      address_start=address_start, pool_state=pool_state)
            captured["read"] = result
            return result.residual

        output = self.backbone.forward(ids, inject, cache=cache, use_cache=use_cache,
            capture_attention=capture_attention,
            checkpoint=self.checkpoint_reader and torch.is_grad_enabled() and not use_cache)
        return output, captured["read"]

    def write_block(self, state: MemoryState, body_ids, *, key_observer=None,
                    source_block_index=0, chunk_token_offset=0) -> MemoryState:
        body_ids = tuple(body_ids)
        if not body_ids:
            return state
        if len(body_ids) > self.write_block_tokens:
            raise ValueError("source body exceeds the declared write block size")
        ids = self.prefix_ids + body_ids
        with torch.no_grad():
            output, _ = self._forward(state, ids, address_start=len(self.prefix_ids), capture_attention=True)
            hidden = output.hidden[len(self.prefix_ids):].detach()
            if output.key_hidden is None:
                raise RuntimeError("source encoding did not capture the layer-one input")
            key_hidden = output.key_hidden[len(self.prefix_ids):].detach()
            embeddings = self.backbone.embeddings(body_ids).detach()
        # Frozen observations detach; the learned excess-attention shrinkage
        # parameters and all subsequent writes retain their training graph.
        features = self.memory.source_features(hidden, output.attention_sum,
                                               prefix_length=len(self.prefix_ids))
        write = self.memory.write(state, body_ids, features, successor_embeddings(embeddings),
                                  key_hidden=key_hidden)
        self._write_metrics.add(write)
        if key_observer is not None:
            key_observer(write, source_block_index, chunk_token_offset, body_ids)
        return write.state

    def write_sources(self, blocks: list[str], state: MemoryState | None = None, *,
                      trace=None, key_observer=None) -> MemoryState:
        state = self.memory.empty() if state is None else state
        if trace is not None or key_observer is not None:
            if trace is not None:
                trace.reset(state)
            # tokenize_source_blocks already tokenizes each original block
            # independently. Preserve exactly those chunks while retaining its
            # original zero-based block index for evaluation provenance.
            for source_index, block in enumerate(blocks):
                offset = 0
                for ids in tokenize_source_blocks(self.backbone.tokenizer, [block],
                                                   max_block_tokens=self.write_block_tokens):
                    state = self.write_block(state, ids, key_observer=key_observer,
                        source_block_index=source_index, chunk_token_offset=offset)
                    offset += len(ids)
                    if trace is not None:
                        trace.observe(state, source_index)
            return state
        chunks = tokenize_source_blocks(self.backbone.tokenizer, blocks,
                                        max_block_tokens=self.write_block_tokens)
        for ids in chunks:
            state = self.write_block(state, ids)
        return state

    def _loss(self, hidden: Tensor, targets: tuple[int, ...]) -> Tensor:
        if len(hidden) != len(targets) or not targets:
            raise ValueError("prediction positions and nonempty targets must align")
        gold = torch.tensor(targets, dtype=torch.long, device=hidden.device)
        losses = []
        for start in range(0, len(gold), self.lm_head_chunk_tokens):
            stop = start + self.lm_head_chunk_tokens
            selected_gold = gold[start:stop]

            def score(positions, selected_gold=selected_gold):
                return F.cross_entropy(self.backbone.logits(positions), selected_gold, reduction="sum")

            positions = hidden[start:stop]
            losses.append(checkpoint(score, positions, use_reentrant=False)
                          if torch.is_grad_enabled() else score(positions))
        result = torch.stack(losses).sum()
        if not bool(torch.isfinite(result)):
            raise FloatingPointError("nonfinite token loss")
        return result

    def score_tokens(self, state: MemoryState, prefix_ids, target_ids, *, prompt_scope="prompt_hits") -> LossResult:
        prefix, targets = tuple(prefix_ids), tuple(target_ids)
        if not prefix or not targets:
            raise ValueError("teacher forcing requires a nonempty prefix and targets")
        inputs = prefix + targets[:-1]
        output, read = self._forward(state, inputs)
        loss_sum = self._loss(output.hidden[len(prefix) - 1:], targets)
        return LossResult(loss_sum, len(targets), state, {
            "input_tokens": len(inputs), "target_tokens": len(targets),
            "hit_positions": int(read.hits.sum().detach()),
            **self._read_metrics(read),
            "read_scopes": read_scopes(read, len(prefix) - 1, len(targets), prompt_scope=prompt_scope),
        })

    @staticmethod
    def _read_metrics(read: ReadResult) -> dict:
        result = {}
        for name in ("precap_ratio", "query_norms", "state_frobenius"):
            value = read.diagnostics.get(name)
            if torch.is_tensor(value) and value.numel():
                hit_value = value[read.hits]
                if hit_value.numel():
                    result[name + "_mean"] = float(hit_value.detach().mean())
                    result[name + "_max"] = float(hit_value.detach().max())
        ratio = read.diagnostics.get("precap_ratio")
        if torch.is_tensor(ratio) and bool(read.hits.any()):
            result["cap_ratio_above_one_fraction"] = float((ratio[read.hits].detach() > 1).float().mean())
        return result

    def qa_loss(self, record: dict) -> LossResult:
        blocks, question = record.get("source_blocks"), record.get("question")
        if not isinstance(blocks, list) or any(not isinstance(block, str) for block in blocks):
            raise ValueError("QA source_blocks must be a list of strings")
        if not isinstance(question, dict):
            raise ValueError("QA question must be a structured object")
        monitor = TrainingKeyCosines(self, record) if record.get("split") == "train" else None
        state = self.write_sources(blocks, key_observer=monitor.observe_write) if monitor else self.write_sources(blocks)
        encoded = self.qa_layout(question)
        result = self.score_tokens(state, encoded["prompt_ids"], encoded["target_ids"])
        return LossResult(result.loss_sum, result.target_tokens, state,
                          {"kind": "qa", **result.metrics, **self.memory.state_statistics(state),
                           **({"same_row_key_cosine": monitor.summary()} if monitor else {})})

    def qa_layout(self, question: dict) -> dict:
        prompt = question_prompt(self.backbone.tokenizer, question.get("question"), arm=self.readout_arm)
        return encode_target(self.backbone.tokenizer, prompt,
            target_text(question, arm=self.readout_arm), arm=self.readout_arm)

    def raw_loss(self, record: dict) -> LossResult:
        episode = record.get("episode")
        if not isinstance(episode, dict):
            raise ValueError("raw record requires an episode object")
        plan = plan_raw_episode(episode, prediction_block_tokens=record.get("prediction_block_tokens", 512),
                                prefix_tokens=record.get("prefix_tokens", 128))
        state, losses, target_count, scored_blocks = self.memory.empty(), [], 0, 0
        read_metrics = []
        monitor = TrainingKeyCosines(self, record) if record.get("split") == "train" else None
        for index, chunk in enumerate(plan):
            if chunk["scored"]:
                prefix = chunk["prefix_ids"] or (self.backbone.eos,)
                # Score before writing the current block, including its first
                # target token. Targets are never exposed to the writer early.
                result = self.score_tokens(state, prefix, chunk["target_ids"], prompt_scope="prefix_hits")
                losses.append(result.loss_sum)
                target_count += result.target_tokens
                scored_blocks += 1
                read_metrics.append(result.metrics)
            if index + 1 < len(plan):
                ids = chunk["target_ids"]
                for start in range(0, len(ids), self.write_block_tokens):
                    chunk_ids = ids[start:start + self.write_block_tokens]
                    if monitor is None:
                        state = self.write_block(state, chunk_ids)
                    else:
                        state = self.write_block(state, chunk_ids, key_observer=monitor.observe_write,
                                                 source_block_index=index, chunk_token_offset=start)
        if not target_count:
            raise ValueError("raw episode contains no scored continuation")
        return LossResult(torch.stack(losses).sum(), target_count, state,
            {"kind": "raw", "target_tokens": target_count, "scored_blocks": scored_blocks,
             **self.memory.state_statistics(state),
             **({"same_row_key_cosine": monitor.summary()} if monitor else {}),
             "read_scopes": merge_read_scopes(row["read_scopes"] for row in read_metrics)})

    def loss(self, record: dict) -> LossResult:
        kind = record.get("kind")
        if kind == "qa":
            return self.qa_loss(record)
        if kind == "raw":
            return self.raw_loss(record)
        raise ValueError("training records must have kind='qa' or kind='raw'")

    @torch.no_grad()
    def generate(self, state: MemoryState, question: dict, *, max_new_tokens: int = 256,
                 use_cache: bool = True) -> dict:
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        public_question = question.get("question") if isinstance(question, dict) else question
        ids = list(self.backbone.ids(question_prompt(self.backbone.tokenizer, public_question, arm=self.readout_arm)))
        if not ids:
            raise ValueError("generation prompt is empty")
        generated, cache, pool_state = [], None, None
        for step in range(max_new_tokens):
            current = ids if not use_cache or step == 0 else ids[-1:]
            output, read = self._forward(state, current, all_ids=ids,
                pool_state=pool_state if use_cache else None,
                cache=cache if use_cache else None, use_cache=use_cache)
            cache, pool_state = output.cache, read.pool_state
            token = int(self.backbone.logits(output.hidden[-1:]).argmax(-1))
            generated.append(token)
            if token == self.backbone.eos:
                break
            ids.append(token)
        return {"token_ids": generated,
                "text": self.backbone.tokenizer.decode(generated, skip_special_tokens=True),
                "stopped_on_eos": generated[-1] == self.backbone.eos}


def plan_raw_episode(episode: dict, *, prediction_block_tokens: int = 512,
                     prefix_tokens: int = 128) -> list[dict[str, Any]]:
    """Original-token chronological plan; a whole first article warms streams."""
    if type(prediction_block_tokens) is not int or not 1 <= prediction_block_tokens <= 512:
        raise ValueError("prediction_block_tokens must be in 1..512")
    if type(prefix_tokens) is not int or not 1 <= prefix_tokens <= 128:
        raise ValueError("prefix_tokens must be in 1..128")
    kind, articles = episode.get("kind"), episode.get("articles")
    if kind not in ("document", "event_stream") or not isinstance(articles, list):
        raise ValueError("raw episode must be a document or event_stream with articles")
    if (kind == "document" and len(articles) != 1) or (kind == "event_stream" and len(articles) < 2):
        raise ValueError("invalid number of raw articles")
    chunks = []
    for article_index, article in enumerate(articles):
        ids = article.get("token_ids") if isinstance(article, dict) else None
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("articles require nonempty original integer token_ids")
        for start in range(0, len(ids), prediction_block_tokens):
            chunks.append({"article_index": article_index, "token_start": start,
                "target_ids": tuple(ids[start:start + prediction_block_tokens]),
                "prefix_ids": tuple(ids[max(0, start - prefix_tokens):start]),
                "scored": article_index > 0 if kind == "event_stream" else start > 0})
    if not any(chunk["scored"] for chunk in chunks):
        raise ValueError("raw episode has no scored continuation after warmup")
    return chunks

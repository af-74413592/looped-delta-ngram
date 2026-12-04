from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import is_dataclass, replace
import hashlib
import json
import math
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...common.text import ENCODING_PREFIX

EPISODE_SCHEMA = "raw_lm_episode"
UPDATE_SCHEMA = "raw_lm_update"
PREDICTION_BLOCK_TOKENS = 512
PREFIX_TOKENS = 128
WRITE_BLOCK_TOKENS = 128


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _positive_integer(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in 1..{maximum}")


def _validate_lm_head_chunk_tokens(value):
    if value is not None:
        _positive_integer(value, "lm_head_chunk_tokens", PREDICTION_BLOCK_TOKENS)


def plan_episode(episode, *, prediction_block_tokens=PREDICTION_BLOCK_TOKENS,
                 prefix_tokens=PREFIX_TOKENS, write_block_tokens=WRITE_BLOCK_TOKENS,
                 expected_split="train"):
    """Validate a TRAIN episode and return source-only chronological actions.

Schema: {schema, id, group_id, split='train', kind='document'|'event_stream',
articles: [{id, token_ids: [nonnegative integer, ...]}]}. Optional per-article
token_ids_sha256 binds the canonical token list. Article/episode identities
are metadata only; no identity is inserted into the LM input or memory.
"""
    _positive_integer(prediction_block_tokens, "prediction_block_tokens", 512)
    _positive_integer(prefix_tokens, "prefix_tokens", 128)
    _positive_integer(write_block_tokens, "write_block_tokens", 128)
    if not isinstance(episode, Mapping) or episode.get("schema") != EPISODE_SCHEMA:
        raise ValueError("versioned raw LM episode required")
    if expected_split not in ("train", "val", "test") or episode.get("split") != expected_split:
        raise ValueError("raw LM episode differs from the required " + expected_split + " split")
    if any(not isinstance(episode.get(key), str) or not episode[key].strip()
           for key in ("id", "group_id")):
        raise ValueError("raw LM episode requires nonblank id and group_id")
    kind, articles = episode.get("kind"), episode.get("articles")
    if (kind not in ("document", "event_stream") or not isinstance(articles, list)
            or (kind == "document" and len(articles) != 1)
            or (kind == "event_stream" and len(articles) < 2)):
        raise ValueError("document requires one article; event_stream requires at least two")
    identities, chunks = set(), []
    for article_index, article in enumerate(articles):
        if not isinstance(article, Mapping):
            raise ValueError("raw LM article must be a mapping")
        identity, ids = article.get("id"), article.get("token_ids")
        if not isinstance(identity, str) or not identity.strip() or identity in identities:
            raise ValueError("raw LM article identities must be nonblank and unique")
        identities.add(identity)
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("raw LM articles require original nonnegative integer token IDs")
        token_hash = canonical(ids)
        if article.get("token_ids_sha256", token_hash) != token_hash:
            raise ValueError("raw LM article token identity changed")
        for start in range(0, len(ids), prediction_block_tokens):
            end = min(start + prediction_block_tokens, len(ids))
            chunks.append({"article_index": article_index, "article_id": identity,
                "article_token_start": start, "article_token_end": end,
                "article_token_sha256": token_hash,
                "target_ids": tuple(ids[start:end]),
                "prefix_ids": tuple(ids[max(0, start - prefix_tokens):start]),
                "scored": article_index > 0 if kind == "event_stream" else start > 0})
    if not any(chunk["scored"] for chunk in chunks):
        raise ValueError("raw LM episode has no scored continuation after warmup")
    for index, chunk in enumerate(chunks):
        chunk["prediction_block_index"] = index
        chunk["write_after_score"] = index + 1 < len(chunks)
        chunk["actual_write_chunks"] = (math.ceil(len(chunk["target_ids"]) / write_block_tokens)
                                         if chunk["write_after_score"] else 0)
    return chunks


def _boundary_token(runner, requested):
    if requested is not None:
        if type(requested) is not int or requested < 0:
            raise ValueError("bos_token_id must be a nonnegative integer")
        return requested, "explicit_bos_token_id"
    tokenizer = runner.pilot.tokenizer
    for name in ("bos_token_id", "eos_token_id"):
        token = getattr(tokenizer, name, None)
        if type(token) is int and token >= 0:
            return token, "tokenizer_bos" if name == "bos_token_id" else "tokenizer_eos_as_bos_fallback"
    token = getattr(runner.pilot, "eos", None)
    if type(token) is int and token >= 0:
        return token, "pilot_eos_as_bos_fallback"
    raise ValueError("article-initial prediction needs an explicit BOS or EOS boundary token")


def _score_lm_head_chunk(runner, hidden, gold, *, record_top1):
    """Checkpoint one full-vocabulary loss slice, without shortening context.

Each invocation binds its own gold slice and diagnostic counter. Backward
replay cannot count its top1 tokens twice, including inside the outer reader
checkpoint. Only the small hidden slice is a checkpoint input; logits and
cross-entropy intermediates are recomputed independently for this slice.
"""
    calls, correct = 0, 0

    def score(positions, gold=gold):
        nonlocal calls, correct
        first = calls == 0
        calls += 1
        logits = runner.pilot.logit(positions)
        if logits.shape[0] != gold.shape[0]:
            raise RuntimeError("raw LM head slice prediction positions are misaligned")
        loss = F.cross_entropy(logits, gold, reduction="sum")
        if record_top1 and first:
            correct = int((logits.detach().argmax(-1) == gold).sum())
        return loss

    loss = (checkpoint(score, hidden, use_reentrant=False, preserve_rng_state=True)
            if torch.is_grad_enabled() else score(hidden))
    return loss, correct


def _score_block(runner, state, prefix, targets, *, checkpoint_reader,
                 lm_head_chunk_tokens=None):
    """Score unchanged state; bind each closure to this exact block snapshot."""
    _validate_lm_head_chunk_tokens(lm_head_chunk_tokens)
    # The final gold target is not an input token; all other target inputs are
    # ordinary causal teacher forcing. Neither prefix nor targets are written.
    ids, targets = tuple(prefix) + tuple(targets[:-1]), tuple(targets)
    residual = runner.native(state, ids)
    gold = torch.tensor(targets, dtype=torch.long, device=runner.pilot.device)
    calls, diagnostics = 0, {}

    def score(residual=residual, ids=ids, gold=gold, prefix_length=len(prefix)):
        nonlocal calls
        first = calls == 0
        calls += 1
        view = residual
        hidden, _ = runner.pilot.run_base(runner.pilot.embeddings(ids),
                                         residual=view)
        if lm_head_chunk_tokens is None:
            logits = runner.pilot.logit(hidden[prefix_length - 1:])
            if logits.shape[0] != len(targets):
                raise RuntimeError("raw continuation prediction positions are misaligned")
            loss = F.cross_entropy(logits, gold, reduction="sum")
            correct = int((logits.detach().argmax(-1) == gold).sum()) if first else 0
        else:
            predicted = hidden[prefix_length - 1:]
            if predicted.shape[0] != len(targets):
                raise RuntimeError("raw continuation prediction positions are misaligned")
            losses, correct = [], 0
            for start in range(0, len(targets), lm_head_chunk_tokens):
                end = start + lm_head_chunk_tokens
                piece, piece_correct = _score_lm_head_chunk(runner, predicted[start:end],
                    gold[start:end], record_top1=first)
                losses.append(piece)
                correct += piece_correct
            loss = torch.stack(losses).sum()
        if first:
            diagnostics.update(loss_sum=float(loss.detach()),
                top1_correct=correct,
                target_tokens=len(targets), prefix_tokens=prefix_length,
                input_tokens=len(ids))
        return loss

    loss = (checkpoint(score, use_reentrant=False, preserve_rng_state=True)
            if checkpoint_reader else score())
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("nonfinite raw LM loss")
    return loss, diagnostics


def _write_chunk(runner, state, ids, prefix_length):
    """The existing mean_slot/mean_slot write primitive, without resetting its owner state."""
    hidden, embeddings = runner.encode(ids, state)
    if hidden.requires_grad or embeddings.requires_grad:
        raise RuntimeError("raw source encoder features must retain the existing stop-gradient contract")
    features = runner.writer.excess_pool.feature_quadruples(
        hidden, runner.last_attention, prefix_length=prefix_length,
        right_window=runner.writer.config.right_window,
        dtype=runner.writer.head_embedding.weight.dtype)
    if torch.is_grad_enabled() and features.requires_grad:
        features.retain_grad()
        runner.pool_features.append(features)
    runner.pool_diagnostics.append(copy.deepcopy(runner.writer.excess_pool.last_stats))
    return runner.write_encoded_block(state, ids, hidden, embeddings,
                                      feature_quadruples=features)


def _forward_group(runner, episodes, plans, bos, *, write_block_tokens, checkpoint_reader,
                   lm_head_chunk_tokens=None):
    runner.pool_features, runner.pool_diagnostics = [], []
    encoder_prefix_tokens = len(runner.pilot.ids(ENCODING_PREFIX))
    losses, records, episode_records = [], [], []
    writes, written_tokens, measured_top1 = 0, 0, 0
    for item, plan in zip(episodes, plans):
        state, episode_writes = runner.empty(), 0
        first_record = len(records)
        for chunk in plan:
            row = {key: value for key, value in chunk.items() if key not in ("target_ids", "prefix_ids")}
            row.update(episode_id=item["id"], group_id=item["group_id"],
                state_write_calls_before_score=episode_writes,
                current_block_written_before_score=False, provided_qa_prefix=False)
            if chunk["scored"]:
                prefix = chunk["prefix_ids"] or (bos,)
                # Keep the optional call shape when disabled so state-
                # identity preflight observers can wrap the original scorer.
                options = ({"lm_head_chunk_tokens": lm_head_chunk_tokens}
                           if lm_head_chunk_tokens is not None else {})
                loss, diagnostic = _score_block(runner, state, prefix, chunk["target_ids"],
                    checkpoint_reader=checkpoint_reader, **options)
                losses.append(loss)
                row.update(diagnostic, prefix_is_article_boundary=not bool(chunk["prefix_ids"]))
                measured_top1 += diagnostic["top1_correct"]
            if chunk["write_after_score"]:
                current = chunk["target_ids"]
                for start in range(0, len(current), write_block_tokens):
                    ids = current[start:start + write_block_tokens]
                    state = _write_chunk(runner, state, ids, encoder_prefix_tokens)
                    writes += 1
                    episode_writes += 1
                    written_tokens += len(ids)
            row["state_write_calls_after_block"] = episode_writes
            records.append(row)
        episode_records.append({"id": item["id"], "group_id": item["group_id"],
            "kind": item["kind"], "articles": len(item["articles"]),
            "source_tokens": sum(len(article["token_ids"]) for article in item["articles"]),
            "target_tokens": sum(record.get("target_tokens", 0) for record in records[first_record:]),
            "source_write_calls": episode_writes, "fresh_state": True})
    return (torch.stack(losses).sum(), records, episode_records, writes,
            written_tokens, measured_top1)


def _episode_group(episode):
    episodes = [episode] if isinstance(episode, Mapping) else episode
    if not isinstance(episodes, Sequence) or isinstance(episodes, (str, bytes)) or not episodes:
        raise ValueError("raw update requires a nonempty episode or episode group")
    return episodes

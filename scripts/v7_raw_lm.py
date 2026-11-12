"""Causal raw-text writer training over the existing V7 read/write runtime.

Episodes contain frozen original token IDs, never QA targets. A document warms
memory with its first prediction block. An event stream warms with its whole
first article. Later blocks are scored before any of their tokens are written.
The final prediction block is not written. Reader graphs may be checkpointed;
the functional memory state and the complete write chain are never detached.
"""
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

from train_v4_e01 import ENCODING_PREFIX

EPISODE_SCHEMA = "v7_raw_lm_episode_v1"
UPDATE_SCHEMA = "v7_raw_lm_update_v1"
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


class _NoRepeatedReadStats:
    """Use identical gate math during checkpoint replay without counting twice."""
    def __init__(self, gate):
        self.gate = gate

    def parameters(self, *args, **kwargs):
        return self.gate.parameters(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.gate(*args, **{**kwargs, "record_stats": False})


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
        if not first and is_dataclass(residual) and hasattr(residual, "gate"):
            view = replace(residual, gate=_NoRepeatedReadStats(residual.gate))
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
    """The existing V6/V7 write primitive, without resetting its owner state."""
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
                # Keep the legacy call shape when disabled so existing state-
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


def raw_train_update(runner, optimizer, episode, *, arm=None, loss_weight=1.0,
                     clip_norm=1.0, prediction_block_tokens=PREDICTION_BLOCK_TOKENS,
                     prefix_tokens=PREFIX_TOKENS, bos_token_id=None,
                     checkpoint_reader=True, lm_head_chunk_tokens=None):
    """One optimizer update for one raw episode or a group of raw episodes.

All unweighted token losses are summed before a single group normalization
and backward. ``loss_weight`` affects that objective, not measured CE or its
token count. Independent episodes get independent empty states. Scoring uses
the runner's original reader in both arms with no gold Recall/chat prefix.
An optional LM-head chunk width splits only independent target-position loss
computation; the backbone context, write chronology and state graph are intact.
"""
    _validate_lm_head_chunk_tokens(lm_head_chunk_tokens)
    if not torch.is_grad_enabled():
        raise ValueError("raw training requires gradients enabled")
    if type(checkpoint_reader) is not bool:
        raise ValueError("checkpoint_reader must be boolean")
    if (isinstance(loss_weight, bool) or not isinstance(loss_weight, (int, float))
            or not math.isfinite(loss_weight) or loss_weight < 0):
        raise ValueError("raw loss_weight must be finite and nonnegative")
    if isinstance(clip_norm, bool) or not isinstance(clip_norm, (int, float)) or not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("raw clip_norm must be finite and positive")
    readout_arm = getattr(runner, "readout_arm", None)
    if readout_arm not in ("R", "X") or (arm is not None and arm != readout_arm):
        raise ValueError("raw update must retain its runner's R/X readout arm")
    gate = runner.writer.readout_gate
    if (gate.force_open or gate.force_mixed
            or getattr(runner, "readout_condition", "normal") != "normal"):
        raise ValueError("raw training requires normal learned readout routing")
    write_block_tokens = runner.max_block_tokens
    episodes = _episode_group(episode)
    plans = [plan_episode(item, prediction_block_tokens=prediction_block_tokens,
        prefix_tokens=prefix_tokens, write_block_tokens=write_block_tokens) for item in episodes]
    if len({item["id"] for item in episodes}) != len(episodes):
        raise ValueError("one raw update cannot repeat an episode identity")
    bos, bos_origin = _boundary_token(runner, bos_token_id)
    backbone = runner.pilot.base
    if any(parameter.requires_grad or parameter.grad is not None for parameter in backbone.parameters()):
        raise ValueError("raw training requires a frozen, gradient-free backbone")
    backbone_versions = {name: parameter._version for name, parameter in backbone.named_parameters()}
    parameters = [parameter for parameter in runner.writer.parameters() if parameter.requires_grad]
    expected_ids = {id(parameter) for parameter in parameters}
    optimizer_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if not parameters or len(optimizer_ids) != len(set(optimizer_ids)) or set(optimizer_ids) != expected_ids:
        raise ValueError("raw optimizer must contain exactly the trainable writer parameters")
    token_budget = sum(len(chunk["target_ids"]) for plan in plans for chunk in plan if chunk["scored"])
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    gate.reset_stats()
    total, records, episode_records, writes, written_tokens, measured_top1 = _forward_group(
        runner, episodes, plans, bos, write_block_tokens=write_block_tokens,
        checkpoint_reader=checkpoint_reader, lm_head_chunk_tokens=lm_head_chunk_tokens)
    if sum(record.get("target_tokens", 0) for record in records) != token_budget:
        raise RuntimeError("raw LM group target accounting differs from the frozen actions")
    normalized = total * float(loss_weight) / token_budget
    if not bool(torch.isfinite(normalized)):
        raise RuntimeError("nonfinite normalized raw LM loss")
    if normalized.requires_grad:
        normalized.backward()
    if any(parameter.grad is not None for parameter in backbone.parameters()):
        raise RuntimeError("raw LM backward reached the frozen backbone")
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm))
    if not math.isfinite(norm):
        raise RuntimeError("nonfinite raw LM writer gradient")
    applied = norm > 0
    if applied:
        optimizer.step()
    if backbone_versions != {name: parameter._version for name, parameter in backbone.named_parameters()}:
        raise RuntimeError("raw LM update changed the frozen backbone")
    raw_sum = float(total.detach())
    result = {"schema": UPDATE_SCHEMA, "task_type": "raw_lm", "readout_arm": readout_arm,
        "target_tokens": token_budget, "measurement_tokens": token_budget,
        "full_token_loss_sum": raw_sum, "raw_loss_sum": raw_sum,
        "full_ce_nats_per_token": raw_sum / token_budget,
        "loss_weight": float(loss_weight), "optimization_loss_sum": raw_sum * float(loss_weight),
        "optimization_nats_per_target_token": float(normalized.detach()),
        "top1_correct_tokens": measured_top1, "teacher_forced_top1_rate": measured_top1 / token_budget,
        "optimizer_step_applied": applied, "skipped_no_gradient": not applied,
        "writer_gradient_norm_before_clip": norm, "clip_norm": float(clip_norm),
        "optimizer": type(optimizer).__name__, "backward_calls": int(normalized.requires_grad),
        "source_write_calls": writes, "source_written_tokens": written_tokens,
        "question_exposures": 0, "questions": [], "episodes": episode_records,
        "raw_blocks": records, "gate": gate.stats(),
        "seconds": time.monotonic() - started,
        "protocol": {"episode_schema": EPISODE_SCHEMA,
            "prediction_block_tokens": prediction_block_tokens, "write_block_tokens": write_block_tokens,
            "prefix_tokens": prefix_tokens, "article_boundary_token_id": bos,
            "article_boundary_token_origin": bos_origin,
            "warmup": "document first prediction block; event stream whole first article",
            "write_order": "score current prediction block, then write its <=128-token chunks; final prediction block not written",
            "context": "same-article local gold prefix and causal target prefix; article boundaries reset local context",
            "encoder_scaffolding": "existing calibrated ENCODING_PREFIX only inside runner.encode; never supervised or written",
            "address_boundaries": "existing V7 write_block addressing per actual <=128-token chunk",
            "scoring_activation_checkpointing": checkpoint_reader, "checkpoint_use_reentrant": False,
            "memory_state_detached": False, "normalization": "one weighted group token sum / total measured target tokens",
            "backbone_frozen": True, "provided_qa_or_recall_prefix": False,
            "metric_scope": "teacher-forced original-text NLL and token top1; not free-generation accuracy"}}
    if lm_head_chunk_tokens is not None:
        result["protocol"].update(lm_head_chunk_tokens=lm_head_chunk_tokens,
            lm_head_chunk_checkpointing=True,
            lm_head_chunk_scope="full-vocabulary CE over independent target positions; unchanged backbone input and prediction blocks")
    # Catch accidental graph-bearing/nonfinite diagnostics before the caller
    # persists a training row. Only detached scalars and source identities exit.
    return json.loads(json.dumps(result, allow_nan=False))


@torch.no_grad()
def raw_evaluate_episode(runner, episode, *, expected_split="val",
                         prediction_block_tokens=PREDICTION_BLOCK_TOKENS,
                         prefix_tokens=PREFIX_TOKENS, bos_token_id=None,
                         lm_head_chunk_tokens=None):
    """Score causal raw trajectories with ephemeral source memory and no update.

Validation must explicitly use its own split. Passing expected_split='train'
is supported only for an explicitly requested TRAIN diagnostic. Existing
parameter values and gradient buffers are preserved; no optimizer is used.
"""
    _validate_lm_head_chunk_tokens(lm_head_chunk_tokens)
    episodes = _episode_group(episode)
    plans = [plan_episode(item, prediction_block_tokens=prediction_block_tokens,
        prefix_tokens=prefix_tokens, write_block_tokens=runner.max_block_tokens,
        expected_split=expected_split) for item in episodes]
    if len({item["id"] for item in episodes}) != len(episodes):
        raise ValueError("one raw evaluation cannot repeat an episode identity")
    if getattr(runner, "readout_arm", None) not in ("R", "X"):
        raise ValueError("raw evaluation requires its original R/X reader")
    gate = runner.writer.readout_gate
    if (gate.force_open or gate.force_mixed
            or getattr(runner, "readout_condition", "normal") != "normal"):
        raise ValueError("raw evaluation requires normal learned readout routing")
    parameters = list(runner.writer.parameters()) + list(runner.pilot.base.parameters())
    versions = [(id(p), p._version, id(p.grad), None if p.grad is None else p.grad._version)
                for p in parameters]
    bos, origin = _boundary_token(runner, bos_token_id)
    gate.reset_stats()
    total, records, episode_records, writes, written, correct = _forward_group(
        runner, episodes, plans, bos, write_block_tokens=runner.max_block_tokens,
        checkpoint_reader=False, lm_head_chunk_tokens=lm_head_chunk_tokens)
    after = [(id(p), p._version, id(p.grad), None if p.grad is None else p.grad._version)
             for p in parameters]
    if versions != after:
        raise RuntimeError("raw evaluation changed parameters or gradient buffers")
    count = sum(record.get("target_tokens", 0) for record in records)
    value = float(total)
    if not count or not math.isfinite(value):
        raise RuntimeError("empty or nonfinite raw evaluation")
    result = {"schema": "v7_raw_lm_evaluation_v1",
        "readout_arm": runner.readout_arm, "split": expected_split,
        "raw_loss_sum": value, "full_token_loss_sum": value,
        "target_tokens": count, "measurement_tokens": count,
        "full_ce_nats_per_token": value / count, "top1_correct_tokens": correct,
        "teacher_forced_top1_rate": correct / count, "source_write_calls": writes,
        "source_written_tokens": written, "episodes": episode_records, "raw_blocks": records,
        "optimizer_steps": 0, "parameters_and_gradients_unchanged": True,
        "target_write_policy": "predict then write except final prediction block; source-only ephemeral memory",
        "prediction_block_tokens": prediction_block_tokens, "write_block_tokens": runner.max_block_tokens,
        "prefix_tokens": prefix_tokens, "article_boundary_token_id": bos,
        "article_boundary_token_origin": origin, "provided_qa_or_recall_prefix": False,
        "metric_scope": "teacher-forced original-text NLL; not free-generation accuracy"}
    if lm_head_chunk_tokens is not None:
        result.update(lm_head_chunk_tokens=lm_head_chunk_tokens,
                      lm_head_chunk_checkpointing=False)
    return json.loads(json.dumps(result, allow_nan=False))

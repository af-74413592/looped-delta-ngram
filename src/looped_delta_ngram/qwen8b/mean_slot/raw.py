"""Clean Qwen3-8B raw continuation using the frozen 512-token prediction and 128-token write schedule."""
from __future__ import annotations

import json
import math
import time

import torch

from . import raw_core as raw
from ...compat.mean_slot_checkpoint import raw_episode


def require_clean_runner(runner, arm=None):
    if (getattr(runner, "readout_mode", None) != "mean_slot"
            or getattr(runner, "readout_condition", None) != "normal"
            or hasattr(runner.writer, "readout_gate")
            or runner.readout_arm not in ("R", "X") or arm not in (None, runner.readout_arm)):
        raise ValueError("requires a Mean-Slot exact-row runner with the requested R/X arm")


def _raw_group(runner, episode, *, split, prediction_block_tokens, prefix_tokens,
               bos_token_id, checkpoint_reader, lm_head_chunk_tokens):
    raw._validate_lm_head_chunk_tokens(lm_head_chunk_tokens)
    episodes = [raw_episode(item) for item in raw._episode_group(episode)]
    plans = [raw.plan_episode(item, expected_split=split, prediction_block_tokens=prediction_block_tokens,
                              prefix_tokens=prefix_tokens, write_block_tokens=runner.max_block_tokens)
             for item in episodes]
    if len({item["id"] for item in episodes}) != len(episodes):
        raise ValueError("raw episodes must have distinct identities")
    count = sum(len(block["target_ids"]) for plan in plans for block in plan if block["scored"])
    bos, origin = raw._boundary_token(runner, bos_token_id)
    total, blocks, observations, writes, written, correct = raw._forward_group(
        runner, episodes, plans, bos, write_block_tokens=runner.max_block_tokens,
        checkpoint_reader=checkpoint_reader, lm_head_chunk_tokens=lm_head_chunk_tokens)
    if not count or count != sum(block.get("target_tokens", 0) for block in blocks):
        raise RuntimeError("raw target count differs from the frozen episode plans")
    value = float(total.detach())
    if not math.isfinite(value):
        raise RuntimeError("nonfinite raw continuation CE")
    result = {"readout_arm": runner.readout_arm, "readout": "mean_slot", "split": split,
              "raw_loss_sum": value, "full_token_loss_sum": value, "target_tokens": count,
              "measurement_tokens": count, "full_ce_nats_per_token": value / count,
              "top1_correct_tokens": correct, "teacher_forced_top1_rate": correct / count,
              "source_write_calls": writes, "source_written_tokens": written, "raw_blocks": blocks,
              "episodes": observations, "prediction_block_tokens": prediction_block_tokens,
              "prefix_tokens": prefix_tokens, "write_block_tokens": runner.max_block_tokens,
              "article_boundary_token_id": bos, "article_boundary_token_origin": origin,
              "provided_qa_or_recall_prefix": False, "lm_head_chunk_tokens": lm_head_chunk_tokens,
              "target_write_policy": "predict before writing each nonfinal block"}
    return total, result


def _versions(parameters):
    return [(p._version, id(p.grad), None if p.grad is None else p.grad._version) for p in parameters]


def raw_train_update(runner, optimizer, episode, *, arm=None, loss_weight=1., clip_norm=1.,
                     prediction_block_tokens=raw.PREDICTION_BLOCK_TOKENS, prefix_tokens=raw.PREFIX_TOKENS,
                     bos_token_id=None, checkpoint_reader=True, lm_head_chunk_tokens=None):
    require_clean_runner(runner, arm)
    if (not torch.is_grad_enabled() or type(checkpoint_reader) is not bool
            or type(loss_weight) not in (float, int) or not math.isfinite(loss_weight) or loss_weight < 0
            or type(clip_norm) not in (float, int) or not math.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError("invalid clean raw training configuration")
    base = list(runner.pilot.base.parameters())
    if any(p.requires_grad or p.grad is not None for p in base):
        raise ValueError("raw training requires a frozen backbone")
    before = _versions(base)
    parameters = [p for p in runner.writer.parameters() if p.requires_grad]
    optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if not parameters or len(optimized) != len(set(optimized)) or set(optimized) != set(map(id, parameters)):
        raise ValueError("optimizer must contain exactly the trainable writer parameters")
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    total, result = _raw_group(runner, episode, split="train", prediction_block_tokens=prediction_block_tokens,
        prefix_tokens=prefix_tokens, bos_token_id=bos_token_id, checkpoint_reader=checkpoint_reader,
        lm_head_chunk_tokens=lm_head_chunk_tokens)
    objective = total * loss_weight / result["target_tokens"]
    if not bool(torch.isfinite(objective)):
        raise RuntimeError("nonfinite normalized raw objective")
    if objective.requires_grad:
        objective.backward()
    if before != _versions(base):
        raise RuntimeError("raw backward affected the frozen backbone")
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=True))
    if norm > 0:
        optimizer.step()
    result.update(schema="mean_slot_raw_update", task_type="raw_lm", optimizer_step_applied=norm > 0,
                  skipped_no_gradient=norm == 0, writer_gradient_norm_before_clip=norm,
                  optimization_loss_sum=result["raw_loss_sum"] * loss_weight,
                  optimization_nats_per_target_token=float(objective.detach()), loss_weight=loss_weight,
                  optimizer=type(optimizer).__name__, clip_norm=clip_norm, backward_calls=int(objective.requires_grad),
                  questions=[], question_exposures=0, seconds=time.monotonic() - started)
    return json.loads(json.dumps(result, allow_nan=False))


@torch.no_grad()
def raw_evaluate_episode(runner, episode, *, expected_split="val", prediction_block_tokens=raw.PREDICTION_BLOCK_TOKENS,
                         prefix_tokens=raw.PREFIX_TOKENS, bos_token_id=None, lm_head_chunk_tokens=None):
    require_clean_runner(runner)
    if expected_split not in ("val", "train"):
        raise ValueError("raw validation accepts VAL or an explicit TRAIN diagnostic")
    parameters = list(runner.writer.parameters()) + list(runner.pilot.base.parameters())
    before = _versions(parameters)
    _, result = _raw_group(runner, episode, split=expected_split, prediction_block_tokens=prediction_block_tokens,
        prefix_tokens=prefix_tokens, bos_token_id=bos_token_id, checkpoint_reader=False,
        lm_head_chunk_tokens=lm_head_chunk_tokens)
    if before != _versions(parameters):
        raise RuntimeError("raw evaluation changed parameters or gradients")
    result.update(schema="mean_slot_raw_evaluation", optimizer_steps=0, parameters_and_gradients_unchanged=True)
    return result

"""Train V7 R/X from scratch on separately frozen formal V7 inputs.

QA uses the V6 full-target update and validation selection rules. An optional
frozen joint stream adds causal original-text updates with separate accounting
and heldout NLL. V7 supplies the runner, state checks and diagnostics. This entry
point does not deploy, launch other processes or tune soft reads.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path
import random
import signal
import sys
import time
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch

import eval_v6_readout as readout
import train_v5_curriculum as v5
import train_v6_curriculum as v6
from train_v5_curriculum import (append, canonical, dump, file_sha, read_jsonl,
    rng_state, restore_rng, tensor_hash, validation_event, verify_selection_resume)
from v6_readout_contract import instruction, validate_arm
from v7_readout import (adapt_evaluator, scoring_contract, memory_role_metadata,
    summarize_memory_roles)
from v7_text_contract import text_contract
from v7_curriculum_inputs import (STAGE_UPDATES, QUESTIONS_PER_UPDATE, PROTOCOL_SEED,
    VALIDATION_SCHEMA as INPUT_VALIDATION_SCHEMA, load_frozen_inputs as load_v7_frozen_inputs, verify_validation_plan)
from v7_joint_inputs import load_joint_inputs
from v7_raw_lm import raw_train_update, raw_evaluate_episode


SCHEMA = "v7_curriculum_training_v1"
VALIDATION_SCHEMA = "v7_readout_free_generation_evaluation_v1"
# Historical fixtures may call this explicitly; main never falls back to it.
legacy_load_frozen_inputs = v6.load_frozen_inputs


def load_frozen_inputs(*args, **kwargs):
    """Keep legacy verification intact; dispatch explicitly versioned V7.5 inputs."""
    binding = json.loads(Path(kwargs["inputs_manifest"]).read_text(encoding="utf-8"))
    if binding.get("schema") == "v75_frozen_slim_inputs_v1":
        from v75_curriculum_inputs import load_frozen_inputs as load_v75
        return load_v75(*args, **kwargs)
    return load_v7_frozen_inputs(*args, **kwargs)


QUESTION_KINDS = ("memory", "common", "absent")
KEY_TYPES = ("focal_name", "relation_or_time", "other")
EARLY_ROLE_UPDATES = 2000


def _local_function(template, replacements):
    result = FunctionType(template.__code__, {**template.__globals__, **replacements},
        name=template.__name__, argdefs=template.__defaults__, closure=template.__closure__)
    result.__kwdefaults__ = copy.copy(template.__kwdefaults__)
    return result


def _gradient_norm(values):
    squared = [value.detach().float().square().sum() for value in values if value is not None]
    return float(torch.stack(squared).sum().sqrt()) if squared else 0.


def _gate_delta(before, after, *, positions, prompt_positions, prompt_hits):
    old_count, new_count = before["matched_read_positions"], after["matched_read_positions"]
    matched = new_count - old_count
    if not 0 <= matched <= positions:
        raise RuntimeError("per-question gate count changed outside the actual teacher-forced read positions")
    def weighted_delta(field):
        if ((old_count and before.get(field) is None) or (new_count and after.get(field) is None)):
            raise RuntimeError("matched reads are missing the actual gate statistic: " + field)
        return (after.get(field) or 0.) * new_count - (before.get(field) or 0.) * old_count
    opening = weighted_delta("mean_opening")
    return {"positions": positions, "matched_positions": matched,
        "hit_rate": matched / positions if positions else None,
        "prompt_positions": prompt_positions, "prompt_matched_positions": prompt_hits,
        "gamma_sum": opening, "gamma_mean": opening / matched if matched else None,
        "closed_positions": int(round(weighted_delta("closed_fraction"))),
        "fully_open_positions": int(round(weighted_delta("fully_open_fraction"))),
        "scope": "actual question teacher-forced forward: prompt plus target prefix; source writes excluded"}


def build_runner(config):
    from v7_runtime import build_runner as construct
    return construct(config)


def v7_protocol_contract(config=None):
    from v7_runtime import v7_protocol_contract as contract
    config = config or {}
    feature = config.get("next_token_feature", "none")
    if config.get("write_mode", "learned_simplex") == "learned_simplex" and feature == "none":
        return contract()
    return contract(write_mode=config.get("write_mode", "learned_simplex"),
        fixed_ema_alpha=config.get("fixed_ema_alpha", .99), next_token_feature=feature)


def pool_state_receipt(writer, contract):
    from v6_runtime import pool_state_receipt as receipt
    return receipt(writer, contract)


def json_snapshot(value):
    """Copy runtime diagnostics without retaining graphs or accepting NaNs."""
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def protocol_receipt(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha(path)}


def normal_gate(runner):
    gate = runner.writer.readout_gate
    if (gate.force_open or gate.force_mixed
            or getattr(runner, "readout_condition", "normal") != "normal"):
        raise ValueError("V7 training and checkpoint selection require normal routing and learned gamma")
    return gate


def initialization_receipt(runner):
    from v7_runtime import (INITIALIZATION_SCHEMA, WRITE_SEMANTICS, WRITE_BUDGET_SCHEMA,
        TEMPERATURE_FLOOR, GATE_INITIAL_PROBABILITIES)
    receipt = json_snapshot(runner.memory.initialization_receipt)
    if receipt.get("write_mode") == "fixed_bias_corrected_ema":
        from v7_runtime import FIXED_EMA_INITIALIZATION_SCHEMA, FIXED_EMA_WRITE_SEMANTICS
        feature = getattr(runner.memory, "next_token_feature", "none")
        expected_schema = FIXED_EMA_INITIALIZATION_SCHEMA
        if feature == "first_input_then_output":
            from v7_runtime import V75_INITIALIZATION_SCHEMA, NEXT_TOKEN_SEMANTICS
            expected_schema = V75_INITIALIZATION_SCHEMA
            projection = getattr(runner.writer, "next_token_projection", None)
            config = runner.writer.config
            expected_parameters = (config.hidden_size + 1) * config.writer_width
            if (receipt.get("next_token_feature") != feature
                    or receipt.get("next_token_semantics") != NEXT_TOKEN_SEMANTICS
                    or type(receipt.get("next_token_added_parameters")) is not int
                    or receipt["next_token_added_parameters"] != expected_parameters
                    or not isinstance(projection, torch.nn.Linear)
                    or projection.in_features != config.hidden_size + 1
                    or projection.out_features != config.writer_width
                    or projection.bias is not None
                    or not projection.weight.requires_grad
                    or bool(torch.count_nonzero(projection.weight.detach()))):
                raise ValueError("V7.5 runtime did not preserve its zero-initialized target-only projection")
        elif (feature != "none" or "next_token_feature" in receipt
                or "next_token_semantics" in receipt or "next_token_added_parameters" in receipt
                or hasattr(runner.writer, "next_token_projection")):
            raise ValueError("fixed EMA runtime has inconsistent next-token feature initialization")
        head = runner.writer.gate_head[-1]
        if (receipt.get("schema") != expected_schema
                or receipt.get("fixed_ema_alpha") != .99
                or receipt.get("gate_output_order") != ["score"]
                or head.out_features != 1 or tuple(head.weight.shape[:1]) != (1,)
                or receipt.get("write_budget_schema") != WRITE_BUDGET_SCHEMA
                or receipt.get("temperature_floor") != TEMPERATURE_FLOOR
                or any(receipt.get(key) != value for key, value in FIXED_EMA_WRITE_SEMANTICS.items())
                or receipt.get("seed") != PROTOCOL_SEED
                or receipt.get("legacy_gate_output_preserved_as") != "independent_score"
                or receipt.get("old_v7_checkpoint_compatible") is not False
                or receipt.get("all_v6_tensors_preserved") is not True
                or receipt.get("v6_common_sha256") != receipt.get("v7_common_sha256")
                or not receipt.get("v6_common_sha256")
                or receipt.get("v7_full_sha256") != tensor_hash(runner.writer.state_dict().items())):
            raise ValueError("fixed EMA runtime did not preserve its declared initialization")
        return receipt
    if (receipt.get("schema") != INITIALIZATION_SCHEMA
            or receipt.get("write_budget_schema") != WRITE_BUDGET_SCHEMA
            or receipt.get("temperature_floor") != TEMPERATURE_FLOOR
            or any(receipt.get(key) != value for key, value in WRITE_SEMANTICS.items())
            or receipt.get("seed") != PROTOCOL_SEED
            or receipt.get("gate_output_order") != ["alpha", "beta", "drop", "score"]
            or receipt.get("threeway_initial_probabilities") != list(GATE_INITIAL_PROBABILITIES)
            or receipt.get("threeway_weights_zero") is not True
            or receipt.get("legacy_gate_output_preserved_as") != "independent_score"
            or receipt.get("simplex_gate_replaces_legacy_beta_behavior") is not True
            or receipt.get("old_v7_checkpoint_compatible") is not False
            or receipt.get("all_v6_tensors_preserved") is not True
            or receipt.get("v6_common_sha256") != receipt.get("v7_common_sha256")
            or not receipt.get("v6_common_sha256")
            or receipt.get("v7_full_sha256") != tensor_hash(runner.writer.state_dict().items())):
        raise ValueError("V7 runtime did not preserve the declared V6 initialization")
    return receipt


def validate_runtime_contract(contract):
    from v7_runtime import RUNTIME_SCHEMA, WRITE_SEMANTICS, WRITE_BUDGET_SCHEMA, TEMPERATURE_FLOOR
    if contract.get("write_mode") == "fixed_bias_corrected_ema":
        expected = v7_protocol_contract({"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": .99,
            "next_token_feature": contract.get("next_token_feature", "none")})
        if contract != expected:
            raise ValueError("fixed EMA runtime semantics differ from the frozen alpha=.99 contract")
        return contract
    if ("next_token_feature" in contract or "next_token_semantics" in contract
            or contract.get("schema") != RUNTIME_SCHEMA
            or contract.get("write_budget_schema") != WRITE_BUDGET_SCHEMA
            or contract.get("temperature_floor") != TEMPERATURE_FLOOR
            or any(contract.get(key) != value for key, value in WRITE_SEMANTICS.items())):
        raise ValueError("V7 runtime write semantics or budget contract differs")
    return contract


class _TrainingDiagnosticsRunner:
    """Observe each actual world write without another write or model call."""
    def __init__(self, runner):
        self.runner = runner
        self.writes = []
        self.reads = []
        self.total_target_tokens = 0
        self.objective_loss = None
        self.current_kind = None
        self.gradient_sums = {}
        self.measured_questions = 0

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def write_world(self, world):
        state = self.runner.write_world(world)
        diagnostics = json_snapshot(self.runner.last_write_diagnostics)
        if not isinstance(diagnostics, dict) or diagnostics.get("world_id") != world["id"]:
            raise RuntimeError("V7 write diagnostics do not identify the actual training world")
        self.writes.append(diagnostics)
        return state

    def layout(self, question):
        value = self.runner.layout(question)
        self.total_target_tokens += len(value[1])
        return value

    def question_loss(self, state, question, **kwargs):
        gate = self.runner.writer.readout_gate
        before = json_snapshot(gate.stats())
        loss = self.runner.question_loss(state, question, **kwargs)
        self.reads.append(_gate_delta(before, json_snapshot(gate.stats()),
            positions=loss.prompt_tokens + loss.target_tokens - 1,
            prompt_positions=loss.prompt_tokens, prompt_hits=loss.prompt_read_hits))
        self.current_kind, self.objective_loss = question["kind"], loss.loss_sum
        return loss

    def gradient_values(self, loss, parameters, *, retain_graph=False):
        gradients, norm = v5.gradient_values(loss, parameters, retain_graph=retain_graph)
        if loss is self.objective_loss:
            if self.total_target_tokens <= 0 or self.current_kind not in QUESTION_KINDS:
                raise RuntimeError("per-kind gradient observation lost the actual objective or token denominator")
            values = self.gradient_sums.setdefault(self.current_kind, [None] * len(parameters))
            for index, gradient in enumerate(gradients):
                if gradient is not None:
                    # Identical per-question normalization to the actual update.
                    # These detached buffers never replace parameter.grad.
                    value = gradient.detach() / self.total_target_tokens
                    values[index] = value.clone() if values[index] is None else values[index] + value
            self.measured_questions += 1
            self.objective_loss = None
        return gradients, norm


def summarize_update_kinds(rows, gradient_sums, total_target_tokens):
    result = {}
    for kind in QUESTION_KINDS:
        selected = [row for row in rows if row["kind"] == kind]
        tokens = sum(row["target_tokens"] for row in selected)
        loss_sum = sum(row["full_token_loss_sum"] for row in selected)
        reads = [row["read_diagnostics"] for row in selected]
        positions = sum(row["positions"] for row in reads)
        matched = sum(row["matched_positions"] for row in reads)
        gamma_sum = sum(row["gamma_sum"] for row in reads)
        norm = _gradient_norm(gradient_sums.get(kind, []))
        result[kind] = {"questions": len(selected), "target_tokens": tokens, "full_token_loss_sum": loss_sum,
            "ce_nats_per_token": loss_sum / tokens if tokens else None,
            "read_positions": positions, "matched_read_positions": matched,
            "read_hit_rate": matched / positions if positions else None,
            "prompt_read_positions": sum(row["prompt_positions"] for row in reads),
            "prompt_matched_read_positions": sum(row["prompt_matched_positions"] for row in reads),
            "gamma_sum": gamma_sum, "gamma_mean": gamma_sum / matched if matched else None,
            "gamma_closed_positions": sum(row["closed_positions"] for row in reads),
            "gamma_fully_open_positions": sum(row["fully_open_positions"] for row in reads),
            "writer_gradient_norm_before_clip": norm,
            "writer_gradient_norm_per_kind_mean_ce": norm * total_target_tokens / tokens if tokens else None,
            "gradient_denominator_target_tokens": total_target_tokens,
            "gradient_definition": "norm of the sum of this kind's actual objective gradients, divided by the full update target-token count; before joint clipping",
            "no_gradient_questions": sum(not row["writer_gradient_nonzero"] for row in selected)}
    return result


def first_500_summary(rows):
    """Summarize measured per-update values; do not invent a cross-step gradient."""
    rows = list(rows)
    if len(rows) > 500 or [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("first-500 report requires consecutive updates starting at one")
    qa_rows = [row for row in rows if row.get("update_kind", "qa") == "qa"]
    by_kind = {}
    for kind in QUESTION_KINDS:
        values = [row["by_kind"][kind] for row in qa_rows]
        sums = {key: sum(row[key] for row in values) for key in ("questions", "target_tokens", "full_token_loss_sum",
            "read_positions", "matched_read_positions", "prompt_read_positions", "prompt_matched_read_positions",
            "gamma_sum", "gamma_closed_positions", "gamma_fully_open_positions", "no_gradient_questions")}
        norms = [row["writer_gradient_norm_before_clip"] for row in values]
        by_kind[kind] = {**sums, "ce_nats_per_token": sums["full_token_loss_sum"] / sums["target_tokens"] if sums["target_tokens"] else None,
            "read_hit_rate": sums["matched_read_positions"] / sums["read_positions"] if sums["read_positions"] else None,
            "gamma_mean": sums["gamma_sum"] / sums["matched_read_positions"] if sums["matched_read_positions"] else None,
            "updates_with_questions": sum(row["questions"] > 0 for row in values),
            "update_gradient_norm_mean": sum(norms) / len(norms) if norms else None,
            "update_gradient_norm_rms": math.sqrt(sum(value * value for value in norms) / len(norms)) if norms else None,
            "update_gradient_norm_max": max(norms) if norms else None}
    return {"schema": "v7_first_500_kind_training_diagnostics_v1", "requested_updates": 500,
        "observed_updates": len(rows), "status": "complete" if len(rows) == 500 else "partial",
        "observed_qa_updates": len(qa_rows), "observed_raw_updates": len(rows) - len(qa_rows),
        "gradient_update_denominator": "QA updates within the first 500 optimizer attempts; raw updates excluded",
        "by_kind": by_kind, "gradient_scope": "mean/RMS/max of measured per-update kind-gradient norms; not a summed gradient across changing parameter versions",
        "read_scope": "teacher-forced question forward only; includes prompt and target prefix; gamma conditioned on matched positions"}


def write_first_500_report(out, rows, *, arm, contract):
    report = {**first_500_summary(rows), "readout_arm": arm,
        "method_contract_sha256": canonical(contract)}
    dump(Path(out) / "first_500_updates.json", report)
    return report


def _teacher_forced_role_metric(rows):
    observed = [row["format_diagnostics"]["answer_tokens"] for row in rows
                if "answer_tokens" in row.get("format_diagnostics", {})]
    tokens = sum(value["tokens"] for value in observed)
    correct = sum(value["top1_correct"] for value in observed)
    all_correct = sum(value["all_top1_correct"] for value in observed)
    loss_sum = sum(value["loss_sum"] for value in observed)
    return {"questions": len(rows), "measured_questions": len(observed),
        "answer_tokens": tokens, "teacher_forced_answer_top1_correct_tokens": correct,
        "teacher_forced_answer_top1_rate": correct / tokens if tokens else None,
        "teacher_forced_answer_all_top1_correct_questions": all_correct,
        "teacher_forced_answer_all_top1_rate": all_correct / len(observed) if observed else None,
        "answer_loss_sum": loss_sum, "teacher_forced_answer_ce_nats_per_token": loss_sum / tokens if tokens else None}


def summarize_training_memory_roles(rows):
    return {"schema": "v7_memory_role_teacher_forced_v1",
        "metric_scope": "actual training forward, conditioned on gold target prefix; R answer sees gold Recall; answer tokens exclude EOS; these are not free-generation accuracy",
        **summarize_memory_roles(rows, _teacher_forced_role_metric)}


def merge_probability_distributions(values):
    """Pool real event counts and moments; never average per-write quantiles."""
    values = list(values)
    count = sum(value["count"] for value in values)
    nonempty = [value for value in values if value["count"]]
    mean = sum(value["count"] * value["mean"] for value in nonempty) / count if count else None
    variance = (max(0., sum(value["count"] * (value["std"] ** 2 + value["mean"] ** 2)
        for value in nonempty) / count - mean ** 2) if count else None)
    histograms = [value for value in values if isinstance(value.get("histogram_counts"), list)]
    edges = histograms[0]["histogram_bin_edges"] if histograms else None
    if histograms and any(value["histogram_bin_edges"] != edges
            or len(value["histogram_counts"]) != len(edges) + 1
            or sum(value["histogram_counts"]) != value["count"]
            for value in histograms):
        raise ValueError("gate-event histogram bins or counts changed")
    complete = len(histograms) == len(values) and bool(values)
    return {"count": count, "mean": mean, "std": None if variance is None else math.sqrt(variance),
        "histogram_bin_edges": edges if complete else None,
        "histogram_counts": [sum(value["histogram_counts"][i] for value in histograms)
            for i in range(len(edges) + 1)] if complete else None,
        "pooled_quantiles": None,
        "distribution_scope": "pooled event moments and fixed-bin histogram; individual-write quantiles are not pooled"}


def summarize_key_gate_distributions(writes):
    writes = list(writes)
    measured = [row["gate_by_key_type"] for row in writes if "gate_by_key_type" in row]
    return {"schema": "v7_key_type_gate_distribution_v1", "writes": len(writes),
        "measured_writes": len(measured),
        "status": "complete" if measured and len(measured) == len(writes) else "partial" if measured else "unmeasured",
        "scope": "actual collision-resolved writer events before budget pruning; each scheduled question's actual write counts once",
        "groups": {key: {gate: merge_probability_distributions(row[key][gate] for row in measured)
            for gate in ("alpha", "beta", "drop")} for key in KEY_TYPES}}


def _merge_teacher_forced_role_metrics(values):
    sums = {key: sum(value[key] for value in values) for key in ("questions", "measured_questions",
        "answer_tokens", "teacher_forced_answer_top1_correct_tokens",
        "teacher_forced_answer_all_top1_correct_questions", "answer_loss_sum")}
    tokens, questions = sums["answer_tokens"], sums["measured_questions"]
    return {**sums,
        "teacher_forced_answer_top1_rate": sums["teacher_forced_answer_top1_correct_tokens"] / tokens if tokens else None,
        "teacher_forced_answer_all_top1_rate": sums["teacher_forced_answer_all_top1_correct_questions"] / questions if questions else None,
        "teacher_forced_answer_ce_nats_per_token": sums["answer_loss_sum"] / tokens if tokens else None}


def early_role_record(row):
    return {"step": row["step"], "memory_role_metrics": row.get("memory_role_metrics"),
        "gate_by_key_type": row.get("gate_by_key_type")}


def first_2000_slot_retention_summary(rows):
    rows = list(rows)
    if len(rows) > EARLY_ROLE_UPDATES or [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("first-2000 role report requires consecutive updates starting at one")
    roles = [row["memory_role_metrics"] for row in rows if row.get("memory_role_metrics") is not None]
    gates = [row["gate_by_key_type"] for row in rows if row.get("gate_by_key_type") is not None]
    grouped = {}
    for group in ("by_memory_role", "by_actual_memory_role", "retain_by_writes_after_eviction"):
        keys = sorted({key for report in roles for key in report[group]})
        grouped[group] = {key: _merge_teacher_forced_role_metrics(
            [report[group][key] for report in roles if key in report[group]]) for key in keys}
    total_writes = sum(report["writes"] for report in gates)
    measured_writes = sum(report["measured_writes"] for report in gates)
    return {"schema": "v7_first_2000_slot_retention_diagnostics_v1", "requested_updates": EARLY_ROLE_UPDATES,
        "observed_updates": len(rows), "status": "complete" if len(rows) == EARLY_ROLE_UPDATES else "partial",
        "role_measured_updates": len(roles), "gate_measured_updates": sum(report["measured_writes"] > 0 for report in gates),
        "memory_role_metrics": {"metric_scope": "teacher-forced answer-token top-1 and CE; R answer is conditioned on gold Recall; not free-generation accuracy",
            "memory_questions": sum(report["memory_questions"] for report in roles), **grouped},
        "gate_by_key_type": {"writes": total_writes, "measured_writes": measured_writes,
            "status": "complete" if measured_writes and measured_writes == total_writes else "partial" if measured_writes else "unmeasured",
            "groups": {key: {gate: merge_probability_distributions(
                report["groups"][key][gate] for report in gates if report["measured_writes"])
                for gate in ("alpha", "beta", "drop")} for key in KEY_TYPES}},
        "free_generation_diagnostic_entrypoint": "scripts/eval_v7_slot_retention.py",
        "selection_uses_this_report": False}


def write_first_2000_slot_retention_report(out, rows, *, arm, contract, free_generation=()):
    enabled = contract.get("slot_retention_diagnostics", {}).get("early_free_generation", {}).get("enabled", False)
    measurements = copy.deepcopy(list(free_generation))
    report = {**first_2000_slot_retention_summary(rows), "readout_arm": arm,
        "method_contract_sha256": canonical(contract),
        "free_generation": {"enabled": enabled,
            "status": "disabled" if not enabled else "complete" if any(
                row["step"] == EARLY_ROLE_UPDATES for row in measurements) else "partial" if measurements else "pending",
            "evaluations": measurements,
            "aggregation": "separate checkpoint snapshots; no pooling of predictions from different writer states",
            "selection_uses_this_report": False}}
    dump(Path(out) / "first_2000_slot_retention.json", report)
    return report


def _selection_diagnostic_roles(worlds, plan, max_difficulty):
    """Check the existing frozen selection cohort before any model execution."""
    if (plan.get("schema") != INPUT_VALIDATION_SCHEMA or plan.get("split") != "val"
            or plan.get("selection_role") != "checkpoint_selection"):
        raise ValueError("early role diagnostics require the frozen checkpoint-selection validation plan")
    indexed = {world["id"]: world for world in worlds}
    counts = {}
    selected = 0
    for item in plan["items"]:
        world = indexed[item["world_id"]]
        if (world["split"] != "val" or world["metadata"].get("evaluation_role") != "checkpoint_selection"
                or item.get("evaluation_role") != "checkpoint_selection"):
            raise ValueError("early role diagnostics cannot use training, test or soft-read calibration worlds")
        if max_difficulty is not None and item["difficulty"] > max_difficulty:
            continue
        question = next(q for q in world["questions"] if q["id"] == item["question_id"])
        if question["kind"] == "memory":
            role = question.get("memory_role", "unlabelled")
            counts[role] = counts.get(role, 0) + 1
        selected += 1
    if not selected or not all(counts.get(role, 0) for role in ("slot", "retain")):
        raise ValueError("early selection cohort must contain both slot and retain questions at the opened difficulty")
    return {"questions": selected, "memory_role_counts": counts}


def early_role_validation_contract(worlds, schedule, plan):
    from v7_slot_retention_data import is_slot_retention, REVISION
    enabled = any(world["split"] == "train" and is_slot_retention(world) for world in worlds)
    value = {"enabled": enabled, "enablement": "automatic for TRAIN " + REVISION + "; disabled for legacy tasks",
        "requested_step": EARLY_ROLE_UPDATES, "validation_plan_sha256": plan["plan_sha256"],
        "split": "val", "evaluation_role": "checkpoint_selection",
        "generation": "question-only unforced greedy generation, existing 256-token cap",
        "existing_validation": "reuse already generated early validation summaries without another forward",
        "extra_evaluation": "one diagnostic-only evaluation at requested_step unless ordinary validation is already due",
        "difficulty": "the current frozen curriculum stage's opened maximum",
        "selection_update": False, "schedule_or_optimizer_update": False,
        "rng_preservation": "Python, Torch CPU and all initialized CUDA devices",
        "checkpoint": "save requested-step writer and optimizer after the read-only diagnostic"}
    if enabled:
        if len(schedule["entries"]) < EARLY_ROLE_UPDATES:
            raise ValueError("slot-retention training must reach the required early free-generation step")
        stage = schedule["entries"][EARLY_ROLE_UPDATES - 1]["stage_index"]
        maximum = schedule["curriculum"]["stages"][stage]["max_difficulty"]
        value.update(max_difficulty=maximum, **_selection_diagnostic_roles(worlds, plan, maximum))
    return value


def evaluate_early_role_diagnostic(runner, worlds, plan, directory, *, dataset_sha256,
                                   max_difficulty, runtime):
    """Observe the step-2000 writer without changing optimizer, selection or RNG."""
    _selection_diagnostic_roles(worlds, plan, max_difficulty)
    if runtime.get("selection_candidate") is not False or runtime.get("diagnostic_only") is not True:
        raise ValueError("early role generation is diagnostic-only and cannot select a checkpoint")
    before_rng = rng_state()
    was_training = runner.writer.training
    try:
        runner.writer.eval()
        return evaluate_plan(runner, worlds, plan, directory, dataset_sha256=dataset_sha256,
            max_new_tokens=256, max_difficulty=max_difficulty, runtime=runtime)
    finally:
        runner.writer.train(was_training)
        restore_rng(before_rng)


def early_free_generation_record(result, directory, out, *, step, source, contract):
    """Bind a completed snapshot to its raw generations, without changing scores."""
    directory, out = Path(directory).resolve(), Path(out).resolve()
    if (not directory.is_relative_to(out) or result.get("status") != "complete"
            or result.get("schema") != VALIDATION_SCHEMA or result.get("split") != "val"
            or result.get("readout_arm") != contract["readout_arm"]
            or result.get("dataset_sha256") != contract["dataset_sha256"]
            or result.get("plan_sha256") != contract["validation"]["plan_sha256"]
            or result.get("runtime", {}).get("step") != step or not 0 < step <= EARLY_ROLE_UPDATES
            or source not in ("ordinary_validation", "diagnostic_only")):
        raise ValueError("early free-generation evidence has a different validation or writer-step binding")
    metrics = result.get("memory_role_metrics", {})
    if metrics.get("schema") != "v7_memory_role_free_generation_v1":
        raise ValueError("early report requires measured free-generation role accuracy")
    outputs = (directory / result["outputs_file"]).resolve()
    if not outputs.is_relative_to(directory) or file_sha(outputs) != result["outputs_sha256"]:
        raise ValueError("early free-generation output evidence changed")
    if step == EARLY_ROLE_UPDATES and not all(metrics["by_memory_role"][role]["questions"] > 0
                                            for role in ("slot", "retain")):
        raise ValueError("step-2000 generation did not measure both slot and retain questions")
    return {"step": step, "source": source, "writer_sha256": result["writer_sha256"],
        "max_difficulty": result.get("max_difficulty"), "plan_sha256": result["plan_sha256"],
        "summary_file": (directory / "summary.json").relative_to(out).as_posix(),
        "summary_sha256": file_sha(directory / "summary.json"),
        "outputs_file": outputs.relative_to(out).as_posix(), "outputs_sha256": result["outputs_sha256"],
        "memory_role_metrics": copy.deepcopy(metrics), "forgetting_curve": copy.deepcopy(result["forgetting_curve"]),
        "diagnostic_selects_checkpoint": False}


def verify_early_free_generation_records(out, records, contract, cursor):
    out = Path(out).resolve()
    if contract.get("joint_inputs"):
        limit = min(cursor, EARLY_ROLE_UPDATES)
        every = contract["validation"]["every"]
        expected = set(range(every, limit + 1, every))
        if cursor >= EARLY_ROLE_UPDATES:
            expected.add(EARLY_ROLE_UPDATES)
        final = contract["joint_inputs"]["updates"]
        if final <= limit:
            expected.add(final)
        if [record["step"] for record in records] != sorted(expected):
            raise ValueError("joint resume is missing required early free-generation evidence")
    previous = 0
    for record in records:
        path = (out / record["summary_file"]).resolve()
        if not path.is_relative_to(out) or not previous < record["step"] <= min(cursor, EARLY_ROLE_UPDATES):
            raise ValueError("early free-generation history has an unsafe path or cursor")
        result = json.loads(path.read_text(encoding="utf-8"))
        expected = early_free_generation_record(result, path.parent, out, step=record["step"],
            source=record["source"], contract=contract)
        if record != expected:
            raise ValueError("early free-generation checkpoint evidence changed on resume")
        previous = record["step"]


def train_update(runner, optimizer, samples, *, arm, clip_norm=1.,
                 audit_first_token_gradient=False):
    """Reuse the original full-CE update; attach detached per-question evidence."""
    validate_arm(arm)
    if clip_norm != 1.:
        raise ValueError("V7 retains gradient clipping at 1.0")
    samples = list(samples)
    gate = normal_gate(runner)
    gate.reset_stats()
    observed = _TrainingDiagnosticsRunner(runner)
    observed_v5 = _local_function(v5.train_update, {"gradient_values": observed.gradient_values})
    observed_v6 = _local_function(v6.train_update, {"v5": SimpleNamespace(train_update=observed_v5)})
    result = observed_v6(observed, optimizer, samples, arm=arm,
        clip_norm=clip_norm, audit_first_token_gradient=audit_first_token_gradient)
    if (len(observed.writes) != len(samples) or len(result["questions"]) != len(samples)
            or len(observed.reads) != len(samples) or observed.measured_questions != len(samples)
            or observed.total_target_tokens != result["target_tokens"]):
        raise RuntimeError("V7 update did not preserve one world write per scheduled question")
    for (world, question), row, diagnostics, reads in zip(samples, result["questions"], observed.writes, observed.reads):
        if row["world_id"] != world["id"] or row["question_id"] != question["id"]:
            raise RuntimeError("V7 diagnostics lost the frozen per-question update order")
        row["write_diagnostics"] = diagnostics
        row["read_diagnostics"] = reads
        audit = diagnostics.get("slot_retention_by_question", {}).get(question["id"])
        row.update(memory_role_metadata(question, audit, world=world))
    result["by_kind"] = summarize_update_kinds(result["questions"], observed.gradient_sums, result["target_tokens"])
    result["last_write_diagnostics"] = observed.writes[-1] if observed.writes else None
    result["gate"] = json_snapshot(gate.stats())
    result["memory_role_metrics"] = summarize_training_memory_roles(result["questions"])
    result["gate_by_key_type"] = summarize_key_gate_distributions(observed.writes)
    result["diagnostics_scope"] = {
        "write": "one detached snapshot per actual scheduled world write, attached to its question",
        "gate": "this update only; statistics reset before the first write; no added diagnostic forward",
        "kind": "actual objective gradients and per-question read/gamma increments; no extra forward/backward and no allocation of the total gradient by question count",
        "memory_role": "declared task and runtime path coverage are separate; top-1 is teacher-forced and is not generation accuracy",
    }
    return result


def evaluate_plan(runner, worlds, plan, output_dir, **kwargs):
    """Use V7 text/answer scoring in private evaluator globals.

    V6's evaluator and V5's state_fingerprint remain unchanged globally.
    V7Runner.generate_question performs the full V7 state fingerprint check.
    """
    gate = normal_gate(runner)
    gate.reset_stats()
    template = inspect.unwrap(readout.evaluate_plan)
    if not isinstance(template, FunctionType):
        raise TypeError("the frozen validation implementation must be a Python function")
    evaluate = adapt_evaluator(template, VALIDATION_SCHEMA, worlds=worlds, runner=runner)
    if plan.get("schema") == INPUT_VALIDATION_SCHEMA:
        evaluate.__globals__["verify_plan"] = verify_validation_plan
    with torch.no_grad():
        result = evaluate(runner, worlds, plan, output_dir, **kwargs)
    if result.get("schema") != VALIDATION_SCHEMA:
        raise RuntimeError("V7 validation returned a different architecture schema")
    result["gate"] = json_snapshot(gate.stats())
    result["scoring_contract"] = {**scoring_contract(),
        "source_sha256": file_sha(ROOT / "scripts/v7_readout.py"),
        "original_v6_source_sha256": file_sha(ROOT / "scripts/eval_v6_readout.py"),
        "condition": "normal"}
    dump(Path(output_dir) / "summary.json", result)
    return result


def scheduled_update(runner, optimizer, entry, indexed, questions, raw_episodes, *, arm, audit,
                     qa_update=None, raw_update=None):
    """Dispatch one intact frozen update; raw rows cannot become QA exposures."""
    kind = entry.get("update_kind", "qa")
    if kind == "raw_lm":
        if entry.get("questions") or not entry.get("episode_ids"):
            raise ValueError("raw update must contain source episodes and no QA questions")
        episodes = [raw_episodes[key] for key in entry["episode_ids"]]
        capture = None
        if raw_update is not None:
            row = raw_update(runner, optimizer, episodes, arm=arm,
                loss_weight=entry["raw_loss_weight"], checkpoint_reader=True)
        else:
            capture = [] if getattr(runner, "collect_key_gate_diagnostics", False) else None
            if getattr(runner.memory, "_gate_event_buffer", None) is not None:
                raise RuntimeError("nested raw write gate observers are unsupported")
            runner.memory._gate_event_buffer = capture
            try:
                row = raw_train_update(runner, optimizer, episodes,
                    arm=arm, loss_weight=entry["raw_loss_weight"], checkpoint_reader=True)
            finally:
                runner.memory._gate_event_buffer = None
            row["by_kind"] = summarize_update_kinds([], {}, 0)
        if capture is not None:
            from v7_runtime import gate_key_type_summary
            row["raw_write_gate_diagnostics"] = {"schema": "v7_raw_write_gate_distribution_v1",
                "scope": "all original-text collision-resolved writer events before pruning; no QA role labels",
                "source_write_calls": row["source_write_calls"],
                "probabilities": gate_key_type_summary(runner.memory, runner.pilot.tokenizer, {}, capture)["other"]}
        row.update(no_gradient_questions=0, first_token_gradient_questions=0,
            first_token_path_questions=0, first_token_gradient_audited_questions=0,
            raw_ordinal=entry["raw_ordinal"], episode_ids=list(entry["episode_ids"]))
    elif kind == "qa":
        samples = [(indexed[q["world_id"]], questions[(q["world_id"], q["question_id"])])
                   for q in entry["questions"]]
        update = train_update if qa_update is None else qa_update
        row = update(runner, optimizer, samples, arm=arm, audit_first_token_gradient=audit)
        if "qa_step" in entry:
            row["qa_step"] = entry["qa_step"]
    else:
        raise ValueError("unknown frozen update kind")
    row.update(update_kind=kind, schedule_entry_sha256=canonical(entry))
    return row


def empty_task_ledger():
    return {kind: {"attempted_updates": 0, "optimizer_steps": 0, "skipped_no_gradient_updates": 0,
        "question_exposures": 0, "target_tokens": 0, "full_token_loss_sum": 0.,
        "optimization_loss_sum": 0.} for kind in ("qa", "raw_lm")}


def qa_gradient_audit_due(schedule, cursor, entry, ledger, every):
    # A raw update may coincide with a checkpoint boundary (250 is divisible
    # by five). Carry that boundary to the next QA using the frozen schedule,
    # so an interrupted run derives exactly the same pending audit on resume.
    previous_raw_boundary = (cursor > 0 and cursor % every == 0
        and schedule["entries"][cursor - 1].get("update_kind") == "raw_lm")
    return (entry.get("update_kind", "qa") == "qa"
        and (entry["stage_index"] not in ledger["audited_stages"]
             or (cursor + 1) % every == 0 or previous_raw_boundary))


def record_task_update(tasks, row):
    kind = row["update_kind"]
    if kind not in tasks or (kind == "raw_lm" and (row["question_exposures"] != 0 or row["questions"])):
        raise ValueError("raw LM and QA accounting cannot share question exposures")
    value = tasks[kind]
    value["attempted_updates"] += 1
    value["optimizer_steps"] += int(row["optimizer_step_applied"])
    value["skipped_no_gradient_updates"] += int(row["skipped_no_gradient"])
    for key in ("question_exposures", "target_tokens", "full_token_loss_sum", "optimization_loss_sum"):
        value[key] += row[key]


def verify_joint_progress(schedule, history, ledger, cursor):
    """Bind the resumed joint cursor and both task ledgers to persisted updates."""
    if not 0 <= cursor <= schedule["updates"]:
        raise ValueError("joint resume cursor differs from its update history")
    tasks = empty_task_ledger()
    counts = {key: 0 for key in ("no_gradient_questions", "first_token_gradient_questions",
              "first_token_path_questions", "first_token_gradient_audited_questions")}
    length = 0
    for row in history:
        if length >= cursor:
            raise ValueError("joint resume cursor differs from its update history")
        entry = schedule["entries"][length]
        length += 1
        kind = entry["update_kind"]
        if (row.get("step") != entry["step"] or row.get("update_kind") != kind
                or row.get("schedule_entry_sha256") != canonical(entry)):
            raise ValueError("joint resume log differs from its frozen update")
        if kind == "raw_lm":
            if (row.get("episode_ids") != entry["episode_ids"] or row.get("raw_ordinal") != entry["raw_ordinal"]
                    or any(row.get(key) != 0 for key in ("no_gradient_questions", "first_token_gradient_questions",
                        "first_token_path_questions", "first_token_gradient_audited_questions"))):
                raise ValueError("joint resume raw source order differs")
        elif (row.get("qa_step") != entry["qa_step"] or row["question_exposures"] != QUESTIONS_PER_UPDATE
                or [(q["world_id"], q["question_id"]) for q in row["questions"]]
                != [(q["world_id"], q["question_id"]) for q in entry["questions"]]):
            raise ValueError("joint resume QA group differs")
        record_task_update(tasks, row)
        for key in counts:
            counts[key] += row[key]
    if length != cursor:
        raise ValueError("joint resume cursor differs from its update history")
    if ledger.get("by_task") != tasks:
        raise ValueError("joint resume task loss/token ledger differs from training history")
    for key in ("attempted_updates", "optimizer_steps", "skipped_no_gradient_updates", "question_exposures", "target_tokens"):
        if ledger[key] != sum(task[key] for task in tasks.values()):
            raise ValueError("joint resume aggregate ledger differs: " + key)
    for key, total in counts.items():
        if ledger[key] != total:
            raise ValueError("joint resume QA diagnostic ledger differs: " + key)


def evaluate_raw_validation(runner, episodes, directory, *, step, joint):
    """Separate token-weighted raw NLL, preserving RNG and writer training mode."""
    before_rng, was_training = rng_state(), runner.writer.training
    try:
        runner.writer.eval()
        result = raw_evaluate_episode(runner, episodes, expected_split="val")
        result.update(status="complete", step=step, cursor="joint_optimizer_attempt",
            writer_sha256=tensor_hash(runner.writer.state_dict().items()),
            raw_manifest_sha256=joint["raw_manifest_sha256"],
            joint_schedule_sha256=joint["joint_schedule_sha256"],
            selection_candidate=False, selects_checkpoint=False)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        dump(directory / "summary.json", result)
        return result
    finally:
        runner.writer.train(was_training)
        restore_rng(before_rng)


def raw_validation_record(result, path, out):
    return {"step": result["step"], "summary_file": Path(path).relative_to(out).as_posix(),
        "summary_sha256": file_sha(path), "raw_manifest_sha256": result["raw_manifest_sha256"],
        "joint_schedule_sha256": result["joint_schedule_sha256"],
        "writer_sha256": result["writer_sha256"], "target_tokens": result["target_tokens"],
        "raw_loss_sum": result["raw_loss_sum"], "full_ce_nats_per_token": result["full_ce_nats_per_token"],
        "selects_checkpoint": False}


def verify_raw_validation_records(out, records, joint, cursor, schedule, every):
    expected_steps = [step for step in range(every, cursor + 1, every)]
    if cursor == schedule["updates"] and cursor not in expected_steps:
        expected_steps.append(cursor)
    if [record["step"] for record in records] != expected_steps:
        raise ValueError("raw validation history differs from the joint validation cursor")
    out = Path(out).resolve()
    for record in records:
        path = (out / record["summary_file"]).resolve()
        if not path.is_relative_to(out):
            raise ValueError("unsafe raw validation evidence path")
        result = json.loads(path.read_text(encoding="utf-8"))
        if (record != raw_validation_record(result, path, out)
                or result.get("raw_manifest_sha256") != joint["raw_manifest_sha256"]
                or result.get("joint_schedule_sha256") != joint["joint_schedule_sha256"]
                or result.get("selects_checkpoint") is not False or result.get("selection_candidate") is not False
                or result.get("split") != "val" or result.get("status") != "complete"):
            raise ValueError("raw validation evidence changed on resume")


def save_checkpoint(path, runner, optimizer, *, contract, cursor, ledger):
    value = {"schema": SCHEMA, "method_contract": copy.deepcopy(contract),
        "curriculum_cursor": cursor, "step": cursor, "ledger": copy.deepcopy(ledger),
        "writer": runner.writer.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": rng_state(), "readout_arm": runner.readout_arm,
        # Legacy output-action forcing remains absent. All V7 budget/router
        # parameters are registered inside writer and are saved above.
        "gate": None,
        "readout_policy": "full-vocabulary R/X text generation; all target tokens supervised"}
    temporary = Path(path).with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)
    return value


def restore_checkpoint(path, runner, optimizer, contract):
    saved = torch.load(path, map_location=runner.pilot.device, weights_only=False)
    if (saved.get("schema") != SCHEMA or saved.get("method_contract") != contract
            or saved.get("gate") is not None or saved.get("readout_arm") != runner.readout_arm):
        raise ValueError("resume architecture, inputs, curriculum or method contract differs")
    cursor = saved["curriculum_cursor"]
    if cursor != saved["step"] or cursor != saved["ledger"]["attempted_updates"]:
        raise ValueError("resume cursor and update ledger differ")
    runner.writer.load_state_dict(saved["writer"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"])
    return cursor, copy.deepcopy(saved["ledger"])


def source_fingerprints():
    sources = dict(v6.source_fingerprints())
    names = {"scripts/" + name for name in (
        "train_v7_curriculum.py", "v7_runtime.py", "v7_budget.py",
        "v6_single_gate_runtime.py", "v6_rolling_gate_runtime.py")}
    # Include the complete V7 script family present when the run is frozen,
    # including its evaluation/diagnostic modules. V6 already covers src/**/*.py.
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*v7*.py"))
    sources.update({name: file_sha(ROOT / name) for name in sorted(names)})
    return dict(sorted(sources.items()))


def parser_for_training():
    parser = v6.parser_for_training()
    parser.description = __doc__
    parser.add_argument("--protocol", type=Path, required=True,
                        help="the immutable user-approved V7 protocol file; its bytes enter the run contract")
    parser.add_argument("--inputs-manifest", type=Path, required=True,
                        help="separately generated formal V7 dataset/schedule/validation binding")
    parser.add_argument("--inputs-manifest-sha256", required=True)
    parser.add_argument("--joint-inputs-manifest", type=Path,
                        help="optional frozen interleaving of the verified QA stream and raw LM")
    parser.add_argument("--joint-inputs-manifest-sha256")
    parser.add_argument("--raw-inputs-manifest", type=Path,
                        help="relocated raw manifest; its hash remains bound by the joint manifest")
    parser.add_argument("--write-mode", choices=("learned_simplex", "fixed_bias_corrected_ema"),
                        help="explicit fixed EMA revision; omission preserves historical learned writes")
    parser.add_argument("--fixed-ema-alpha", type=float,
                        help="fixed bias-corrected EMA decay; the frozen revision uses .99")
    parser.add_argument("--next-token-feature", choices=("none", "first_input_then_output"),
                        help="V7.5 target-only next-token feature; requires fixed EMA; omission preserves V7")
    return parser


def main(argv=None):
    parser = parser_for_training()
    args = parser.parse_args(argv)
    if (args.checkpoint_every < 1 or args.val_every != 1024 or args.max_new_tokens != 256
            or not math.isfinite(args.lr) or args.lr != 3e-4
            or not math.isfinite(args.weight_decay) or args.weight_decay != .01):
        parser.error("V7 retains lr=3e-4, decay=.01, val-every=1024 and max-new-tokens=256")
    if args.cache_sources < 0:
        parser.error("cache-sources must be nonnegative")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("stop-after-updates must be a positive absolute cursor")
    if args.prepare_only and args.resume:
        parser.error("prepare-only cannot resume a training run")
    if bool(args.joint_inputs_manifest) != bool(args.joint_inputs_manifest_sha256):
        parser.error("joint inputs require both manifest and SHA256")
    if args.raw_inputs_manifest and not args.joint_inputs_manifest:
        parser.error("raw inputs require a frozen joint manifest")
    if args.write_mode == "fixed_bias_corrected_ema":
        if args.fixed_ema_alpha is None:
            args.fixed_ema_alpha = .99
        if args.fixed_ema_alpha != .99:
            parser.error("the fixed EMA revision uses alpha=.99")
    elif args.fixed_ema_alpha is not None:
        parser.error("fixed-ema-alpha requires fixed_bias_corrected_ema write mode")
    if args.next_token_feature == "first_input_then_output" and args.write_mode != "fixed_bias_corrected_ema":
        parser.error("next-token-feature first_input_then_output requires fixed_bias_corrected_ema write mode")
    protocol = protocol_receipt(args.protocol)
    runtime_contract = validate_runtime_contract(json_snapshot(v7_protocol_contract(
        {"write_mode": args.write_mode, "fixed_ema_alpha": args.fixed_ema_alpha,
         "next_token_feature": args.next_token_feature or "none"})
        if args.write_mode == "fixed_bias_corrected_ema" else v7_protocol_contract()))
    worlds, manifest, schedule, val_plan, frozen = load_frozen_inputs(
        args.dataset, args.curriculum, args.schedule, args.validation_plan, seed=args.seed,
        inputs_manifest=args.inputs_manifest, inputs_manifest_sha256=args.inputs_manifest_sha256)
    joint, raw = None, {"train": [], "val": []}
    if args.joint_inputs_manifest:
        schedule, raw, joint = load_joint_inputs(args.joint_inputs_manifest, args.joint_inputs_manifest_sha256,
            schedule, args.schedule, raw_manifest_path=args.raw_inputs_manifest)
        if schedule["interleaving"]["qa_per_raw"] != 4 or schedule["interleaving"]["raw_loss_weight"] != 1.:
            raise ValueError("joint training requires one unit-weight raw update per four intact QA updates")
        frozen = {**frozen, "joint_inputs": joint}
    early_generation = early_role_validation_contract(worlds, schedule, val_plan)
    schedule_sha = canonical(schedule)
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("refusing to replace a nonempty output directory")
    if args.prepare_only:
        args.out.mkdir(parents=True, exist_ok=True)
        dump(args.out / "data_manifest.json", manifest)
        dump(args.out / "frozen_inputs.json", frozen)
        dump(args.out / "summary.json", {"schema": SCHEMA, "status": "prepared", "arm": args.arm,
            "readout_arm": args.arm, "protocol": protocol, "v7_runtime": runtime_contract,
            "schedule_sha256": schedule_sha, "validation_plan_sha256": val_plan["plan_sha256"],
            "updates": schedule["updates"], "question_exposures": schedule["question_exposures"],
            **({"joint_inputs": joint} if joint else {}),
            "early_free_generation": early_generation,
            "target_token_preflight": "pending verified model tokenizer", "gpu_preflight_passed": False,
            "weights_loaded": False, "resampled": False})
        return
    required = ("model", "frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration")
    if not all(getattr(args, name) for name in required):
        parser.error("training requires model, frequencies, tokenizer verification, model manifest and both calibrations")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("stop_after_updates", "resume")
              and not (key == "next_token_feature" and value in (None, "none"))
              and not (key in ("joint_inputs_manifest", "joint_inputs_manifest_sha256", "raw_inputs_manifest",
                               "write_mode", "fixed_ema_alpha") and value is None)}
    config["readout_arm"] = args.arm
    if args.resume:
        original = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
        if original != config:
            raise ValueError("resume invocation differs from the saved execution config")
    runner, pool_contract = build_runner(config)
    try:
        if runner.readout_arm != args.arm:
            raise ValueError("runtime returned the wrong readout arm")
        if any(p.requires_grad for p in runner.pilot.base.parameters()):
            raise RuntimeError("V7 backbone must be entirely frozen")
        runner.set_readout_condition("normal")
        normal_gate(runner)
        initial = initialization_receipt(runner)
        target_preflight = readout.preflight_targets(runner, worlds, val_plan, max_new_tokens=args.max_new_tokens)
        args.out.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            dump(args.out / "config.json", config)
        # Reader, score and any V7.5 target-only projection are already attached.
        # No parameter can be added after this optimizer is constructed.
        parameters = [p for p in runner.writer.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
        input_files = {name: {"path": config[name], "sha256": file_sha(getattr(args, name))}
                       for name in required if name != "model"}
        input_files["protocol"] = protocol
        input_files["inputs_manifest"] = {"path": config["inputs_manifest"],
            "sha256": args.inputs_manifest_sha256}
        contract = {"schema": SCHEMA, "arm": args.arm, "readout_arm": args.arm,
            "dataset_sha256": manifest["dataset_sha256"], "config_sha256": file_sha(args.out / "config.json"),
            "schedule_sha256": schedule_sha, "frozen_input_files": frozen["source_files"],
            "initial_writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "initialization": "fresh seed17 V6 tensors preserved with legacy beta output copied to independent score; simplex (.45,.45,.10); R/X identical; no trained checkpoint migration",
            "writer_initialization": initial, "protocol": protocol, "v7_runtime": runtime_contract,
            "pooling": pool_contract, "input_files": input_files, "instruction": instruction(args.arm),
            "max_block_tokens": 128, "source_blocks": text_contract()["source_chunks"],
            "text_contract": text_contract(), "scoring_contract": scoring_contract(),
            "lr": args.lr, "weight_decay": args.weight_decay, "clip_norm": 1.,
            "trainable": "V6 writer and existing EBAP rho scalars, four-output alpha/beta/drop/score head, and K=2 readout gate/router",
            "checkpoint_every": args.checkpoint_every,
            "first_token_gradient_audit": "first effective QA update per stage and every checkpoint interval; raw boundaries carry to the next QA" if joint else "first effective update per stage and every checkpoint interval",
            "per_kind_training_diagnostics": "every update: token-weighted CE, actual question read hits and matched gamma, vector-summed actual objective gradients by memory/common/absent before joint clipping; first 500 steps summarized separately",
            "slot_retention_diagnostics": {"early_updates": EARLY_ROLE_UPDATES,
                "gate_key_types": list(KEY_TYPES), "gate_distribution": "actual event moments and fixed 20-bin histograms; no pooled quantiles",
                "training_metric": "teacher-forced answer top-1 and CE, R conditioned on gold Recall; not free-generation accuracy",
                "free_generation_entrypoint": "scripts/eval_v7_slot_retention.py",
                "early_free_generation": early_generation},
            "readout_policy": "unmasked full-vocabulary autoregressive text; no injected output prefix",
            "supervision": "every R/X target token and EOS; denominator is this arm's complete target token count",
            "first_token_is_action_choice": args.arm == "R", "first_token_may_contain_answer": args.arm == "X",
            "training_condition": "normal", "soft_read_training": False, "additional_losses": [],
            "validation": {"plan_sha256": val_plan["plan_sha256"], "dataset_sha256": manifest["dataset_sha256"],
                "counts": val_plan["counts"], "max_new_tokens": args.max_new_tokens, "every": args.val_every,
                "condition": "normal", "schema": VALIDATION_SCHEMA,
                "metric": "HotpotQA official EM; arm-specific strict answer accuracy for all other strata",
                "candidates": "final-stage relative intervals and final update; complete plan; strict improvement; earlier ties"},
            "sources": source_fingerprints()}
        if "training_inputs_aggregate_sha256" in manifest:
            contract["training_inputs_aggregate_sha256"] = manifest["training_inputs_aggregate_sha256"]
        if args.write_mode == "fixed_bias_corrected_ema":
            contract["initialization"] = (
                "fresh seed17 V6 writer and score preserved; alpha=.99 bias-corrected per-key block EMA; "
                "first write weight one; no learned alpha/beta/drop outputs; no checkpoint migration")
            contract["trainable"] = (
                "V6 value writer and existing EBAP rho scalars, independent one-output score head, "
                "and K=2 readout gate/router; mixing coefficients are fixed")
            contract["slot_retention_diagnostics"]["gate_distribution"] = (
                "fixed effective retain/write/drop coefficients, not learned gates; actual event moments and histograms")
        if args.next_token_feature == "first_input_then_output":
            contract["initialization"] += (
                "; V7.5 adds a zero-initialized target-only next-token projection with a first-write bit; "
                "pre-block exact-key count zero uses frozen input embeddings, later writes use frozen output rows")
            contract["trainable"] += (
                "; target-only next_token_projection is trainable; both backbone embedding tables remain frozen")
        if joint:
            contract["joint_inputs"] = joint
            contract["update_cursor"] = "joint optimizer attempts; QA and raw tasks counted separately"
            contract["supervision"] = {
                "qa": "every original R/X target token including EOS; four intact questions per QA update",
                "raw_lm": "original article continuation tokens only; no appended EOS and no QA or Recall prefix",
                "normalization": "each task update uses its own total target-token mean; raw loss weight is one",
                "update_budget": "one additional raw optimizer attempt after each four QA attempts; QA updates retained",
                "early_raw_gate_diagnostics": "raw-only alpha/beta/drop event distributions in train.jsonl; excluded from QA role summaries"}
            contract["raw_validation"] = {"every": args.val_every, "final": True,
                "metric": "raw heldout token-mean NLL", "selects_checkpoint": False}
            if args.write_mode == "fixed_bias_corrected_ema":
                contract["supervision"]["early_raw_gate_diagnostics"] = (
                    "raw-only fixed effective retain/write coefficients and zero drop; not learned gate outputs")
        cursor = 0
        ledger = {"attempted_updates": 0, "optimizer_steps": 0, "skipped_no_gradient_updates": 0,
            "question_exposures": 0, "target_tokens": 0, "no_gradient_questions": 0,
            "first_token_gradient_questions": 0, "first_token_path_questions": 0,
            "first_token_gradient_audited_questions": 0, "audited_stages": [], "selection": None,
            "training_seconds": 0., "no_gradient_by_kind": {}, "no_gradient_by_difficulty": {}}
        if joint:
            ledger.update(by_task=empty_task_ledger(), raw_validation=[])
        if early_generation["enabled"]:
            ledger["early_free_generation"] = []
        early_rows, early_role_rows = [], []
        if args.resume:
            cursor, ledger = restore_checkpoint(args.resume, runner, optimizer, contract)
            if json.loads((args.out / "frozen_inputs.json").read_text(encoding="utf-8")) != frozen:
                raise ValueError("resume frozen input receipt differs")
            history = list(read_jsonl(args.out / "train.jsonl")) if (args.out / "train.jsonl").exists() else []
            if [row["step"] for row in history] != list(range(1, cursor + 1)):
                raise ValueError("resume log differs from checkpoint cursor; unsafe rewind rejected")
            early_rows = [{"step": row["step"], "by_kind": row["by_kind"],
                "update_kind": row.get("update_kind", "qa")} for row in history[:500]]
            early_role_rows = [early_role_record(row) for row in history[:EARLY_ROLE_UPDATES]]
            if cursor > schedule["updates"]:
                raise ValueError("resume cursor exceeds frozen schedule")
            if joint:
                verify_joint_progress(schedule, history, ledger, cursor)
                verify_raw_validation_records(args.out, ledger["raw_validation"], joint, cursor, schedule, args.val_every)
            verify_selection_resume(args.out, ledger["selection"], contract)
            if early_generation["enabled"]:
                verify_early_free_generation_records(args.out, ledger["early_free_generation"], contract, cursor)
            pool_state_receipt(runner.writer, pool_contract)
            dump(args.out / "resume_invocation.json", {**config, "resume": str(args.resume.resolve())})
        else:
            dump(args.out / "method_contract.json", contract)
            dump(args.out / "data_manifest.json", manifest)
            dump(args.out / "frozen_inputs.json", frozen)
            dump(args.out / "target_length_preflight.json", target_preflight)
            save_checkpoint(args.out / "initial.pt", runner, optimizer, contract=contract, cursor=0, ledger=ledger)
        if args.stop_after_updates is not None and args.stop_after_updates <= cursor:
            raise ValueError("stop-after-updates must be later than the restored cursor")
        indexed = {w["id"]: w for w in worlds}
        questions = {(w["id"], q["id"]): q for w in worlds for q in w["questions"]}
        raw_episodes = {episode["id"]: episode for episode in raw["train"]}
        stop = {"requested": False}
        def request_stop(*_):
            stop["requested"] = True
        old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        started, prior_seconds = time.monotonic(), ledger["training_seconds"]
        backbone_versions = {name: p._version for name, p in runner.pilot.base.named_parameters()}
        try:
            for entry in schedule["entries"][cursor:]:
                audit = qa_gradient_audit_due(schedule, cursor, entry, ledger, args.checkpoint_every)
                runner.collect_key_gate_diagnostics = cursor < EARLY_ROLE_UPDATES
                row = scheduled_update(runner, optimizer, entry, indexed, questions, raw_episodes,
                    arm=args.arm, audit=audit)
                cursor += 1
                ledger["attempted_updates"] = cursor
                ledger["optimizer_steps"] += int(row["optimizer_step_applied"])
                ledger["skipped_no_gradient_updates"] += int(row["skipped_no_gradient"])
                for key in ("question_exposures", "target_tokens", "no_gradient_questions", "first_token_gradient_questions",
                            "first_token_path_questions", "first_token_gradient_audited_questions"):
                    ledger[key] += row[key]
                if joint:
                    record_task_update(ledger["by_task"], row)
                if row["update_kind"] == "qa" and row["optimizer_step_applied"] and audit and entry["stage_index"] not in ledger["audited_stages"]:
                    ledger["audited_stages"].append(entry["stage_index"])
                for question in row["questions"]:
                    if not question["writer_gradient_nonzero"]:
                        for field in ("kind", "difficulty"):
                            key, value = "no_gradient_by_" + field, str(question[field])
                            ledger[key][value] = ledger[key].get(value, 0) + 1
                row.update(step=cursor, stage=entry["stage"], warmup=entry["warmup"],
                    elapsed_seconds=prior_seconds + time.monotonic() - started,
                    pool_state=pool_state_receipt(runner.writer, pool_contract))
                append(args.out / "train.jsonl", row)
                if cursor <= 500:
                    early_rows.append({"step": cursor, "by_kind": row["by_kind"], "update_kind": row["update_kind"]})
                if cursor == 500:
                    early_report = write_first_500_report(args.out, early_rows, arm=args.arm, contract=contract)
                    print(json.dumps({"event": "first_500_updates", "readout_arm": args.arm,
                        "status": early_report["status"], "by_kind": early_report["by_kind"]}), flush=True)
                if cursor <= EARLY_ROLE_UPDATES:
                    early_role_rows.append(early_role_record(row))
                event = validation_event(schedule, cursor, args.val_every)
                early_due = early_generation["enabled"] and cursor == EARLY_ROLE_UPDATES
                recorded_early_generation = False
                if event["due"]:
                    directory = args.out / "validation" / f"step_{cursor:06d}"
                    validation = evaluate_plan(runner, worlds, val_plan, directory,
                        dataset_sha256=manifest["dataset_sha256"], max_new_tokens=args.max_new_tokens,
                        max_difficulty=event["max_difficulty"], runtime={"step": cursor, "stage": entry["stage"],
                            "selection_candidate": event["eligible"], "config_sha256": contract["config_sha256"],
                            "architecture_schema": SCHEMA, "condition": "normal", "protocol_sha256": protocol["sha256"]})
                    if joint:
                        raw_directory = args.out / "raw_validation" / f"step_{cursor:06d}"
                        raw_result = evaluate_raw_validation(runner, raw["val"], raw_directory, step=cursor, joint=joint)
                        ledger["raw_validation"].append(raw_validation_record(raw_result,
                            raw_directory / "summary.json", args.out))
                        print(json.dumps({"event": "raw_validation", "step": cursor, "readout_arm": args.arm,
                            "target_tokens": raw_result["target_tokens"], "full_ce_nats_per_token": raw_result["full_ce_nats_per_token"],
                            "selects_checkpoint": False}), flush=True)
                    ledger["selection"], improved = readout.update_selection(ledger["selection"], validation, step=cursor,
                        eligible=event["eligible"], relative_summary=(directory / "summary.json").relative_to(args.out).as_posix(),
                        summary_sha256=file_sha(directory / "summary.json"))
                    dump(args.out / "selection.json", ledger["selection"])
                    print(json.dumps({"event": "validation", "step": cursor, "readout_arm": args.arm,
                        "selection_candidate": event["eligible"], "macro_selection_accuracy": validation["macro_selection_accuracy"],
                        "memory_role_free_generation": validation.get("memory_role_metrics"),
                        "best_step": ledger["selection"]["best_step"], "best_score": ledger["selection"]["best_score"]}), flush=True)
                    if early_generation["enabled"] and cursor <= EARLY_ROLE_UPDATES:
                        ledger["early_free_generation"].append(early_free_generation_record(validation,
                            directory, args.out, step=cursor, source="ordinary_validation", contract=contract))
                        recorded_early_generation = True
                    if improved:
                        ledger["training_seconds"] = prior_seconds + time.monotonic() - started
                        save_checkpoint(args.out / "best.pt", runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
                elif early_due:
                    directory = args.out / "diagnostics" / "slot_retention" / f"step_{cursor:06d}"
                    validation = evaluate_early_role_diagnostic(runner, worlds, val_plan, directory,
                        dataset_sha256=manifest["dataset_sha256"], max_difficulty=early_generation["max_difficulty"],
                        runtime={"step": cursor, "stage": entry["stage"], "selection_candidate": False,
                            "diagnostic_only": True, "config_sha256": contract["config_sha256"],
                            "architecture_schema": SCHEMA, "condition": "normal", "protocol_sha256": protocol["sha256"],
                            "checkpoint_file": f"step_{cursor:06d}.pt", "checkpoint_saved_after_diagnostic": True})
                    ledger["early_free_generation"].append(early_free_generation_record(validation,
                        directory, args.out, step=cursor, source="diagnostic_only", contract=contract))
                    recorded_early_generation = True
                    print(json.dumps({"event": "slot_retention_free_generation", "step": cursor,
                        "readout_arm": args.arm, "selection_candidate": False,
                        "memory_role_free_generation": validation["memory_role_metrics"],
                        "summary": str(directory / "summary.json")}), flush=True)
                if cursor <= EARLY_ROLE_UPDATES and (cursor % 500 == 0 or recorded_early_generation):
                    role_report = write_first_2000_slot_retention_report(args.out, early_role_rows,
                        arm=args.arm, contract=contract, free_generation=ledger.get("early_free_generation", []))
                    print(json.dumps({"event": "first_2000_slot_retention", "readout_arm": args.arm,
                        "observed_updates": cursor, "status": role_report["status"],
                        "memory_role_metrics": role_report["memory_role_metrics"],
                        "gate_by_key_type": role_report["gate_by_key_type"],
                        "free_generation": role_report["free_generation"]}), flush=True)
                ledger["training_seconds"] = prior_seconds + time.monotonic() - started
                if args.stop_after_updates is not None and cursor >= args.stop_after_updates:
                    stop["requested"] = True
                if cursor % args.checkpoint_every == 0 or event["due"] or early_due or stop["requested"] or cursor == schedule["updates"]:
                    save_checkpoint(args.out / f"step_{cursor:06d}.pt", runner, optimizer,
                                    contract=contract, cursor=cursor, ledger=ledger)
                    dump(args.out / "latest.json", {"checkpoint": f"step_{cursor:06d}.pt", "cursor": cursor, "ledger": ledger})
                log = {k: row[k] for k in ("step", "stage", "readout_arm", "full_ce_nats_per_token",
                    "optimization_nats_per_target_token", "target_tokens", "optimizer_step_applied", "no_gradient_questions", "update_kind")}
                log["by_kind"] = {kind: {key: row["by_kind"][kind][key] for key in ("questions",
                    "ce_nats_per_token", "read_hit_rate", "gamma_mean", "writer_gradient_norm_before_clip")}
                    for kind in QUESTION_KINDS}
                print(json.dumps(log), flush=True)
                if stop["requested"]:
                    break
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        if backbone_versions != {name: p._version for name, p in runner.pilot.base.named_parameters()}:
            raise RuntimeError("frozen backbone parameters changed")
        write_first_500_report(args.out, early_rows, arm=args.arm, contract=contract)
        write_first_2000_slot_retention_report(args.out, early_role_rows, arm=args.arm, contract=contract,
            free_generation=ledger.get("early_free_generation", []))
        save_checkpoint(args.out / "final.pt", runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
        dump(args.out / "summary.json", {"schema": SCHEMA, "status": "complete" if cursor == schedule["updates"] else "interrupted",
            "arm": args.arm, "readout_arm": args.arm, "ledger": ledger, "schedule_sha256": schedule_sha,
            "writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "pool_state": pool_state_receipt(runner.writer, pool_contract), "backbone_unchanged": True,
            "protocol": protocol, "v7_runtime": runtime_contract,
            **({"joint_inputs": joint} if joint else {}),
            "first_500_diagnostics": {"file": "first_500_updates.json", "sha256": file_sha(args.out / "first_500_updates.json")},
            "first_2000_slot_retention_diagnostics": {"file": "first_2000_slot_retention.json",
                "sha256": file_sha(args.out / "first_2000_slot_retention.json")},
            "evaluation_checkpoint": "best.pt" if ledger["selection"] and ledger["selection"]["best_step"] is not None else None,
            "validation_selection": ledger["selection"], "elapsed_seconds": ledger["training_seconds"]})
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit("Two-slot V7 training is retired. Use train_v8_clean.py for a new 8B run.")

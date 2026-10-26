"""Read-only audit of completed or in-progress P1 result directories.

This file is not imported by training. It reads existing JSON/PT outputs and
prints JSON; --out optionally writes an audit report to a separate local path.
It never opens a checkpoint on CUDA, changes weights, or modifies run files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch


DEFAULT_RUNS = ("recompose_anneal_seed17_v1", "feedback_anneal_seed17_v1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def train_rows(path):
    if not path.exists():
        return [], []
    rows, incomplete = [], []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            incomplete.append(index + 1)
    return rows, incomplete


def finite_statistics(values):
    values = [value for value in values if value is not None]
    finite = [value for value in values if math.isfinite(value)]
    return {
        "count": len(values), "finite_count": len(finite),
        "nonzero_count": sum(value != 0 for value in finite),
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "mean": statistics.fmean(finite) if finite else None,
    }


def compact_evaluation(value):
    if value is None:
        return None
    return {key: item for key, item in value.items() if key != "predictions"}


def gate_trace_summary(path):
    value = read_json(path)
    if value is None:
        return None
    result = {key: value[key] for key in ("step", "mode", "alpha", "frozen_parameter_grads")}
    result["turns"] = {}
    for kind in ("fact", "question"):
        rows = [item for item in value["queries"] if item.get("turn_type") == kind]
        result["turns"][kind] = {
            "count": len(rows),
            "hard_on": sum(item["gate_hard"] for item in rows),
            "executed_loops": sum(item["gate_executed"] for item in rows),
            "probabilities": [item["gate_probability"] for item in rows],
            "candidate_counts": [item.get("candidates") for item in rows],
            "off_top8_score_grad_l1": [item.get("off_top8_score_grad_l1") for item in rows],
            "score_grad_sum": [item.get("score_grad_sum") for item in rows],
        }
    return result


def audit_run(path):
    rows, incomplete = train_rows(path / "train.jsonl")
    config = read_json(path / "config.json")
    expected_steps = config["steps"] if config else None
    result = {
        "path": str(path), "config": config,
        "complete_summary_exists": (path / "summary.json").exists(),
        "final_checkpoint_exists": (path / "final_addons.pt").exists(),
        "training_records": len(rows), "incomplete_jsonl_lines": incomplete,
        "steps_contiguous": [item["step"] for item in rows] == list(range(1, len(rows) + 1)),
        "expected_training_steps_reached": expected_steps is not None and len(rows) == expected_steps,
        "phase_counts": dict(Counter(item["mode"] for item in rows)),
        "gate_warmup_steps": sum(item["gate_warmup"] for item in rows),
        "loss_first": rows[0]["loss"] if rows else None,
        "loss_last": rows[-1]["loss"] if rows else None,
        "loss_last10_mean": statistics.fmean(item["loss"] for item in rows[-10:]) if rows else None,
        "ce_by_turn_type_first": rows[0].get("ce_by_turn_type") if rows else None,
        "ce_by_turn_type_last": rows[-1].get("ce_by_turn_type") if rows else None,
        "last_recorded_memory_statistics": next((item["memory"] for item in reversed(rows) if "memory" in item), None),
        "final_gradient_norms": rows[-1]["module_grads"] if rows else None,
        "training_elapsed_seconds": rows[-1]["elapsed_seconds"] if rows else None,
        "peak_cuda_gb": max((item["peak_cuda_gb"] for item in rows), default=None),
        "registered_rows": finite_statistics([item["rows"] for item in rows]),
        "gradients": {},
        "traces": [gate_trace_summary(item) for item in sorted(path.glob("gradient_audit_step*.json"))],
        "evaluations": {},
    }
    names = sorted(set().union(*(item["module_grads"] for item in rows))) if rows else []
    for name in names:
        result["gradients"][name] = {
            "all_steps": finite_statistics([item["module_grads"].get(name) for item in rows]),
            "post_warmup": finite_statistics([item["module_grads"].get(name) for item in rows if not item["gate_warmup"]]),
        }
    for name in ("initial_validation", "full_context", "train_fit", "validation", "test",
                 "test_zero_historical_delta", "test_mismatched_world", "test_no_d3"):
        result["evaluations"][name] = compact_evaluation(read_json(path / f"{name}.json"))
    return result


def compare_initial_states(first, second):
    paths = [first / "initial_addons.pt", second / "initial_addons.pt"]
    if not all(path.exists() for path in paths):
        return {"ready": False}
    states = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    same_keys = set(states[0]) == set(states[1])
    mismatches, compared, total = [], 0, 0
    for name in sorted(set(states[0]) & set(states[1])):
        left, right = states[0][name], states[1][name]
        compared += 1
        total += left.numel()
        if left.shape != right.shape or left.dtype != right.dtype or not torch.equal(left, right):
            mismatches.append(name)
    return {"ready": True, "same_keys": same_keys, "compared_tensors": compared,
            "compared_elements": total, "mismatched_tensors": mismatches,
            "all_tensors_bitwise_equal": same_keys and not mismatches}


def paired_prediction_effect(reference, intervention):
    if reference is None or intervention is None:
        return None

    def keyed(value):
        return {(item["episode"], item["entity"]): item for item in value["predictions"]
                if item.get("turn_type") == "question"}

    base, other = keyed(reference), keyed(intervention)
    keys = sorted(base.keys() & other.keys())
    return {"matched_questions": len(keys), "same_question_set": base.keys() == other.keys(),
            "changed_reply_count": sum(base[key]["text"] != other[key]["text"] for key in keys),
            "reference_color_accuracy": reference["color_accuracy"],
            "intervention_original_target_accuracy": intervention["color_accuracy"],
            "intervention_counterfactual_accuracy": intervention.get("counterfactual_assignment_metrics", {}).get("color_accuracy")}


def audit(root, runs):
    paths = [root / "runs" / name for name in runs]
    results = [audit_run(path) for path in paths]
    configs = [result["config"] for result in results]
    allowed_differences = {"input_mode", "out", "device", "baseline"}
    config_differences = {}
    if all(config is not None for config in configs):
        for key in sorted(configs[0].keys() | configs[1].keys()):
            if configs[0].get(key) != configs[1].get(key):
                config_differences[key] = [configs[0].get(key), configs[1].get(key)]
    for result, path in zip(results, paths):
        reference = read_json(path / "test.json")
        result["paired_test_interventions"] = {
            name: paired_prediction_effect(reference, read_json(path / f"{name}.json"))
            for name in ("test_zero_historical_delta", "test_mismatched_world", "test_no_d3")}
    data_hashes = [digest(path / "data.json") for path in paths]
    return {
        "audit_runtime": {"torch": torch.__version__, "checkpoint_load_device": "cpu"},
        "initial_state_comparison": compare_initial_states(*paths),
        "data_sha256": data_hashes,
        "identical_data": data_hashes[0] is not None and data_hashes[0] == data_hashes[1],
        "config_differences": config_differences,
        "unexpected_config_differences": sorted(set(config_differences) - allowed_differences),
        "extra_read_only_baseline_in_one_run": "baseline" in config_differences,
        "runs": dict(zip(runs, results)),
        "limits": [
            "One seed, 80 updates, and a small synthetic test cannot establish a general winner.",
            "Only annealed retrieval is compared here; a hard-from-start training control is not present.",
            "Hard-off gates remove the feedback path, so quality must be interpreted with actual gate activity.",
            "Per-turn training CE and teacher-forced evaluation do not establish free-generation accuracy.",
            "The four-fact registered candidate count is much smaller than a 20,000-row stress test.",
            "Zero historical delta retains registry/count metadata and permits later question/reply writes.",
            "No-D3 removes both fact-reply and question-reply writes; it is a global D3 ablation.",
            "The split deduplicates whole worlds; individual entity-color bindings may overlap.",
            "Initial validation and final evaluation can contain different sample counts.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runs", nargs=2, default=DEFAULT_RUNS)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args(argv)
    report = audit(arguments.root, arguments.runs)
    formatted = json.dumps(report, indent=2)
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()

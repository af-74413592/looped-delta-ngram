"""Opt-in, post-training V7.5 frequency-shift inference diagnostic.

This module never changes the published runtime or training protocol. The CLI
runs both the original fixed-prior condition and a separate kappa condition
on one reconstructed checkpoint. Neither result may select a checkpoint.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import eval_v7_slot_retention as evaluation
from train_v4_e01 import dump
from train_v5_curriculum import canonical, file_sha, read_jsonl
from v7_runtime import V7Memory, V7Runner, V7State


SCHEMA = "v75_kappa_post_training_diagnostic_v1"
FIXED_CONDITION = "fixed_prior_baseline"
KAPPA_CONDITION = "kappa1024_max_diagnostic"
KAPPA = 1024.0


@dataclass
class KappaDiagnosticState(V7State):
    # Exact normalized keys, never hash buckets or the resettable EMA counts.
    exposure_counts: dict[tuple[str, ...], int] = field(default_factory=dict)
    exposure_blocks: int = 0

    def fork(self):
        return KappaDiagnosticState(**vars(super().fork()),
            exposure_counts=dict(self.exposure_counts), exposure_blocks=self.exposure_blocks)


class _EffectiveFrequency:
    def __init__(self, prior, state):
        self.prior, self.state = prior, state

    def probability(self, key):
        prior = float(self.prior.probability(key))
        if not math.isfinite(prior) or not 0 <= prior <= 1:
            raise ValueError("diagnostic requires finite prior block probabilities in [0, 1]")
        posterior = (KAPPA * prior + self.state.exposure_counts.get(key, 0)) / (
            KAPPA + self.state.exposure_blocks)
        return max(prior, posterior)


class KappaDiagnosticMemory(V7Memory):
    """Inference-only extension; unchanged write/cap/read/prune implementation."""

    def empty(self, owner="content_only"):
        return KappaDiagnosticState(owner=owner)

    def write(self, state, stage, token_ids, hidden, observed_embeddings, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError("kappa diagnostic writes require no_grad; training is unsupported")
        if not isinstance(state, KappaDiagnosticState):
            raise TypeError("kappa diagnostic requires a fresh diagnostic state")
        if state.exposure_blocks != state.commits["D1"]:
            raise ValueError("exposure blocks and write commits differ")
        tokens = list(token_ids)
        observed = state.fork()
        # Count every key before the original collision winner/pruning logic.
        # Source framing has already been cropped at the existing write boundary.
        for key in {event[3] for event in self.events_for(tokens)}:
            observed.exposure_counts[key] = observed.exposure_counts.get(key, 0) + 1
        observed.exposure_blocks += 1
        return super().write(observed, stage, tokens, hidden, observed_embeddings, **kwargs)

    def _apply_budget(self, result):
        if result.exposure_blocks != result.commits["D1"]:
            raise ValueError("budget must follow exactly one exposure observation per write")
        # The original routine only reads self.budget/self.frequencies. A view
        # changes that one budget input without swapping the live frequency
        # table (which is also used by the original IDF cap implementation).
        view = SimpleNamespace(budget=self.budget,
            frequencies=_EffectiveFrequency(self.frequencies, result))
        result = V7Memory._apply_budget(view, result)
        if result.budget_history and result.budget_history[-1]["block"] == result.exposure_blocks:
            result.budget_history[-1].update(frequency_condition=KAPPA_CONDITION,
                exposure_blocks=result.exposure_blocks,
                exposure_keys=len(result.exposure_counts), kappa=KAPPA)
        return result

    @torch.no_grad()
    def diagnostics(self, state):
        result = super().diagnostics(state)
        prior_sum = result["frequency_sum"]
        effective = _EffectiveFrequency(self.frequencies, state)
        result.update(frequency_condition=KAPPA_CONDITION, kappa=KAPPA,
            exposure_blocks=state.exposure_blocks, exposure_keys=len(state.exposure_counts),
            prior_frequency_sum=prior_sum,
            frequency_sum=sum(effective.probability(key) for key in state.row_keys.values()),
            exposure_storage="independent Python exact-key counts; excluded from table tensor byte totals",
            selection_uses_results=False, training_inference_frequency_mismatch=True)
        return result


def _validate_v75_runner(runner):
    if (type(runner) is not V7Runner or type(runner.memory) is not V7Memory
            or runner.memory.write_mode != "fixed_bias_corrected_ema"
            or runner.memory.fixed_ema_alpha != .99
            or runner.memory.next_token_feature != "first_input_then_output"
            or runner.readout_condition != "normal"
            or runner.writer.readout_gate.force_open
            or runner.writer.readout_gate.force_mixed):
        raise ValueError("requires an unmodified V7.5 runner with fixed .99 EMA and successor features")


def enable_kappa_diagnostic(runner):
    """Attach once to an already reconstructed, ordinary V7.5 runner.

    Old states cannot be migrated: every diagnostic trajectory must start at
    runner.empty(), since its full exposure history is otherwise unavailable.
    The runner should be closed after this diagnostic, not reused for training.
    """
    _validate_v75_runner(runner)
    replacement = copy.copy(runner.memory)
    replacement.__class__ = KappaDiagnosticMemory
    runner.memory = replacement
    return runner


def diagnostic_contract():
    return {"schema": SCHEMA, "kappa": KAPPA, "budget": 10.0,
        "conditions": [FIXED_CONDITION, KAPPA_CONDITION],
        "frequency": "max(prior, (1024*prior + exact_key_block_count)/(1024 + actual_write_blocks))",
        "exposure_event": "all normalized source 1-3-gram keys before collision resolution; once per actual write block",
        "source_boundary": "existing writer source mask; partial and empty blocks each increment N once",
        "frequency_semantics_caveat": "offline prior uses natural128 segments; online actual source write blocks may be partial or differently distributed",
        "counter_lifetime": "one independent trajectory; survives prune and collision replacement",
        "q_solver": "unchanged original per-block solver, without warm start",
        "caps": "original prior-based caps unchanged; kappa changes only budget frequencies",
        "training_inference_frequency_mismatch": True,
        "long_stream_distribution_shift": "diagnostic only; the checkpoint was not trained on N much larger than kappa",
        "budget_interpretation": "B=10 held fixed for intervention; its frequency costs differ from training",
        "selection_uses_results": False, "optimizer_steps": 0,
        "drift_guarantee": False, "default_inference_changed": False}


def validate_training_complete(summary_path, config_path, checkpoint_path):
    """Bind a complete summary's adjacent run artifacts to the checkpoint.

    Copying the whole receipt bundle to another directory is supported; an
    isolated summary cannot establish which experiment completed.
    """
    summary_path = Path(summary_path)
    run_config_path = summary_path.parent / "config.json"
    run_contract_path = summary_path.parent / "method_contract.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run_contract = json.loads(run_contract_path.read_text(encoding="utf-8"))
        config_sha = file_sha(config_path)
        run_config_sha = file_sha(run_config_path)
    except (OSError, ValueError) as error:
        raise ValueError("post-training diagnostic requires matching complete training run artifacts: "
                         "summary.json, config.json and method_contract.json") from error
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("post-training diagnostic requires a checkpoint mapping")
    contract = checkpoint.get("method_contract", {})
    if (not isinstance(summary, dict) or not isinstance(contract, dict)
            or not isinstance(run_contract, dict)
            or canonical(run_contract) != canonical(contract)
            or run_config_sha != config_sha
            or contract.get("config_sha256") != config_sha):
        raise ValueError("post-training diagnostic requires matching complete training run identity")
    schedule_sha = contract.get("schedule_sha256")
    if (summary.get("status") != "complete" or not isinstance(schedule_sha, str)
            or len(schedule_sha) != 64 or summary.get("schedule_sha256") != schedule_sha
            or summary.get("schema") != checkpoint.get("schema")
            or summary.get("readout_arm") != checkpoint.get("readout_arm")
            or summary.get("v7_runtime") != contract.get("v7_runtime")):
        raise ValueError("post-training diagnostic requires a matching complete training summary")
    return {"path": str(summary_path.resolve()), "sha256": file_sha(summary_path),
            "schedule_sha256": schedule_sha, "status": "complete",
            "run_config_path": str(run_config_path.resolve()), "run_config_sha256": run_config_sha,
            "run_method_contract_path": str(run_contract_path.resolve()),
            "run_method_contract_file_sha256": file_sha(run_contract_path),
            "method_contract_sha256": canonical(contract)}


def evaluate_pair(runner, samples, out, *, runtime):
    """Evaluate the same frozen sample list under both conditions, sequentially."""
    _validate_v75_runner(runner)
    if runner.memory.budget != 10.0:
        raise ValueError("paired diagnostic must start with the original B=10 memory")
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace existing diagnostic evidence")
    samples = list(samples)
    if not samples:
        raise ValueError("no diagnostic samples selected")
    out.mkdir(parents=True)
    manifest = {**diagnostic_contract(), "status": "running", "runtime": runtime,
        "sample_sha256": canonical([(world, question) for world, question in samples]),
        "script_sha256": file_sha(Path(__file__)), "results": {}}
    dump(out / "kappa_diagnostic.json", manifest)
    # Disable the optional empty-state cache for equal execution policy in the
    # two conditions. A cache populated by the first condition is not reused.
    previous_cache = runner.cache_sources
    runner.cache_sources = 0
    runner.sources.clear()
    try:
        for condition in (FIXED_CONDITION, KAPPA_CONDITION):
            if condition == KAPPA_CONDITION:
                enable_kappa_diagnostic(runner)
            runner.sources.clear()
            result = evaluation.evaluate_samples(runner, samples, out / condition,
                runtime={**runtime, "condition": condition, "diagnostic_only": True,
                    "selection_uses_results": False,
                    "training_inference_frequency_mismatch": condition == KAPPA_CONDITION})
            manifest["results"][condition] = {"summary": f"{condition}/summary.json",
                "summary_sha256": file_sha(out / condition / "summary.json"),
                "status": result["status"], "questions": result["questions"],
                "memory_role_metrics": result["memory_role_metrics"]}
        manifest["status"] = "complete"
        dump(out / "kappa_diagnostic.json", manifest)
        return manifest
    except Exception as error:
        dump(out / "kappa_diagnostic.json", {**manifest, "status": "failed", "error": str(error)})
        raise
    finally:
        runner.cache_sources = previous_cache
        runner.sources.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--enable-kappa-diagnostic", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--evaluation-role", choices=tuple(role for roles in evaluation.EVALUATION_ROLES.values() for role in roles))
    parser.add_argument("--max-questions", type=int, default=128)
    parser.add_argument("--all-questions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output path already exists")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if (config.get("write_mode") != "fixed_bias_corrected_ema"
            or config.get("fixed_ema_alpha") != .99
            or config.get("next_token_feature") != "first_input_then_output"):
        parser.error("requires a V7.5 checkpoint/config; no model loaded")
    completion = validate_training_complete(args.training_summary, args.config, args.checkpoint)
    role = evaluation.evaluation_role_for_split(args.split, args.evaluation_role)
    samples = evaluation.select_samples(read_jsonl(args.dataset), split=args.split,
        evaluation_role=role, max_questions=None if args.all_questions else args.max_questions)
    runner, runtime = evaluation.reconstruct_checkpoint(args.config, args.checkpoint, device=args.device)
    try:
        result = evaluate_pair(runner, samples, args.out, runtime={**runtime,
            "training_completion": completion, "dataset_path": str(args.dataset.resolve()),
            "dataset_sha256": file_sha(args.dataset), "split": args.split,
            "sample_role": role, "evaluation_role": "diagnostic_only",
            "selection": "fixed file-order sample list shared by both conditions"})
        print(json.dumps({"status": result["status"],
            "manifest": str((args.out / "kappa_diagnostic.json").resolve())}))
    finally:
        runner.close()


if __name__ == "__main__":
    main()

"""Read-only V7 selected-checkpoint test and natural-drift evaluation.

Test generations and write/read diagnostics are cached per frozen occurrence.
Interrupted evaluations retain their attempt directories and reuse verified
completed generations. A completed evaluation is verified and returned without
regeneration or replacement. Drift uses the unchanged pre-registered V6 plan including
HotpotQA; an interrupted attempt is retained and a new attempt is recorded.
No test, drift, reference or loose score can select a checkpoint.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import inspect
import json
import os
from pathlib import Path
import time
from types import FunctionType
import uuid

import torch

import eval_v6_readout as readout
import v6_hotpot_statistics as hotpot_statistics
import v7_evaluation_plan as evaluation_plan
from eval_v5_curriculum import canonical, file_sha
from train_v4_e01 import dump, tensor_hash
from v6_readout_contract import validate_arm
from v7_readout import adapt_evaluator, scoring_contract


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v7_readonly_campaign_evaluation_v1"
CACHE_SCHEMA = "v7_frozen_occurrence_generation_v1"
EVALUATION_SCHEMA = "v7_readout_free_generation_evaluation_v1"
DIAGNOSTICS_SCHEMA = "v7_occurrence_diagnostics_v1"
CONDITIONS = ("normal", "force_mixed", "normal_softread")
MAX_NEW_TOKENS = 256
FROZEN_PLAN_FILES = {
    "test": "3dac448f3dd7f7cab60cd50606ce29c8abf231fede153125d06c93dac9d0e82d",
    "drift": "68dd6b04cdd8fdca8677442c9d1a858387c058ae2fb98aaeb3bf665d8fe1c3b2",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    """Publish a complete JSON inode without replacing an existing receipt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != value:
            raise ValueError("existing immutable evidence differs: " + str(path))
        return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read_json(path) != value:
                raise ValueError("concurrently published evidence differs: " + str(path))
    finally:
        temporary.unlink(missing_ok=True)


def build_runner(config):
    from v7_runtime import build_runner as build
    return build(config)


def configure_condition(runner, condition, *, soft_code_sha256=None, threshold_sha256=None):
    if condition == "normal_softread":
        raise ValueError("normal_softread is unavailable until static-code units and validation threshold are frozen and implemented")
    if condition not in CONDITIONS:
        raise ValueError("unknown V7 evaluation condition")
    if soft_code_sha256 is not None or threshold_sha256 is not None:
        raise ValueError("normal and force_mixed cannot carry an enabled soft-read binding")
    runner.set_readout_condition(condition)
    return condition_binding(runner)


def condition_binding(runner):
    condition = getattr(runner, "readout_condition", None)
    gate = runner.writer.readout_gate
    if condition not in ("normal", "force_mixed"):
        raise ValueError("V7 evaluation requires a supported explicit condition")
    if gate.force_open or bool(gate.force_mixed) != (condition == "force_mixed"):
        raise ValueError("V7 condition differs from routing/opening mode; learned gamma must stay enabled")
    return {"condition": condition,
            "gate_mode": {"force_mixed": bool(gate.force_mixed), "force_open": False},
            "soft_code_sha256": None, "threshold_sha256": None, "soft_read_enabled": False}


def reconstruct_selected(run, *, device="cuda:0", condition="normal"):
    """Verify frozen inputs and completed selection before loading the 8B model."""
    if condition not in ("normal", "force_mixed"):
        raise ValueError("normal_softread requires a frozen, implemented static-code and threshold contract")
    import train_v7_curriculum as training
    from train_v5_curriculum import verify_selection_resume

    run = Path(run)
    config, contract = read_json(run / "config.json"), read_json(run / "method_contract.json")
    arm = validate_arm(config.get("readout_arm"))
    if (config.get("arm") != arm or contract.get("schema") != training.SCHEMA
            or contract.get("arm") != arm or contract.get("readout_arm") != arm
            or file_sha(run / "config.json") != contract.get("config_sha256")):
        raise ValueError("training config, arm or checkpoint contract differs")
    if contract.get("validation", {}).get("max_new_tokens") != MAX_NEW_TOKENS:
        raise ValueError("V7 evaluation requires the frozen 256-token generation budget")
    expected_runtime = (training.v7_protocol_contract(config)
        if config.get("write_mode") == "fixed_bias_corrected_ema" else training.v7_protocol_contract())
    if (contract.get("v7_runtime") != expected_runtime
            or contract.get("training_condition") != "normal"
            or contract.get("soft_read_training") is not False
            or contract.get("additional_losses") != []
            or contract.get("validation", {}).get("condition") != "normal"
            or contract.get("validation", {}).get("schema") != training.VALIDATION_SCHEMA
            or contract.get("protocol") != contract.get("input_files", {}).get("protocol")):
        raise ValueError("V7 runtime, training condition, protocol or selection contract differs")
    for relative, digest in contract["sources"].items():
        path = ROOT / relative
        if not path.resolve().is_relative_to(ROOT.resolve()) or file_sha(path) != digest:
            raise ValueError("evaluation is not using the frozen training source: " + relative)
    for name, record in contract["input_files"].items():
        if config.get(name) != record["path"] or file_sha(record["path"]) != record["sha256"]:
            raise ValueError("training input identity differs: " + name)
    worlds, manifest, schedule, val_plan, frozen = training.load_frozen_inputs(
        config["dataset"], config["curriculum"], config["schedule"], config["validation_plan"], seed=config["seed"],
        inputs_manifest=config["inputs_manifest"], inputs_manifest_sha256=config["inputs_manifest_sha256"])
    joint = None
    if bool(config.get("joint_inputs_manifest")) != bool(config.get("joint_inputs_manifest_sha256")):
        raise ValueError("joint training inputs require both manifest and SHA256")
    if config.get("raw_inputs_manifest") and not config.get("joint_inputs_manifest"):
        raise ValueError("raw training inputs require a frozen joint manifest")
    if config.get("joint_inputs_manifest"):
        schedule, _, joint = training.load_joint_inputs(
            config["joint_inputs_manifest"], config["joint_inputs_manifest_sha256"],
            schedule, config["schedule"], raw_manifest_path=config.get("raw_inputs_manifest"))
        if schedule["interleaving"]["qa_per_raw"] != 4 or schedule["interleaving"]["raw_loss_weight"] != 1.:
            raise ValueError("joint training requires one unit-weight raw update per four intact QA updates")
        frozen = {**frozen, "joint_inputs": joint}
    if contract.get("joint_inputs") != joint:
        raise ValueError("reconstructed joint inputs differ from the training contract")
    if (contract.get("frozen_input_files") != frozen["source_files"]
            or read_json(run / "frozen_inputs.json") != frozen
            or read_json(run / "data_manifest.json") != manifest
            or contract.get("dataset_sha256") != manifest["dataset_sha256"]
            or contract.get("schedule_sha256") != canonical(schedule)
            or contract["validation"].get("plan_sha256") != val_plan["plan_sha256"]):
        raise ValueError("frozen schedule, dataset or validation identity differs")
    summary = read_json(run / "summary.json")
    if (summary.get("schema") != training.SCHEMA or summary.get("status") != "complete"
            or summary.get("readout_arm") != arm or summary.get("evaluation_checkpoint") != "best.pt"
            or summary.get("joint_inputs") != joint):
        raise ValueError("evaluation requires a completed V7 curriculum and selected best checkpoint")
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    final = torch.load(run / "final.pt", map_location="cpu", weights_only=False)
    for name, saved in (("best", best), ("final", final)):
        if (saved.get("schema") != training.SCHEMA or saved.get("method_contract") != contract
                or saved.get("gate") is not None or saved.get("readout_arm") != arm
                or saved.get("step") != saved.get("curriculum_cursor")
                or saved.get("step") != saved.get("ledger", {}).get("attempted_updates")):
            raise ValueError(name + " checkpoint architecture, arm, cursor or contract differs")
    if (final["step"] != schedule["updates"] or summary.get("ledger") != final["ledger"]
            or final["ledger"].get("question_exposures") != schedule["question_exposures"]):
        raise ValueError("final checkpoint and summary did not complete the frozen budget")
    selection = final["ledger"].get("selection")
    if (not selection or selection.get("readout_arm") != arm
            or summary.get("validation_selection") != selection):
        raise ValueError("final checkpoint and summary validation selections differ")
    verify_selection_resume(run, selection, contract)
    for entry in selection["history"]:
        evidence = read_json(_contained(run, entry["summary_file"]))
        receipt = evidence.get("runtime", {})
        if (evidence.get("schema") != training.VALIDATION_SCHEMA
                or evidence.get("status") != "complete" or evidence.get("readout_arm") != arm
                or evidence.get("writer_sha256") != entry["writer_sha256"]
                or receipt.get("architecture_schema") != training.SCHEMA
                or receipt.get("condition") != "normal"
                or receipt.get("protocol_sha256") != contract["protocol"]["sha256"]
                or evidence.get("scoring_contract", {}).get("condition") != "normal"
                or evidence.get("gate", {}).get("forced_mixed") is not False
                or evidence.get("gate", {}).get("forced_open") is not False):
            raise ValueError("saved validation evidence is not the normal V7 selection condition")
    chosen = [row for row in selection["history"] if row["step"] == selection["best_step"]]
    if (len(chosen) != 1 or not chosen[0]["eligible"] or not chosen[0]["full_plan"]
            or chosen[0]["macro_selection_accuracy"] != selection["best_score"]
            or chosen[0]["writer_sha256"] != selection["best_writer_sha256"]
            or best["step"] != selection["best_step"]
            or not 0 < best["step"] <= schedule["updates"]
            or tensor_hash(best["writer"].items()) != selection["best_writer_sha256"]):
        raise ValueError("best checkpoint differs from the final eligible validation selection")
    runtime_config = {**config, "device": device}
    runner, pool_contract = build_runner(runtime_config)
    try:
        if runner.readout_arm != arm or pool_contract != contract["pooling"]:
            raise ValueError("reconstructed readout arm or pooling contract differs")
        if tensor_hash(runner.writer.state_dict().items()) != contract["initial_writer_sha256"]:
            raise ValueError("reconstructed random writer initialization differs")
        if training.initialization_receipt(runner) != contract.get("writer_initialization"):
            raise ValueError("reconstructed V7 common-tensor initialization receipt differs")
        runner.writer.load_state_dict(best["writer"], strict=True)
        runner.writer.eval().requires_grad_(False)
        runner.pilot.base.eval().requires_grad_(False)
        training.pool_state_receipt(runner.writer, pool_contract)
        writer = tensor_hash(runner.writer.state_dict().items())
        if writer != selection["best_writer_sha256"]:
            raise ValueError("selected writer identity changed during reconstruction")
        runtime = {"schema": SCHEMA, "run": str(run.resolve()), "readout_arm": arm,
            "checkpoint": "best.pt", "checkpoint_sha256": file_sha(run / "best.pt"),
            "checkpoint_step": best["step"], "final_checkpoint_sha256": file_sha(run / "final.pt"),
            "completed_updates": schedule["updates"], "training_seed": config["seed"],
            "config_sha256": contract["config_sha256"], "contract_sha256": file_sha(run / "method_contract.json"),
            "dataset_sha256": manifest["dataset_sha256"], "data_manifest_sha256": file_sha(run / "data_manifest.json"),
            "selected_writer_sha256": writer, "initial_writer_sha256": contract["initial_writer_sha256"],
            "validation_plan_sha256": val_plan["plan_sha256"], "device": device,
            "model": config["model"], "input_files": contract["input_files"],
            "protocol": contract["protocol"], "v7_runtime": contract["v7_runtime"],
            **({"joint_inputs": joint} if joint is not None else {}),
            "selection_uses_test": False, "max_new_tokens": MAX_NEW_TOKENS,
            **configure_condition(runner, condition)}
        return runner, worlds, runtime
    except Exception:
        runner.close()
        raise


def read_frozen_plan(path, kind):
    plan = read_json(path)
    if ((kind == "test" and plan.get("schema") == evaluation_plan.TEST_SCHEMA)
            or (kind == "drift" and plan.get("schema") == evaluation_plan.DRIFT_SCHEMA)):
        evaluation_plan.verify_digest(plan)
        return plan
    if kind not in FROZEN_PLAN_FILES or file_sha(path) != FROZEN_PLAN_FILES[kind]:
        raise ValueError("V7 requires the frozen " + kind + " plan bytes")
    if kind == "test" and len(plan["items"]) != 6024:
        raise ValueError("V7 test must contain all 6,024 original occurrences")
    if kind == "drift" and (plan["total_tokens"] != 32768 or plan["total_segments"] != 256):
        raise ValueError("V7 drift must retain all 32,768 original natural tokens")
    return plan






def parameter_snapshot(runner):
    """Check frozen parameters in-process; model-file identities are bound above."""
    base = runner.pilot.base
    parameters = [("writer." + n, p) for n, p in runner.writer.named_parameters()]
    parameters += [("base." + n, p) for n, p in base.named_parameters()]
    seen = {id(p) for _, p in parameters}
    addons = [("pilot." + n, p) for n, p in runner.pilot.named_parameters()
              if id(p) not in seen] if hasattr(runner.pilot, "named_parameters") else []
    parameters += addons
    if any(p.requires_grad for _, p in parameters):
        raise ValueError("read-only campaign evaluation requires frozen writer and backbone")
    return {"writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "pilot_addons_sha256": tensor_hash(addons),
            "base_versions": {name: (id(p), p._version) for name, p in base.named_parameters()},
            "read_condition": condition_binding(runner),
            "gradients_sha256": tensor_hash((name, p.grad) for name, p in parameters if p.grad is not None)}


def assert_unchanged(runner, expected):
    if parameter_snapshot(runner) != expected:
        raise RuntimeError("read-only evaluation modified parameters or gradient buffers")


def _binding(kind, runtime, plan, runner):
    mode = condition_binding(runner)
    if any(key in runtime and runtime[key] != value for key, value in mode.items()):
        raise ValueError("runtime condition binding differs from the current V7 reader")
    return {"schema": SCHEMA, "kind": kind, "runtime": runtime,
            **mode,
            "readout_arm": runner.readout_arm, "plan_sha256": plan["plan_sha256"],
            "selected_writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "max_new_tokens": MAX_NEW_TOKENS, "selection_uses_results": False,
            "hotpot_statistics_contract": hotpot_statistics.analysis_contract(),
            "scoring_contract": scoring_contract(),
            "source_files": {name: file_sha(ROOT / "scripts" / name) for name in (
                "eval_v7_campaign.py", "v7_runtime.py", "v7_budget.py", "train_v7_curriculum.py",
                "v7_evaluation_plan.py", "v7_question_contract.py",
                "v7_readout.py", "v7_text_contract.py", "v7_answer_contract.py",
                "eval_v6_readout.py", "v6_readout_contract.py", "v6_single_gate_runtime.py", "v6_rolling_gate_runtime.py",
                "v6_hotpot_statistics.py", "report_v6_hotpot.py", "eval_hotpot_natural_drift.py",
                "eval_v5_rerun_references.py", "eval_v5_natural_drift.py", "eval_v4_natural_drift.py")}}


def _contained(root, relative):
    path = Path(root) / relative
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("evaluation artifact escapes its output directory")
    return path


def _completed(out, binding):
    path = Path(out) / "summary.json"
    if not path.is_file():
        return None
    summary = read_json(path)
    if summary.get("status") != "complete":
        return None
    if summary.get("binding_sha256") != canonical(binding):
        raise ValueError("completed evaluation belongs to a different binding")
    if "outputs_file" in summary and file_sha(_contained(out, summary["outputs_file"])) != summary["outputs_sha256"]:
        raise ValueError("completed evaluation outputs differ")
    if "attempt_summary_file" in summary and file_sha(_contained(out, summary["attempt_summary_file"])) != summary["attempt_summary_sha256"]:
        raise ValueError("completed evaluation attempt summary differs")
    return summary


def _new_attempt(out):
    for index in range(1, 10000):
        path = Path(out) / f"attempt_{index:04d}"
        if not path.exists():
            return path
    raise RuntimeError("too many evaluation attempts")


class CachedGenerationRunner:
    """Replay complete occurrences; never repeat their write/generation calls."""
    def __init__(self, runner, worlds, plan, directory, binding):
        self.runner, self.plan, self.directory = runner, plan, Path(directory)
        self.worlds = {w["id"]: w for w in worlds}
        self.binding_sha256 = canonical(binding)
        self.cursor, self.reused, self.new = 0, 0, 0
        self.pending = None

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def _expected(self, item):
        world = self.worlds[item["world_id"]]
        question = next(q for q in world["questions"] if q["id"] == item["question_id"])
        return {"schema": CACHE_SCHEMA, "binding_sha256": self.binding_sha256,
                "ordinal": self.cursor, "item": item, "question": question["question"]}

    def write_world(self, world):
        if self.pending is not None or self.cursor >= len(self.plan["items"]):
            raise RuntimeError("generation cache call sequence differs from the fixed plan")
        item = self.plan["items"][self.cursor]
        if world["id"] != item["world_id"] or canonical(world) != item["world_sha256"]:
            raise ValueError("generation cache received a different source world")
        path = self.directory / (canonical(item["id"]) + ".json")
        expected, cached = self._expected(item), None
        if path.is_file():
            cached = read_json(path)
            if (any(cached.get(k) != v for k, v in expected.items())
                    or cached.get("generation_sha256") != canonical(cached.get("generation"))):
                raise ValueError("cached occurrence or generated output identity differs")
        self.pending = (path, expected, cached)
        if cached is not None:
            validate_diagnostics(cached["generation"].get("v7_diagnostics"), condition_binding(self.runner))
            return None
        state = self.runner.write_world(world)
        self.write_diagnostics = copy.deepcopy(self.runner.last_write_diagnostics)
        if not isinstance(self.write_diagnostics, dict):
            raise RuntimeError("V7 write diagnostics are missing")
        self.runner.writer.readout_gate.reset_stats()
        return state

    def generate_question(self, state, question, limit=MAX_NEW_TOKENS):
        if self.pending is None or limit != MAX_NEW_TOKENS:
            raise ValueError("cached generation requires the fixed question order and 256-token limit")
        path, expected, cached = self.pending
        if question != expected["question"]:
            raise ValueError("cached generation question differs")
        if cached is None:
            generated = self.runner.generate_question(state, question, limit=limit)
            if (generated.get("provided_action_prefix") != "" or generated.get("vocabulary_mask") is not False
                    or generated.get("memory_readonly") is not True):
                raise RuntimeError("generation cannot be cached after a protocol violation")
            generated = {**generated, "max_new_tokens": limit,
                "v7_diagnostics": {"schema": DIAGNOSTICS_SCHEMA, **condition_binding(self.runner),
                    "write": self.write_diagnostics, "read": self.runner.writer.readout_gate.stats()},
                "termination": hotpot_statistics.termination_receipt(
                    generated, max_new_tokens=limit, eos_token_id=self.runner.pilot.eos)}
            validate_diagnostics(generated["v7_diagnostics"], condition_binding(self.runner))
            immutable_json(path, {**expected, "generation": generated, "generation_sha256": canonical(generated)})
            self.new += 1
        else:
            generated = cached["generation"]
            if generated.get("termination") != hotpot_statistics.termination_receipt(
                    generated, max_new_tokens=limit, eos_token_id=self.runner.pilot.eos):
                raise ValueError("cached generation termination receipt differs")
            self.reused += 1
        self.pending = None
        self.cursor += 1
        return copy.deepcopy(generated)


def validate_diagnostics(value, mode):
    if (not isinstance(value, dict) or value.get("schema") != DIAGNOSTICS_SCHEMA
            or any(value.get(k) != v for k, v in mode.items())
            or not isinstance(value.get("write"), dict) or not isinstance(value.get("read"), dict)
            or value["read"].get("forced_open") is not False
            or value["read"].get("forced_mixed") != mode["gate_mode"]["force_mixed"]):
        raise ValueError("cached V7 write/read diagnostics or condition differs")
    # Reject tensors, non-JSON values and nonfinite numbers before publication.
    json.dumps(value, allow_nan=False)


def _read_summary(reads):
    count = sum(r["matched_read_positions"] for r in reads)
    result = {"occurrences": len(reads), "matched_read_positions": count}
    for key in ("mean_opening", "closed_fraction", "fully_open_fraction", "mixed_selection_fraction",
                "occurrence_selection_fraction", "mean_soft_mixed_probability", "mean_selected_value_norm",
                "mean_injected_norm"):
        result[key] = None if not count else sum(
            r[key] * r["matched_read_positions"] for r in reads if r["matched_read_positions"]) / count
    for key, reduce in (("ell_min", min), ("ell_max", max),
                        ("pre_clamp_score_min", min), ("pre_clamp_score_max", max)):
        values = [r[key] for r in reads if r.get(key) is not None]
        result[key] = reduce(values) if values else None
    for key in ("selected_index_counts", "available_occurrence_count_histogram", "opening_histogram", "ell_histogram"):
        values = [r[key] for r in reads if r.get(key) is not None]
        if values and len({len(v) for v in values}) != 1:
            raise ValueError("V7 histogram bins changed within an evaluation")
        result[key] = [sum(v[i] for v in values) for i in range(len(values[0]))] if values else None
    for key in ("opening_bin_edges", "ell_bin_edges"):
        values = [r[key] for r in reads if key in r]
        if values and any(value != values[0] for value in values):
            raise ValueError("V7 histogram edges changed within an evaluation")
        result[key] = values[0] if values else None
    return result


def _write_summary(writes):
    result = {"worlds": len(writes), "budget_bound_worlds": sum(w["budget_bound_any_block"] for w in writes),
        "mean_surviving_rows": sum(w["surviving_rows"] for w in writes) / len(writes),
        "mean_frequency_sum": sum(w["frequency_sum"] for w in writes) / len(writes)}
    result["budget_bound_world_fraction"] = result["budget_bound_worlds"] / len(writes)
    blocks = [block for write in writes for block in write["budget_blocks"]]
    result["budget_blocks"] = len(blocks)
    result["bound_budget_blocks"] = sum(block["bound"] for block in blocks)
    result["budget_bound_block_rate"] = result["bound_budget_blocks"] / len(blocks) if blocks else None
    # Quantiles cannot be pooled from quantiles. Keep exact per-world quantiles
    # in by_world; only combine count, mean and second moment globally.
    for key in ("fill", "z", "m", "beta", "alpha", "beta_logit", "same_key_old_new_cosine"):
        values = [w[key] for w in writes if w.get(key, {}).get("count", 0)]
        n = sum(v["count"] for v in values)
        mean = sum(v["count"] * v["mean"] for v in values) / n if n else None
        variance = max(0., sum(v["count"] * (v["std"]**2 + v["mean"]**2) for v in values) / n - mean**2) if n else None
        result[key] = {"count": n, "mean": mean, "std": None if variance is None else variance**.5}
    return result


def summarize_diagnostics(rows, mode):
    worlds, families = {}, defaultdict(list)
    for row in rows:
        value = row.get("v7_diagnostics", row.get("generation", {}).get("v7_diagnostics"))
        validate_diagnostics(value, mode)
        world_id = row["world_id"]
        if world_id not in worlds:
            worlds[world_id] = {"family": row["family"], "write": value["write"], "reads": []}
        elif worlds[world_id]["write"] != value["write"] or worlds[world_id]["family"] != row["family"]:
            raise ValueError("repeated source-world write diagnostics differ")
        worlds[world_id]["reads"].append(value["read"])
    if not worlds:
        raise ValueError("V7 evaluation has no completed diagnostics")
    for value in worlds.values():
        families[value["family"]].append(value)
    aggregate = lambda values: {"write": _write_summary([v["write"] for v in values]),
                               "read": _read_summary([r for v in values for r in v["reads"]])}
    return {"schema": "v7_evaluation_diagnostics_v1", **mode,
        "scope": "write summaries count unique worlds; read summaries count every question or natural segment, including cache reuse",
        "overall": aggregate(list(worlds.values())),
        "by_family": {name: aggregate(values) for name, values in sorted(families.items())},
        "by_world": {name: {"family": v["family"], "write": v["write"], "read": _read_summary(v["reads"])}
                     for name, v in sorted(worlds.items())}}


def _hotpot_type_metrics(rows, worlds):
    lookup = {w["id"]: w for w in worlds}
    groups = {}
    for kind in ("bridge", "comparison"):
        selected = [row for row in rows if row.get("family") == "hotpotqa"
                    and lookup[row["world_id"]]["metadata"].get("type") == kind]
        if selected:
            groups[kind] = readout._metrics(selected)
    return groups


def _group_metrics(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: readout._metrics(values) for name, values in sorted(groups.items())}


@torch.no_grad()
def evaluate_cached(runner, worlds, runtime, plan, out, *, kind):
    if kind != "test":
        raise ValueError("V7 cached generation evaluates only the frozen test occurrences")
    verify = evaluation_plan.verify_test_plan if plan.get("schema") == evaluation_plan.TEST_SCHEMA else readout.verify_plan
    verify(plan, worlds, dataset_sha256=runtime["dataset_sha256"], split="test")
    out = Path(out)
    binding = _binding(kind, runtime, plan, runner)
    immutable_json(out / "binding.json", binding)
    immutable_json(out / "plan.json", plan)
    complete = _completed(out, binding)
    if complete is not None:
        return complete
    before = parameter_snapshot(runner)
    cached = CachedGenerationRunner(runner, worlds, plan, out / "generations", binding)
    attempt = _new_attempt(out)
    manifest = {"schema": SCHEMA, "status": "running", "kind": kind,
                **condition_binding(runner),
                "readout_arm": runner.readout_arm, "binding_sha256": canonical(binding),
                "plan_sha256": plan["plan_sha256"], "selection_uses_results": False,
                "attempt_directory": attempt.name, "optimizer_steps": 0}
    dump(out / "summary.json", manifest)
    try:
        template = inspect.unwrap(readout.evaluate_plan)
        evaluate = adapt_evaluator(template, EVALUATION_SCHEMA, worlds=worlds, runner=cached)
        # Keep the legacy evaluator and its module globals immutable. Only the
        # private adapted call receives the final-test verifier for this schema.
        evaluate.__globals__["verify_plan"] = verify
        result = evaluate(cached, worlds, plan, attempt, dataset_sha256=runtime["dataset_sha256"],
                          runtime=runtime, max_new_tokens=MAX_NEW_TOKENS)
        assert_unchanged(runner, before)
        if cached.cursor != len(plan["items"]):
            raise RuntimeError("cached evaluation did not finish the frozen occurrences")
        with (attempt / "outputs.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        summary = {**result, **manifest, "status": "complete", "scoring_contract": scoring_contract(),
            "outputs_file": attempt.name + "/outputs.jsonl", "outputs_sha256": result["outputs_sha256"],
            "attempt_summary_file": attempt.name + "/summary.json",
            "attempt_summary_sha256": file_sha(attempt / "summary.json"),
            "generated_this_attempt": cached.new, "reused_completed_generations": cached.reused,
            "total_completed_generations": cached.cursor, "hotpot_by_type": _hotpot_type_metrics(rows, worlds),
            "by_family": _group_metrics(rows, "family"), "by_world": _group_metrics(rows, "world_id"),
            "v7_diagnostics": summarize_diagnostics(rows, condition_binding(runner)),
            "hotpot_generation_statistics": (None if plan.get("schema") == evaluation_plan.TEST_SCHEMA else
                hotpot_statistics.condition_statistics(rows, worlds, arm=runner.readout_arm)),
            "parameters_unchanged": True, "gradients_unchanged": True}
        if plan.get("schema") == evaluation_plan.TEST_SCHEMA:
            summary["new_test_stratification"] = evaluation_plan.summarize_test_results(rows, plan)
        if summary.get("forgetting_curve", {}).get("coverage", {}).get("historical_questions", 0):
            from plot_v7_forgetting import write_curve_artifacts
            summary["forgetting_curve_artifacts"] = write_curve_artifacts(
                {"V7": rows}, attempt / "forgetting_curve", arm=runner.readout_arm)
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**manifest, "status": "failed", "error": str(error),
            "generated_this_attempt": cached.new, "reused_completed_generations": cached.reused})
        raise






@torch.no_grad()
def _evaluate_drift_attempt(runner, worlds, runtime, plan, pool, pool_receipt, out, *, historical_plan=None):
    """Original drift metric calls, with a complete V7 state check and diagnostics."""
    import eval_hotpot_natural_drift as drift
    from v7_runtime import state_fingerprint
    indexed = verify_drift_plan(plan, worlds, runtime["dataset_sha256"], pool_receipt, historical_plan)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started, rows = time.monotonic(), []
    by_family, by_world = defaultdict(list), defaultdict(list)
    mode = condition_binding(runner)
    before = parameter_snapshot(runner)
    manifest = {"schema": "v7_natural_drift_evaluation_v1", "status": "running", "runtime": runtime,
        **mode, "plan_sha256": plan["plan_sha256"], "plan": plan, "pool": pool_receipt,
        "writer_sha256": before["writer_sha256"], "optimizer_steps": 0, "selection_uses_results": False}
    dump(out / "manifest.json", manifest)
    with (out / "segments.jsonl").open("x", encoding="utf-8") as handle:
        for item in plan["worlds"]:
            state = runner.write_world(indexed[item["world_id"]]).detach()
            stored = state_fingerprint(state)
            write = copy.deepcopy(runner.last_write_diagnostics)
            for index in item["segment_indices"]:
                runner.writer.readout_gate.reset_stats()
                row = drift.evaluate_segment(runner, state, pool[index], index)
                row.update(world_id=item["world_id"], group_id=item["group_id"], family=item["family"],
                    v7_diagnostics={"schema": DIAGNOSTICS_SCHEMA, **mode,
                                    "write": write, "read": runner.writer.readout_gate.stats()})
                validate_diagnostics(row["v7_diagnostics"], mode)
                if state_fingerprint(state) != stored:
                    raise RuntimeError("natural evaluation modified V7 stored memory")
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
                rows.append(row)
                by_family[item["family"]].append(row)
                by_world[item["world_id"]].append(row)
            print(json.dumps({"event": "drift_world_complete", "world_id": item["world_id"],
                              "segments": len(rows), "seconds": time.monotonic() - started}), flush=True)
    assert_unchanged(runner, before)
    if len(rows) != plan["total_segments"] or sum(row["tokens"] for row in rows) != plan["total_tokens"]:
        raise RuntimeError("natural evaluation did not finish its frozen budget")
    metrics = drift.aggregate(rows)
    summary = {**manifest, "status": "complete", "parameters_unchanged": True, "gradients_unchanged": True,
        "memory_readonly": True, "global_token_weighted": metrics,
        "by_family": {name: drift.aggregate(values) for name, values in sorted(by_family.items())},
        "by_world": {name: {**drift.aggregate(values), "family": indexed[name]["family"],
            "source_blocks": len(indexed[name]["blocks"]), "hotpot_type": indexed[name].get("metadata", {}).get("type")}
            for name, values in sorted(by_world.items())},
        "v7_diagnostics": summarize_diagnostics(rows, mode),
        "review_thresholds": plan["thresholds"],
        "within_sample_review_thresholds": metrics["empty_hidden_exact"] and all(
            metrics[name] <= ceiling for name, ceiling in plan["thresholds"].items()),
        "threshold_interpretation": plan["threshold_role"],
        "raw_sha256": file_sha(out / "segments.jsonl"), "seconds": time.monotonic() - started}
    if plan.get("schema") == evaluation_plan.DRIFT_SCHEMA:
        summary["filled_small_world_stratification"] = evaluation_plan.summarize_filled_drift_results(rows, plan, drift.aggregate)
    dump(out / "summary.json", summary)
    return summary


@torch.no_grad()
def evaluate_drift(runner, worlds, runtime, plan, pool, pool_receipt, out, *, historical_plan=None):
    import eval_hotpot_natural_drift as drift
    verify_drift_plan(plan, worlds, runtime["dataset_sha256"], pool_receipt, historical_plan)
    if plan["thresholds"] != drift.THRESHOLDS:
        raise ValueError("natural drift review thresholds changed")
    out = Path(out)
    binding = {**_binding("drift", runtime, plan, runner), "pool": pool_receipt}
    immutable_json(out / "binding.json", binding)
    immutable_json(out / "plan.json", plan)
    complete = _completed(out, binding)
    if complete is not None:
        if file_sha(_contained(out, complete["segments_file"])) != complete["raw_sha256"]:
            raise ValueError("completed drift segments differ")
        return complete
    before, attempt = parameter_snapshot(runner), _new_attempt(out)
    manifest = {"schema": SCHEMA, "kind": "drift", "status": "running", "readout_arm": runner.readout_arm,
        **condition_binding(runner),
        "binding_sha256": canonical(binding), "selection_uses_results": False,
        "attempt_directory": attempt.name, "resume_scope": "completed whole evaluation only; an interrupted attempt is retained and recomputed in a new directory"}
    dump(out / "summary.json", manifest)
    try:
        result = _evaluate_drift_attempt(runner, worlds, runtime, plan, pool, pool_receipt, attempt,
                                         historical_plan=historical_plan)
        assert_unchanged(runner, before)
        summary = {**result, **manifest, "status": "complete",
            "segments_file": attempt.name + "/segments.jsonl",
            "attempt_summary_file": attempt.name + "/summary.json",
            "attempt_summary_sha256": file_sha(attempt / "summary.json")}
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**manifest, "status": "failed", "error": str(error)})
        raise


def verify_drift_plan(plan, worlds, dataset_sha256, pool_receipt, historical_plan=None):
    import eval_hotpot_natural_drift as drift
    if plan.get("schema") == evaluation_plan.DRIFT_SCHEMA:
        if historical_plan is None:
            raise ValueError("filled drift requires the separate original historical plan for overlap verification")
        return evaluation_plan.verify_filled_drift_plan(plan, worlds, dataset_sha256, pool_receipt, historical_plan)
    return drift.verify_plan(plan, worlds, dataset_sha256, pool_receipt)


def bind_evaluation_dataset(runtime, training_worlds, evaluation_worlds, manifest, path, plan):
    """Use an explicit held-out source file without rewriting training identity."""
    if manifest.get("dataset_sha256") != plan.get("dataset_sha256") or file_sha(path) != manifest["dataset_sha256"]:
        raise ValueError("explicit evaluation source file does not match its frozen plan")
    group_splits = {}
    for world in [*training_worlds, *evaluation_worlds]:
        groups = [world["group_id"], *world.get("metadata", {}).get("dependency_group_ids", [])]
        for group in groups:
            if group in group_splits and group_splits[group] != world["split"]:
                raise ValueError("evaluation source/dependency crosses a training or validation split")
            group_splits[group] = world["split"]
    return {**runtime, "training_dataset_sha256": runtime["dataset_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "evaluation_dataset": {"path": str(Path(path).resolve()), "sha256": manifest["dataset_sha256"],
                               "manifest": copy.deepcopy(manifest)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("test", "drift"), required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="normal")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-plan", type=Path)
    parser.add_argument("--evaluation-dataset", type=Path,
                        help="explicit frozen evaluation JSONL, e.g. original worlds for historical drift or expanded new test worlds")
    parser.add_argument("--drift-plan", type=Path)
    parser.add_argument("--historical-drift-plan", type=Path,
                        help="original byte-identical V6 drift plan; required with the new filled-small-world plan")
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.condition == "normal_softread":
        parser.error("normal_softread requires a frozen, implemented static-code and validation-threshold contract")
    config = read_json(args.run / "config.json")
    plan_root = Path(config["validation_plan"]).parent
    historical_plan = None
    if args.kind == "drift":
        if not args.pool or not args.pool_manifest or not args.drift_plan:
            parser.error("drift requires --drift-plan, --pool and --pool-manifest")
        from eval_v5_natural_drift import validate_pool
        plan = read_frozen_plan(args.drift_plan, "drift")
        if plan.get("schema") == evaluation_plan.DRIFT_SCHEMA:
            if not args.historical_drift_plan:
                parser.error("filled drift requires --historical-drift-plan for independent-segment verification")
            if file_sha(args.historical_drift_plan) != FROZEN_PLAN_FILES["drift"]:
                raise ValueError("historical drift plan bytes changed")
            historical_plan = read_json(args.historical_drift_plan)
        pool, pool_receipt = validate_pool(args.pool, args.pool_manifest)
    else:
        plan = read_frozen_plan(args.test_plan or plan_root / "test_plan.json", "test")
    evaluation_worlds = evaluation_manifest = None
    if args.evaluation_dataset:
        evaluation_worlds, evaluation_manifest = evaluation_plan.load_evaluation_worlds(args.evaluation_dataset)
        if evaluation_manifest["dataset_sha256"] != plan["dataset_sha256"]:
            raise ValueError("explicit evaluation dataset differs from frozen plan before model loading")
    runner, worlds, runtime = reconstruct_selected(args.run, device=args.device, condition=args.condition)
    try:
        if evaluation_worlds is not None:
            runtime = bind_evaluation_dataset(runtime, worlds, evaluation_worlds, evaluation_manifest,
                                               args.evaluation_dataset, plan)
            worlds = evaluation_worlds
        if args.kind == "test":
            result = evaluate_cached(runner, worlds, runtime, plan, args.out, kind="test")
        else:
            result = evaluate_drift(runner, worlds, runtime, plan, pool, pool_receipt, args.out,
                                    historical_plan=historical_plan)
        print(json.dumps({"status": result["status"], "kind": args.kind, "readout_arm": runner.readout_arm,
                          "condition": args.condition,
                          "out": str(args.out.resolve()), "completed_generations": result.get("total_completed_generations")}), flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()

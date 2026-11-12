"""Read-only V6 selected-checkpoint tests, drift and paired 8B references.

Test and reference generations are cached atomically per frozen occurrence.
Interrupted evaluations retain their attempt directories and reuse verified
completed generations. A completed evaluation is verified and returned without
regeneration or replacement. Drift uses the pre-registered V6 plan including
HotpotQA; an interrupted attempt is retained and a new attempt is recorded.
No test, drift, reference or loose score can select a checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import torch

import eval_v6_readout as readout
import v6_hotpot_statistics as hotpot_statistics
from eval_v5_curriculum import canonical, file_sha
from eval_v5_rerun_references import public_context, generate_base_prompt
from train_v4_e01 import dump, tensor_hash
from v6_readout_contract import instruction, question_prompt, validate_arm


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v6_readonly_campaign_evaluation_v1"
CACHE_SCHEMA = "v6_frozen_occurrence_generation_v1"
MAX_NEW_TOKENS = 256
FROZEN_PLAN_FILES = {
    "test": "3dac448f3dd7f7cab60cd50606ce29c8abf231fede153125d06c93dac9d0e82d",
    "drift": "68dd6b04cdd8fdca8677442c9d1a858387c058ae2fb98aaeb3bf665d8fe1c3b2",
}
REFERENCE_COUNTS = {"hotpot_closed_book": 1000, "hotpot_full_context": 1000,
                    "babi_qa1_full_context": 1000, "babi_qa2_full_context": 1000}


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
    from v6_runtime import build_runner as build
    return build(config)


def reconstruct_selected(run, *, device="cuda:0"):
    """Verify frozen inputs and completed selection before loading the 8B model."""
    import train_v6_curriculum as training
    from train_v5_curriculum import verify_selection_resume

    run = Path(run)
    config, contract = read_json(run / "config.json"), read_json(run / "method_contract.json")
    arm = validate_arm(config.get("readout_arm"))
    if (config.get("arm") != arm or contract.get("schema") != training.SCHEMA
            or contract.get("arm") != arm or contract.get("readout_arm") != arm
            or file_sha(run / "config.json") != contract.get("config_sha256")):
        raise ValueError("training config, arm or checkpoint contract differs")
    if contract.get("validation", {}).get("max_new_tokens") != MAX_NEW_TOKENS:
        raise ValueError("V6 evaluation requires the frozen 256-token generation budget")
    for relative, digest in contract["sources"].items():
        path = ROOT / relative
        if not path.resolve().is_relative_to(ROOT.resolve()) or file_sha(path) != digest:
            raise ValueError("evaluation is not using the frozen training source: " + relative)
    for name, record in contract["input_files"].items():
        if config.get(name) != record["path"] or file_sha(record["path"]) != record["sha256"]:
            raise ValueError("training input identity differs: " + name)
    worlds, manifest, schedule, val_plan, frozen = training.load_frozen_inputs(
        config["dataset"], config["curriculum"], config["schedule"], config["validation_plan"], seed=config["seed"])
    if (contract.get("frozen_input_files") != frozen["source_files"]
            or read_json(run / "frozen_inputs.json") != frozen
            or read_json(run / "data_manifest.json") != manifest
            or contract.get("dataset_sha256") != manifest["dataset_sha256"]
            or contract.get("schedule_sha256") != canonical(schedule)
            or contract["validation"].get("plan_sha256") != val_plan["plan_sha256"]):
        raise ValueError("frozen schedule, dataset or validation identity differs")
    summary = read_json(run / "summary.json")
    if (summary.get("schema") != training.SCHEMA or summary.get("status") != "complete"
            or summary.get("readout_arm") != arm or summary.get("evaluation_checkpoint") != "best.pt"):
        raise ValueError("evaluation requires a completed V6 curriculum and selected best checkpoint")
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
        runner.writer.load_state_dict(best["writer"], strict=True)
        runner.writer.eval().requires_grad_(False)
        runner.pilot.base.eval().requires_grad_(False)
        from v6_runtime import pool_state_receipt
        pool_state_receipt(runner.writer, pool_contract)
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
            "selection_uses_test": False, "max_new_tokens": MAX_NEW_TOKENS}
        return runner, worlds, runtime
    except Exception:
        runner.close()
        raise


def read_frozen_plan(path, kind):
    if kind not in FROZEN_PLAN_FILES or file_sha(path) != FROZEN_PLAN_FILES[kind]:
        raise ValueError("V6 requires the frozen " + kind + " plan bytes")
    return read_json(path)


def full_context_prompt(tokenizer, question, context, *, arm):
    if not isinstance(question, str) or not question.strip() or not isinstance(context, str):
        raise ValueError("reference requires a public context and nonempty question")
    suffix = "\n\nQuestion: "
    declared = instruction(arm)
    if not declared.endswith(suffix):
        raise ValueError("readout instruction suffix changed")
    content = declared[:-len(suffix)] + "\n\nContext:\n" + context + suffix + question
    return tokenizer.apply_chat_template([{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def reference_plans(plan, *, expected_counts=REFERENCE_COUNTS):
    if plan.get("split") != "test":
        raise ValueError("references require the fixed test plan")
    conditions = {}
    for name, family in (("hotpot_closed_book", "hotpotqa"), ("hotpot_full_context", "hotpotqa"),
                         ("babi_qa1_full_context", "babi_qa1"), ("babi_qa2_full_context", "babi_qa2")):
        items = [copy.deepcopy(item) for item in plan["items"]
                 if item["family"] == family and item["stratum"] == "official_base/" + family
                 and item["role"] == "base" and item["variant"] == "base"]
        value = {"schema": plan["schema"], "split": "test", "seed": plan["seed"],
            "dataset_sha256": plan["dataset_sha256"], "counts": {"questions": len(items)},
            "items": items, "strata": sorted({item["stratum"] for item in items}),
            "parent_test_plan_sha256": plan["plan_sha256"], "reference_condition": name,
            "selection_uses_model_outputs": False,
            "sampling": "same official-base test occurrences; no resampling or support-based filtering"}
        conditions[name] = {**value, "plan_sha256": canonical(value)}
    actual = {name: len(value["items"]) for name, value in conditions.items()}
    if actual != expected_counts:
        raise ValueError(f"reference generation counts differ: {actual} != {expected_counts}")
    if [i["id"] for i in conditions["hotpot_closed_book"]["items"]] != [
            i["id"] for i in conditions["hotpot_full_context"]["items"]]:
        raise ValueError("HotpotQA references must use identical official test occurrences")
    return conditions


def parameter_snapshot(runner):
    """Check frozen parameters in-process; model-file identities are bound above."""
    base = runner.pilot.base
    parameters = [("writer." + n, p) for n, p in runner.writer.named_parameters()]
    parameters += [("base." + n, p) for n, p in base.named_parameters()]
    if any(p.requires_grad for _, p in parameters):
        raise ValueError("read-only campaign evaluation requires frozen writer and backbone")
    return {"writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "base_versions": {name: (id(p), p._version) for name, p in base.named_parameters()},
            "gradients_sha256": tensor_hash((name, p.grad) for name, p in parameters if p.grad is not None)}


def assert_unchanged(runner, expected):
    if parameter_snapshot(runner) != expected:
        raise RuntimeError("read-only evaluation modified parameters or gradient buffers")


def _binding(kind, runtime, plan, runner):
    return {"schema": SCHEMA, "kind": kind, "runtime": runtime,
            "readout_arm": runner.readout_arm, "plan_sha256": plan["plan_sha256"],
            "selected_writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "max_new_tokens": MAX_NEW_TOKENS, "selection_uses_results": False,
            "hotpot_statistics_contract": hotpot_statistics.analysis_contract(),
            "source_files": {name: file_sha(ROOT / "scripts" / name) for name in (
                "eval_v6_campaign.py", "eval_v6_readout.py", "v6_readout_contract.py",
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
        return None if cached is not None else self.runner.write_world(world)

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
                "termination": hotpot_statistics.termination_receipt(
                    generated, max_new_tokens=limit, eos_token_id=self.runner.pilot.eos)}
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


def _hotpot_type_metrics(rows, worlds):
    lookup = {w["id"]: w for w in worlds}
    groups = {}
    for kind in ("bridge", "comparison"):
        selected = [row for row in rows if row.get("family") == "hotpotqa"
                    and lookup[row["world_id"]]["metadata"].get("type") == kind]
        if selected:
            groups[kind] = readout._metrics(selected)
    return groups


@torch.no_grad()
def evaluate_cached(runner, worlds, runtime, plan, out, *, kind):
    readout.verify_plan(plan, worlds, dataset_sha256=runtime["dataset_sha256"], split="test")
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
                "readout_arm": runner.readout_arm, "binding_sha256": canonical(binding),
                "plan_sha256": plan["plan_sha256"], "selection_uses_results": False,
                "attempt_directory": attempt.name, "optimizer_steps": 0}
    dump(out / "summary.json", manifest)
    try:
        result = readout.evaluate_plan(cached, worlds, plan, attempt, dataset_sha256=runtime["dataset_sha256"],
                                      runtime=runtime, max_new_tokens=MAX_NEW_TOKENS)
        assert_unchanged(runner, before)
        if cached.cursor != len(plan["items"]):
            raise RuntimeError("cached evaluation did not finish the frozen occurrences")
        with (attempt / "outputs.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        summary = {**result, **manifest, "status": "complete",
            "outputs_file": attempt.name + "/outputs.jsonl", "outputs_sha256": result["outputs_sha256"],
            "attempt_summary_file": attempt.name + "/summary.json",
            "attempt_summary_sha256": file_sha(attempt / "summary.json"),
            "generated_this_attempt": cached.new, "reused_completed_generations": cached.reused,
            "total_completed_generations": cached.cursor, "hotpot_by_type": _hotpot_type_metrics(rows, worlds),
            "hotpot_generation_statistics": hotpot_statistics.condition_statistics(rows, worlds, arm=runner.readout_arm),
            "parameters_unchanged": True, "gradients_unchanged": True}
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**manifest, "status": "failed", "error": str(error),
            "generated_this_attempt": cached.new, "reused_completed_generations": cached.reused})
        raise


class FrozenReferenceRunner:
    """Provide the same arm instruction with no writes or native memory reads."""
    def __init__(self, runner, condition):
        if condition not in REFERENCE_COUNTS:
            raise ValueError("unknown frozen reference condition")
        self.runner, self.condition = runner, condition

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def write_world(self, world):
        return world  # No memory construction or writer invocation.

    def generate_question(self, world, question, limit=MAX_NEW_TOKENS):
        if limit != MAX_NEW_TOKENS:
            raise ValueError("reference generation limit must remain 256")
        if self.condition == "hotpot_closed_book":
            prompt = question_prompt(self.pilot.tokenizer, question, arm=self.readout_arm)
            public = {"source": "question only", "source_sentences": 0,
                      "public_input_sha256": canonical(question), "truncated": False}
        else:
            context, public = public_context(world)
            prompt = full_context_prompt(self.pilot.tokenizer, question, context, arm=self.readout_arm)
        generated = generate_base_prompt(self.pilot, prompt)
        return {**generated, "reference_condition": self.condition, "public_input": public,
                "official_source_id": world["metadata"].get("source_id"),
                "source_input_projection_sha256": world["metadata"].get("input_projection_sha256")}


@torch.no_grad()
def evaluate_references(runner, worlds, runtime, plan, out, *, expected_counts=REFERENCE_COUNTS):
    readout.verify_plan(plan, worlds, dataset_sha256=runtime["dataset_sha256"], split="test")
    conditions = reference_plans(plan, expected_counts=expected_counts)
    out = Path(out)
    binding = {**_binding("references", runtime, plan, runner), "expected_counts": expected_counts,
               "native_memory_enabled": False, "m1_reference": False}
    immutable_json(out / "binding.json", binding)
    immutable_json(out / "test_plan.json", plan)
    before = parameter_snapshot(runner)
    complete = _completed(out, binding)
    if complete is not None:
        for name, record in complete["conditions"].items():
            if file_sha(out / record["summary_file"]) != record["summary_sha256"]:
                raise ValueError("completed reference condition summary differs")
            evaluate_cached(FrozenReferenceRunner(runner, name), worlds, runtime,
                            conditions[name], out / name, kind="reference/" + name)
        return complete
    started, results = time.monotonic(), {}
    manifest = {"schema": SCHEMA, "status": "running", "kind": "references", "readout_arm": runner.readout_arm,
        "binding_sha256": canonical(binding), "parent_test_plan_sha256": plan["plan_sha256"],
        "expected_questions": expected_counts, "total_expected_generations": sum(expected_counts.values()),
        "selection_uses_results": False, "optimizer_steps": 0, "native_memory_enabled": False,
        "interpretation": "frozen 8B, each arm's own instruction; public full context or question-only; no M1, support labels, truncation or model selection"}
    dump(out / "manifest.json", manifest)
    try:
        for name, condition in conditions.items():
            results[name] = evaluate_cached(FrozenReferenceRunner(runner, name), worlds, runtime,
                                           condition, out / name, kind="reference/" + name)
            assert_unchanged(runner, before)
        actual = {name: value["overall"]["questions"] for name, value in results.items()}
        if actual != expected_counts:
            raise RuntimeError("references did not finish the fixed generation counts")
        summary = {**manifest, "status": "complete", "completed_questions": actual,
            "total_completed_generations": sum(actual.values()), "parameters_unchanged": True,
            "gradients_unchanged": True, "elapsed_seconds": time.monotonic() - started,
            "conditions": {name: {"summary_file": name + "/summary.json", "summary_sha256": file_sha(out / name / "summary.json"),
                "outputs_file": name + "/" + value["outputs_file"], "outputs_sha256": value["outputs_sha256"],
                "overall": value["overall"], "strata": value["strata"], "hotpot_by_type": value["hotpot_by_type"],
                "hotpot_generation_statistics": value["hotpot_generation_statistics"]}
                for name, value in results.items()}}
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**manifest, "status": "failed", "error": str(error),
                                    "completed_conditions": list(results)})
        raise


@torch.no_grad()
def evaluate_drift(runner, worlds, runtime, plan, pool, pool_receipt, out):
    import eval_hotpot_natural_drift as drift
    drift.verify_plan(plan, worlds, runtime["dataset_sha256"], pool_receipt)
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
        "binding_sha256": canonical(binding), "selection_uses_results": False,
        "attempt_directory": attempt.name, "resume_scope": "completed whole evaluation only; an interrupted attempt is retained and recomputed in a new directory"}
    dump(out / "summary.json", manifest)
    try:
        result = drift.evaluate(runner, worlds, runtime, plan, pool, pool_receipt, attempt)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("test", "drift", "references"), required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-plan", type=Path)
    parser.add_argument("--drift-plan", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--pool-manifest", type=Path)
    args = parser.parse_args(argv)
    config = read_json(args.run / "config.json")
    plan_root = Path(config["validation_plan"]).parent
    if args.kind == "drift":
        if not args.pool or not args.pool_manifest:
            parser.error("drift requires the frozen natural validation --pool and --pool-manifest")
        from eval_v5_natural_drift import validate_pool
        plan = read_frozen_plan(args.drift_plan or plan_root / "natural_drift_plan.json", "drift")
        pool, pool_receipt = validate_pool(args.pool, args.pool_manifest)
    else:
        plan = read_frozen_plan(args.test_plan or plan_root / "test_plan.json", "test")
    runner, worlds, runtime = reconstruct_selected(args.run, device=args.device)
    try:
        if args.kind == "test":
            result = evaluate_cached(runner, worlds, runtime, plan, args.out, kind="test")
        elif args.kind == "references":
            result = evaluate_references(runner, worlds, runtime, plan, args.out)
        else:
            result = evaluate_drift(runner, worlds, runtime, plan, pool, pool_receipt, args.out)
        print(json.dumps({"status": result["status"], "kind": args.kind, "readout_arm": runner.readout_arm,
                          "out": str(args.out.resolve()), "completed_generations": result.get("total_completed_generations")}), flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()

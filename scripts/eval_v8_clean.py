"""Evaluate a Qwen3-8B V8 clean checkpoint on its frozen validation inputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import inspect
import json
from pathlib import Path
import random

import torch

import eval_v6_readout as readout
import train_v7_curriculum as training
import v7_readout
from looped_delta_ngram import memory_qa_scoring
from v8_clean_raw_lm import raw_evaluate_episode, require_clean_runner


VALIDATION_SCHEMA = "v8_clean_8b_free_generation_v1"


def _selection_metrics(rows, *, plan, full_plan, arm):
    formal = len(plan["items"]) == sum(memory_qa_scoring.V75_VALIDATION_COUNTS.values())
    result = memory_qa_scoring.summarize_outputs(rows, arm=arm, plan=plan, full_plan=full_plan,
        expected_strata=memory_qa_scoring.V75_VALIDATION_STRATA if formal else None,
        expected_counts=memory_qa_scoring.V75_VALIDATION_COUNTS if formal else None)
    result.pop("schema")
    result.update(macro_selection_accuracy=result["lenient_macro"], macro_strict_accuracy=result["strict_macro"])
    return result


@contextmanager
def _validation_mode(runner):
    before, training_mode = training.rng_state(), runner.writer.training
    try:
        runner.writer.eval()
        with torch.no_grad():
            yield
    finally:
        runner.writer.train(training_mode)
        training.restore_rng(before)


def evaluate_plan(runner, worlds, plan, output_dir, *, dataset_sha256, max_new_tokens=256,
                  max_difficulty=None, runtime=None, arm=None):
    """Free-generate the planned R/X occurrences with their original scoring and selection contract."""
    require_clean_runner(runner, arm)
    if plan.get("split") != "val":
        raise ValueError("expected a frozen validation plan")
    evaluate = v7_readout.adapt_evaluator(inspect.unwrap(readout.evaluate_plan), VALIDATION_SCHEMA,
                                          worlds=worlds, runner=runner)
    evaluate.__globals__["verify_plan"] = training.verify_validation_plan
    evaluate.__globals__["summarize_outputs"] = _selection_metrics
    with _validation_mode(runner):
        result = evaluate(runner, worlds, plan, output_dir, dataset_sha256=dataset_sha256,
            max_new_tokens=max_new_tokens, max_difficulty=max_difficulty, arm=arm, runtime=runtime)
    result.update(readout="v8_clean", scoring_contract=memory_qa_scoring.policy_contract())
    training.dump(Path(output_dir) / "summary.json", result)
    return result


def evaluate_qa_loss(runner, worlds, plan, *, dataset_sha256):
    """Token-weighted teacher-forced full-target CE including the first token and EOS."""
    require_clean_runner(runner)
    indexed = training.verify_validation_plan(plan, worlds, dataset_sha256=dataset_sha256, split="val")
    total, tokens, rows = 0., 0, []
    with _validation_mode(runner):
        for item in plan["items"]:
            world = indexed[item["world_id"]]
            question = next(q for q in world["questions"] if q["id"] == item["question_id"])
            state = runner.write_world(world)
            score = runner.question_loss(state, question, action_supervised=True)
            value = float(score.full_loss_sum)
            if score.target_tokens <= 0 or not torch.isfinite(score.full_loss_sum).item():
                raise ValueError("empty or nonfinite QA target loss")
            total += value
            tokens += score.target_tokens
            rows.append({"id": item["id"], "world_id": world["id"], "question_id": question["id"],
                         "loss_sum": value, "target_tokens": score.target_tokens})
    return {"schema": "v8_clean_8b_qa_loss_v1", "status": "complete", "split": "val",
            "readout_arm": runner.readout_arm, "plan_sha256": plan["plan_sha256"], "dataset_sha256": dataset_sha256,
            "full_token_loss_sum": total, "target_tokens": tokens, "full_ce_nats_per_token": total / tokens,
            "selects_checkpoint": False, "questions": rows}


def evaluate_raw_validation(runner, episodes, directory, *, step, joint):
    with _validation_mode(runner):
        result = raw_evaluate_episode(runner, episodes, expected_split="val")
    result.update(status="complete", step=step, cursor="joint_optimizer_attempt",
                  writer_sha256=training.tensor_hash(runner.writer.state_dict().items()),
                  raw_manifest_sha256=joint["raw_manifest_sha256"], joint_schedule_sha256=joint["joint_schedule_sha256"],
                  selection_candidate=False, selects_checkpoint=False)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    training.dump(directory / "summary.json", result)
    return result


def load_checkpoint(run, checkpoint, *, device):
    """Validate the run, then strictly load only the single-card writer into its original native runner."""
    import train_v8_clean as trainer
    from v8_clean_runtime import build_runner, protocol_contract

    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    config_path = run / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    contract = json.loads((run / "method_contract.json").read_text(encoding="utf-8"))
    arm = config.get("arm")
    sources = trainer.source_fingerprints()
    # The November 24 run predates the inference-only expert-code switch.
    evaluator = "scripts/eval_v8_clean.py"
    original = "c01d6060e271b5fb580d18f476d4c9d0c24ec42eba53a90ef419dac589ce33ec"
    if contract.get("sources", {}).get(evaluator) == original:
        sources[evaluator] = original
    if (config.get("architecture") != trainer.SCHEMA or contract.get("schema") != trainer.SCHEMA
            or arm not in ("R", "X") or contract.get("readout_arm") != arm or config.get("readout_arm") != arm
            or contract.get("config_sha256") != training.file_sha(config_path)
            or contract.get("v8_clean") != protocol_contract() or contract.get("sources") != sources):
        raise ValueError("V8 clean run configuration, method or frozen sources differ")
    # Re-evaluation uses the original registered input and calibration files.
    for key, record in contract["input_files"].items():
        if config.get(key) != record["path"] or training.file_sha(record["path"]) != record["sha256"]:
            raise ValueError("checkpoint input differs: " + key)
    with checkpoint.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        checkpoint_sha = digest.hexdigest()
        stream.seek(0)
        saved = trainer._load_checkpoint(stream)
    cursor = saved.get("step")
    if (saved.get("schema") != trainer.SCHEMA or saved.get("method_contract") != contract
            or saved.get("readout_arm") != arm or type(cursor) is not int or cursor < 0
            or cursor != saved.get("curriculum_cursor") or cursor != saved.get("ledger", {}).get("attempted_updates")):
        raise ValueError("checkpoint method, readout arm or update cursor differs")
    weights, expected = saved["writer"], saved["writer_sha256"]
    del saved
    if training.tensor_hash(weights.items()) != expected:
        raise ValueError("checkpoint writer tensor hash differs")
    before = training.rng_state()
    try:
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        runner, pooling = build_runner({**config, "device": device})
    finally:
        training.restore_rng(before)
    try:
        require_clean_runner(runner, arm)
        if (training.canonical(pooling) != training.canonical(contract["pooling"])
                or runner.memory.initialization_receipt != contract["writer_initialization"]
                or training.tensor_hash(runner.writer.state_dict().items()) != contract["initial_writer_sha256"]):
            raise ValueError("reconstructed V8 clean calibration or initial writer differs")
        runner.writer.load_state_dict(weights, strict=True)
        if training.tensor_hash(runner.writer.state_dict().items()) != expected:
            raise ValueError("loaded writer differs from checkpoint")
        runner.writer.eval()
        return runner, config, contract, {"step": cursor, "checkpoint_sha256": checkpoint_sha,
                                          "writer_sha256": expected, "readout_arm": arm}
    except BaseException:
        runner.close()
        raise


def main(argv=None):
    import train_v8_clean as trainer

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="clean writer checkpoint from this run")
    parser.add_argument("--out", required=True, type=Path, help="new evidence directory")
    parser.add_argument("--kind", choices=("generation", "qa-loss", "raw-loss"), default="generation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expert-fallback", action="store_true", help="query-only 36-layer expert overlap >= 269")
    parser.add_argument("--expert-mu", type=Path, help="frozen November 5 TRAIN expert mean archive")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output directory already exists")
    runner, config, contract, receipt = load_checkpoint(args.run, args.checkpoint, device=args.device)
    stack = ExitStack()
    try:
        if args.expert_fallback:
            if args.expert_mu is None:
                parser.error("--expert-fallback requires --expert-mu")
            from v8_clean_expert import attach_expert, ExpertCodes
            stack.enter_context(attach_expert(runner, ExpertCodes.load(runner, args.expert_mu)))
            receipt.update(expert_fallback=True, expert_overlap_threshold=269)
        paths = {name: Path(config[name]) if config.get(name) is not None else None for name in (
            "dataset", "curriculum", "schedule", "validation_plan", "inputs_manifest", "joint_inputs_manifest",
            "raw_inputs_manifest", "worlds_index")}
        worlds, manifest, _, plan, raw, frozen = trainer.load_inputs(argparse.Namespace(seed=config["seed"], **paths))
        if (contract["dataset_sha256"] != manifest["dataset_sha256"] or plan["plan_sha256"] != contract["validation"]["plan_sha256"]
                or contract["frozen_input_files"] != frozen["source_files"] or contract["joint_inputs"] != frozen["joint_inputs"]):
            raise ValueError("checkpoint validation dataset, plan or frozen input identity differs")
        if args.kind == "generation":
            evaluate_plan(runner, worlds, plan, args.out, dataset_sha256=manifest["dataset_sha256"], runtime=receipt)
        elif args.kind == "qa-loss":
            result = evaluate_qa_loss(runner, worlds, plan, dataset_sha256=manifest["dataset_sha256"])
            args.out.mkdir(parents=True, exist_ok=False)
            training.dump(args.out / "summary.json", {**result, **receipt})
        else:
            evaluate_raw_validation(runner, raw["val"], args.out, step=receipt["step"], joint=contract["joint_inputs"])
        training.dump(args.out / "checkpoint.json", receipt)
    finally:
        stack.close()
        runner.close()


if __name__ == "__main__":
    main()

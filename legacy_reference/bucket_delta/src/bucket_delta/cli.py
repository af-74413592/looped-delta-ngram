"""Explicit prepare/train/evaluate commands; importing never launches work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _write_new(path, value):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return str(path)


def _prepared(path):
    from .training import open_schedule, canonical_hash, input_contract
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "bucket_delta_preparation_v1":
        raise ValueError("a bucket-delta preparation file is required")
    contract = payload["contract"]
    if canonical_hash(contract) != payload.get("contract_sha256"):
        raise ValueError("preparation contract hash differs")
    config = contract["config"]
    schedule = open_schedule(config, split="train")
    if input_contract(config, schedule) != contract:
        raise ValueError("prepared code, configuration, model or data changed")
    return config, schedule, contract


def _validation_inputs(config, path, plan_path):
    from .training import open_schedule
    from .data import resolve_questions
    data = open_schedule(config, path=path, split="val")
    records = [question for index in range(len(data))
               for question in resolve_questions(data[index], data.worlds)]
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8")) if plan_path else None
    return records, data.sha256, plan


def _write_validation(runner, inputs, checkpoint, step, output, *, generate=True, limit=256, reuse=False):
    import random
    import torch
    from .evaluation import evaluate_records
    from .training import canonical_hash, file_hash
    records, data_sha, plan = inputs
    metadata = {"checkpoint_step": step, "checkpoint_sha256": file_hash(checkpoint),
                "data_sha256": data_sha, "scoring_plan_sha256": canonical_hash(plan) if plan else None,
                "max_new_tokens": limit, "split": "val", "test_executed": False}
    if output.exists():
        if reuse:
            summary = json.loads((output / "summary.json").read_bytes())
            if (all(summary.get(k) == v for k, v in metadata.items())
                    and summary["predictions_sha256"] == file_hash(output / "predictions.jsonl")):
                return len(records)
        raise FileExistsError("evaluation requires a new output directory")
    training = runner.memory.training
    py_rng = random.getstate()
    device = runner.memory.device
    try:
        runner.memory.eval()
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            rows, summary = evaluate_records(runner, records, generate=generate,
                max_new_tokens=limit, scoring_plan=plan)
    finally:
        runner.memory.train(training)
        random.setstate(py_rng)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        predictions = staged / "predictions.jsonl"
        with predictions.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        _write_new(staged / "summary.json", {**summary, **metadata, "predictions_sha256": file_hash(predictions)})
        staged.rename(output)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bucket-delta")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="hash local code/data/weights without loading a model")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--output", required=True)
    train = commands.add_parser("train", help="explicitly run a prepared fixed curriculum")
    train.add_argument("--prepared", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--resume")
    train.add_argument("--validation-data", help="run greedy validation on the resident model after each checkpoint")
    train.add_argument("--validation-plan", help="fixed occurrence/stratum scoring plan for checkpoint validation")
    train.add_argument("--stop-after-step", type=int,
                       help="checkpoint and stop after this absolute update of the full prepared schedule")
    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint on a fixed VAL JSONL")
    evaluate.add_argument("--prepared", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--no-generate", action="store_true")
    evaluate.add_argument("--max-new-tokens", type=int, default=256)
    evaluate.add_argument("--scoring-plan", help="frozen occurrence/stratum registration")
    drift = commands.add_parser("evaluate-drift", help="fixed VAL natural-text off/on KL and argmax probes")
    drift.add_argument("--prepared", required=True)
    drift.add_argument("--checkpoint", required=True)
    drift_input = drift.add_mutually_exclusive_group(required=True)
    drift_input.add_argument("--data", help="resolved VAL drift JSONL")
    drift_input.add_argument("--plan", help="frozen natural drift plan")
    drift.add_argument("--worlds", help="original world JSONL referenced by the frozen plan")
    drift.add_argument("--pool", help="original validation.npy")
    drift.add_argument("--pool-manifest")
    drift.add_argument("--output", required=True)
    smoke = commands.add_parser("smoke", help="bounded CUDA optimizer updates with memory/timing measurements")
    smoke.add_argument("--prepared", required=True)
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--indices", type=int, nargs="+", default=[0], help="zero-based fixed schedule indices")
    audit = commands.add_parser("audit", help="offline tiny-Qwen CPU integration; no downloads")
    audit.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        from .training import open_schedule, canonical_hash, input_contract, load_run_config
        config = load_run_config(args.config)
        schedule = open_schedule(config, split="train")
        if config["training"]["steps"] > len(schedule):
            raise ValueError("prepared update count exceeds schedule length")
        contract = input_contract(config, schedule)
        result = {"schema": "bucket_delta_preparation_v1", "contract": contract,
                  "contract_sha256": canonical_hash(contract), "model_loaded": False}
        _write_new(args.output, result)
        print(json.dumps({"prepared": str(Path(args.output).resolve()),
                          "contract_sha256": result["contract_sha256"], "model_loaded": False}))
    elif args.command == "train":
        from .training import build_runner, train_records, training_end_step
        config, schedule, contract = _prepared(args.prepared)
        training_end_step(config["training"]["steps"], args.stop_after_step)
        if bool(args.validation_data) != bool(args.validation_plan):
            parser.error("--validation-data and --validation-plan must be supplied together")
        validator = None
        if args.validation_data:
            inputs = _validation_inputs(config, args.validation_data, args.validation_plan)
            def validator(runner, checkpoint, step):
                dest = Path(args.output).resolve() / "validation" / f"step_{step:06d}"
                _write_validation(runner, inputs, checkpoint, step, dest, reuse=True)
        runner = build_runner(config, restore_center=args.resume is not None)
        result = train_records(runner, schedule, args.output, settings=config["training"],
                               contract=contract, resume=args.resume, stop_after_step=args.stop_after_step,
                               validate_checkpoint=validator)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        from .checkpoint import load_checkpoint
        from .training import build_runner
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError("evaluation requires a new output directory")
        config, _, contract = _prepared(args.prepared)
        inputs = _validation_inputs(config, args.data, args.scoring_plan or config.get("scoring_plan"))
        runner = build_runner(config, restore_center=True)
        loaded = load_checkpoint(args.checkpoint, runner.memory, expected_contract=contract, restore_rng=False)
        count = _write_validation(runner, inputs, args.checkpoint, loaded["step"], output,
                                  generate=not args.no_generate, limit=args.max_new_tokens)
        print(json.dumps({"output": str(output), "examples": count, "split": "val"}))
    elif args.command == "evaluate-drift":
        from .checkpoint import load_checkpoint
        from .drift import evaluate_drift_records, load_frozen_drift_records, validate_pool
        from .training import build_runner, file_hash
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError("drift evaluation requires a new output directory")
        inputs, thresholds = {}, None
        if args.plan:
            if not all((args.worlds, args.pool, args.pool_manifest)):
                parser.error("--plan requires --worlds --pool --pool-manifest")
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            with Path(args.worlds).open(encoding="utf-8") as stream:
                worlds = [json.loads(line) for line in stream]
            pool, receipt = validate_pool(args.pool, args.pool_manifest)
            records = load_frozen_drift_records(plan, worlds, pool, receipt,
                dataset_sha256=file_hash(args.worlds))
            thresholds = plan.get("thresholds")
            inputs = {name: file_hash(getattr(args, name)) for name in ('plan', 'worlds', 'pool', 'pool_manifest')}
            del worlds, pool
        else:
            with Path(args.data).open(encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream]
            inputs = {"data": file_hash(args.data)}
        config, _, contract = _prepared(args.prepared)
        runner = build_runner(config, restore_center=True)
        loaded = load_checkpoint(args.checkpoint, runner.memory, expected_contract=contract, restore_rng=False)
        runner.memory.eval()
        rows, summary = evaluate_drift_records(runner, records, thresholds=thresholds)
        output.mkdir(parents=True)
        _write_new(output / "summary.json", {**summary, "checkpoint_step": loaded["step"],
            "checkpoint_sha256": file_hash(args.checkpoint), "input_sha256": inputs, "test_executed": False})
        with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps({"output": str(output), "worlds": len(records), "segments": len(rows), "split": "val"}))
    elif args.command == "smoke":
        from .smoke import run_smoke
        config, schedule, contract = _prepared(args.prepared)
        print(json.dumps(run_smoke(config, schedule, contract, args.output, indices=args.indices), indent=2))
    else:
        from .audit import run_cpu_audit
        print(json.dumps(run_cpu_audit(args.output), indent=2))

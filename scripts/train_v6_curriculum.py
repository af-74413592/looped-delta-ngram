"""Train paired V6 R/X readouts on the byte-frozen V5 rerun curriculum.

Both arms supervise every target token. The unchanged V5 update implementation
provides per-question graph release, a full-target denominator and exact no-op
updates when there is no writer gradient. No sampling or M1 import occurs here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch

import train_v5_curriculum as v5
from train_v5_curriculum import (append, canonical, dump, file_sha, load_worlds,
    read_jsonl, rng_state, restore_rng, tensor_hash, validation_event,
    verify_selection_resume)
from v6_readout_contract import ARMS, instruction, validate_arm

SCHEMA = "v6_curriculum_training_v1"
FROZEN_INPUTS = {
    "dataset": "c5090e084382da28012c540c80cea7f7b2228a04863302a24a603602f8c9a7c0",
    "curriculum": "1b1cd7ac5ce84c6231658599c17413715a716230322fe78be8a1505d80f682d9",
    "schedule": "f921b5ee697a5b484e41b48ce5e716facb697852ec7a645cf6503fd59d9f9141",
    "validation_plan": "cf4853be48b07cccf3af1aaa55349017112fa01fe55e73e8c3236e5268a783e5",
}
STAGE_UPDATES = (769, 5022, 4028, 4051, 4201, 7650, 7533, 4000, 13983)
QUESTIONS_PER_UPDATE = 4
PROTOCOL_SEED = 17


def build_runner(config):
    from v6_runtime import build_runner as construct
    return construct(config)


def pool_state_receipt(writer, contract):
    from v6_runtime import pool_state_receipt as receipt
    return receipt(writer, contract)


def load_frozen_inputs(dataset, curriculum, schedule, validation_plan, *, seed=17):
    """Require the original V5 bytes; validation never regenerates the stream."""
    from eval_v5_curriculum import VAL_COUNTS, verify_plan
    paths = {"dataset": Path(dataset), "curriculum": Path(curriculum),
             "schedule": Path(schedule), "validation_plan": Path(validation_plan)}
    for name, path in paths.items():
        if file_sha(path) != FROZEN_INPUTS[name]:
            raise ValueError("V6 requires the frozen V5 rerun " + name + " bytes")
    if seed != PROTOCOL_SEED:
        raise ValueError("V6 must retain the frozen V5 seed")
    worlds, manifest = load_worlds(paths["dataset"])
    curriculum_value = json.loads(paths["curriculum"].read_text(encoding="utf-8"))
    stream = json.loads(paths["schedule"].read_text(encoding="utf-8"))
    plan = json.loads(paths["validation_plan"].read_text(encoding="utf-8"))
    normalized = v5.normalize_curriculum(curriculum_value)
    if (stream.get("schema") != v5.CURRICULUM_SCHEMA or stream.get("seed") != seed
            or stream.get("curriculum") != normalized
            or tuple(s["updates"] for s in normalized["stages"]) != STAGE_UPDATES
            or any(s["questions_per_update"] != QUESTIONS_PER_UPDATE for s in normalized["stages"])):
        raise ValueError("frozen curriculum metadata or stage budgets differ")
    entries = stream.get("entries", [])
    total = sum(STAGE_UPDATES)
    if (stream.get("updates") != total or len(entries) != total
            or stream.get("question_exposures") != total * QUESTIONS_PER_UPDATE):
        raise ValueError("frozen schedule update/exposure budget differs")
    lookup = {(w["id"], q["id"]): (w, q) for w in worlds for q in w["questions"]}
    cursor = 0
    for index, stage in enumerate(normalized["stages"]):
        for entry in entries[cursor:cursor + stage["updates"]]:
            cursor += 1
            if (entry.get("step") != cursor or entry.get("stage_index") != index
                    or entry.get("stage") != stage["name"] or entry.get("warmup") != stage["warmup"]
                    or len(entry.get("questions", [])) != QUESTIONS_PER_UPDATE):
                raise ValueError("frozen schedule cursor, stage or accumulation differs")
            for selected in entry["questions"]:
                pair = selected.get("world_id"), selected.get("question_id")
                if pair not in lookup:
                    raise ValueError("frozen schedule references an unknown question")
                world, question = lookup[pair]
                if (world["split"] != "train" or world["difficulty"] > stage["max_difficulty"]
                        or question["kind"] not in stage["kind_weights"]):
                    raise ValueError("frozen schedule includes an ineligible question")
    verify_plan(plan, worlds, dataset_sha256=manifest["dataset_sha256"], split="val")
    if plan["counts"] != VAL_COUNTS:
        raise ValueError("formal V6 validation requires the fixed V5 counts")
    receipt = {"schema": "v6_frozen_v5_inputs_v1", "source_files": {
        name: {"path": str(path.resolve()), "sha256": FROZEN_INPUTS[name]}
        for name, path in paths.items()}, "schedule_sha256": canonical(stream),
        "validation_plan_sha256": plan["plan_sha256"], "seed": seed,
        "updates": total, "question_exposures": total * QUESTIONS_PER_UPDATE,
        "stage_updates": list(STAGE_UPDATES), "resampled": False,
        "target_token_budget": "arm-specific; recount after R/X target tokenization"}
    return worlds, manifest, stream, plan, receipt


def train_update(runner, optimizer, samples, *, arm, clip_norm=1.,
                 audit_first_token_gradient=False):
    """Keep V5 full-CE math while naming X's first token as answer content."""
    validate_arm(arm)
    if getattr(runner, "readout_arm", None) != arm:
        raise ValueError("training readout arm differs from the runner")
    result = v5.train_update(runner, optimizer, samples, arm="format_supervised",
                            clip_norm=clip_norm, audit_action_gradient=audit_first_token_gradient)
    renames = {"action_tokens": "first_token_tokens", "action_loss_sum": "first_token_loss_sum",
        "optimized_action_tokens": "supervised_first_tokens",
        "action_potential_writer_gradient_norm": "first_token_writer_gradient_norm",
        "action_gradient_audited": "first_token_gradient_audited",
        "action_path_nonzero": "first_token_path_nonzero",
        "optimized_action_gradient_nonzero": "supervised_first_token_gradient_nonzero"}
    for row in result["questions"]:
        for old, new in renames.items():
            row[new] = row.pop(old)
        row["reference_needs_recall"] = row.pop("target_recall")
        row["target_has_recall"] = arm == "R" and row["reference_needs_recall"]
        row["first_token_is_action_choice"] = arm == "R"
        row["readout_arm"] = arm
        if row["optimization_loss_sum"] != row["full_token_loss_sum"]:
            raise RuntimeError("V6 must supervise the complete target in both arms")
    for old, new in (("action_gradient_questions", "first_token_gradient_questions"),
                     ("action_path_questions", "first_token_path_questions"),
                     ("action_gradient_audited_questions", "first_token_gradient_audited_questions")):
        result[new] = result.pop(old)
    result.update(readout_arm=arm, all_target_tokens_supervised=True)
    return result


def save_checkpoint(path, runner, optimizer, *, contract, cursor, ledger):
    value = {"schema": SCHEMA, "method_contract": copy.deepcopy(contract),
        "curriculum_cursor": cursor, "step": cursor, "ledger": copy.deepcopy(ledger),
        "writer": runner.writer.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": rng_state(), "gate": None, "readout_arm": runner.readout_arm,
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
    scripts = {"scripts/" + name for name in (
        "train_v6_curriculum.py", "v6_runtime.py", "v6_readout_contract.py", "eval_v6_readout.py",
        "train_v5_curriculum.py", "eval_v5_curriculum.py", "v5_curriculum_contract.py",
        "train_v4_e01.py", "v4_e01_data.py", "tiny_native_binding_probe.py",
        "calibrate_v4_excess_attention.py", "calibrate_v6.py", "prepare_v6_model_manifest.py")}
    sources = scripts | {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")}
    return {name: file_sha(ROOT / name) for name in sorted(sources)}


def parser_for_training():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "curriculum", "schedule", "validation-plan", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model")
    for name in ("frequencies", "tokenizer-verification", "model-manifest", "pool-calibration", "cap-calibration"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-sources", type=int, default=256)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--val-every", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-updates", type=int,
                        help="operational stop at an absolute cursor; never changes frozen budget")
    return parser


def main(argv=None):
    parser = parser_for_training()
    args = parser.parse_args(argv)
    if (args.checkpoint_every < 1 or args.val_every != 1024 or args.max_new_tokens != 256
            or not math.isfinite(args.lr) or args.lr != 3e-4
            or not math.isfinite(args.weight_decay) or args.weight_decay != .01):
        parser.error("V6 retains V5 lr=3e-4, decay=.01, val-every=1024 and max-new-tokens=256")
    if args.cache_sources < 0:
        parser.error("cache-sources must be nonnegative")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("stop-after-updates must be a positive absolute cursor")
    if args.prepare_only and args.resume:
        parser.error("prepare-only cannot resume a training run")
    worlds, manifest, schedule, val_plan, frozen = load_frozen_inputs(
        args.dataset, args.curriculum, args.schedule, args.validation_plan, seed=args.seed)
    schedule_sha = canonical(schedule)
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("refusing to replace a nonempty output directory")
    if args.prepare_only:
        args.out.mkdir(parents=True, exist_ok=True)
        dump(args.out / "data_manifest.json", manifest)
        dump(args.out / "frozen_inputs.json", frozen)
        dump(args.out / "summary.json", {"schema": SCHEMA, "status": "prepared", "arm": args.arm,
            "schedule_sha256": schedule_sha, "validation_plan_sha256": val_plan["plan_sha256"],
            "updates": schedule["updates"], "question_exposures": schedule["question_exposures"],
            "target_token_preflight": "pending verified model tokenizer", "gpu_preflight_passed": False,
            "weights_loaded": False, "resampled": False})
        return
    required = ("model", "frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration")
    if not all(getattr(args, name) for name in required):
        parser.error("training requires model, frequencies, tokenizer verification, model manifest and both calibrations")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("stop_after_updates", "resume")}
    config["readout_arm"] = args.arm
    if args.resume:
        original = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
        if original != config:
            raise ValueError("resume invocation differs from the saved execution config")
    from eval_v6_readout import preflight_targets, evaluate_plan, update_selection
    runner, pool_contract = build_runner(config)
    try:
        if runner.readout_arm != args.arm:
            raise ValueError("runtime returned the wrong readout arm")
        if any(p.requires_grad for p in runner.pilot.base.parameters()):
            raise RuntimeError("V6 backbone must be entirely frozen")
        target_preflight = preflight_targets(runner, worlds, val_plan, max_new_tokens=args.max_new_tokens)
        args.out.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            dump(args.out / "config.json", config)
        parameters = [p for p in runner.writer.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
        input_files = {name: {"path": config[name], "sha256": file_sha(getattr(args, name))}
                       for name in required if name != "model"}
        contract = {"schema": SCHEMA, "arm": args.arm, "readout_arm": args.arm,
            "dataset_sha256": manifest["dataset_sha256"], "config_sha256": file_sha(args.out / "config.json"),
            "schedule_sha256": schedule_sha, "frozen_input_files": frozen["source_files"],
            "initial_writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "initialization": "random writer with the same seed and bytes for R and X; no M1 migration",
            "pooling": pool_contract, "input_files": input_files, "instruction": instruction(args.arm),
            "max_block_tokens": 128, "source_blocks": "unchanged public sentence order and exact 128-token splitting",
            "lr": args.lr, "weight_decay": args.weight_decay, "trainable": "four-slot writer and two EBAP rho scalars only",
            "checkpoint_every": args.checkpoint_every,
            "first_token_gradient_audit": "first effective update per stage and every checkpoint interval",
            "readout_policy": "unmasked full-vocabulary autoregressive text; no injected output prefix",
            "supervision": "every R/X target token and EOS; denominator is this arm's complete target token count",
            "first_token_is_action_choice": args.arm == "R", "first_token_may_contain_answer": args.arm == "X",
            "validation": {"plan_sha256": val_plan["plan_sha256"], "dataset_sha256": manifest["dataset_sha256"],
                "counts": val_plan["counts"], "max_new_tokens": args.max_new_tokens, "every": args.val_every,
                "metric": "HotpotQA official EM; arm-specific strict answer accuracy for all other strata",
                "candidates": "final-stage relative intervals and final update; complete plan; strict improvement; earlier ties"},
            "sources": source_fingerprints()}
        cursor = 0
        ledger = {"attempted_updates": 0, "optimizer_steps": 0, "skipped_no_gradient_updates": 0,
            "question_exposures": 0, "target_tokens": 0, "no_gradient_questions": 0,
            "first_token_gradient_questions": 0, "first_token_path_questions": 0,
            "first_token_gradient_audited_questions": 0, "audited_stages": [], "selection": None,
            "training_seconds": 0., "no_gradient_by_kind": {}, "no_gradient_by_difficulty": {}}
        if args.resume:
            cursor, ledger = restore_checkpoint(args.resume, runner, optimizer, contract)
            if json.loads((args.out / "frozen_inputs.json").read_text(encoding="utf-8")) != frozen:
                raise ValueError("resume frozen input receipt differs")
            history = list(read_jsonl(args.out / "train.jsonl")) if (args.out / "train.jsonl").exists() else []
            if [row["step"] for row in history] != list(range(1, cursor + 1)):
                raise ValueError("resume log differs from checkpoint cursor; unsafe rewind rejected")
            if cursor > schedule["updates"]:
                raise ValueError("resume cursor exceeds frozen schedule")
            verify_selection_resume(args.out, ledger["selection"], contract)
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
        stop = {"requested": False}
        def request_stop(*_):
            stop["requested"] = True
        old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        started, prior_seconds = time.monotonic(), ledger["training_seconds"]
        backbone_versions = {name: p._version for name, p in runner.pilot.base.named_parameters()}
        try:
            for entry in schedule["entries"][cursor:]:
                samples = [(indexed[q["world_id"]], questions[(q["world_id"], q["question_id"])])
                           for q in entry["questions"]]
                audit = entry["stage_index"] not in ledger["audited_stages"] or (cursor + 1) % args.checkpoint_every == 0
                row = train_update(runner, optimizer, samples, arm=args.arm, audit_first_token_gradient=audit)
                cursor += 1
                ledger["attempted_updates"] = cursor
                ledger["optimizer_steps"] += int(row["optimizer_step_applied"])
                ledger["skipped_no_gradient_updates"] += int(row["skipped_no_gradient"])
                for key in ("question_exposures", "target_tokens", "no_gradient_questions", "first_token_gradient_questions",
                            "first_token_path_questions", "first_token_gradient_audited_questions"):
                    ledger[key] += row[key]
                if row["optimizer_step_applied"] and audit and entry["stage_index"] not in ledger["audited_stages"]:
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
                event = validation_event(schedule, cursor, args.val_every)
                if event["due"]:
                    directory = args.out / "validation" / f"step_{cursor:06d}"
                    validation = evaluate_plan(runner, worlds, val_plan, directory,
                        dataset_sha256=manifest["dataset_sha256"], max_new_tokens=args.max_new_tokens,
                        max_difficulty=event["max_difficulty"], runtime={"step": cursor, "stage": entry["stage"],
                            "selection_candidate": event["eligible"], "config_sha256": contract["config_sha256"]})
                    ledger["selection"], improved = update_selection(ledger["selection"], validation, step=cursor,
                        eligible=event["eligible"], relative_summary=(directory / "summary.json").relative_to(args.out).as_posix(),
                        summary_sha256=file_sha(directory / "summary.json"))
                    dump(args.out / "selection.json", ledger["selection"])
                    if improved:
                        ledger["training_seconds"] = prior_seconds + time.monotonic() - started
                        save_checkpoint(args.out / "best.pt", runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
                    print(json.dumps({"event": "validation", "step": cursor, "readout_arm": args.arm,
                        "selection_candidate": event["eligible"], "macro_selection_accuracy": validation["macro_selection_accuracy"],
                        "best_step": ledger["selection"]["best_step"], "best_score": ledger["selection"]["best_score"]}), flush=True)
                ledger["training_seconds"] = prior_seconds + time.monotonic() - started
                if args.stop_after_updates is not None and cursor >= args.stop_after_updates:
                    stop["requested"] = True
                if cursor % args.checkpoint_every == 0 or event["due"] or stop["requested"] or cursor == schedule["updates"]:
                    save_checkpoint(args.out / f"step_{cursor:06d}.pt", runner, optimizer,
                                    contract=contract, cursor=cursor, ledger=ledger)
                    dump(args.out / "latest.json", {"checkpoint": f"step_{cursor:06d}.pt", "cursor": cursor, "ledger": ledger})
                print(json.dumps({k: row[k] for k in ("step", "stage", "readout_arm", "full_ce_nats_per_token",
                    "optimization_nats_per_target_token", "target_tokens", "optimizer_step_applied", "no_gradient_questions")}), flush=True)
                if stop["requested"]:
                    break
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        if backbone_versions != {name: p._version for name, p in runner.pilot.base.named_parameters()}:
            raise RuntimeError("frozen backbone parameters changed")
        save_checkpoint(args.out / "final.pt", runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
        dump(args.out / "summary.json", {"schema": SCHEMA, "status": "complete" if cursor == schedule["updates"] else "interrupted",
            "arm": args.arm, "readout_arm": args.arm, "ledger": ledger, "schedule_sha256": schedule_sha,
            "writer_sha256": tensor_hash(runner.writer.state_dict().items()),
            "pool_state": pool_state_receipt(runner.writer, pool_contract), "backbone_unchanged": True,
            "evaluation_checkpoint": "best.pt" if ledger["selection"] and ledger["selection"]["best_step"] is not None else None,
            "validation_selection": ledger["selection"], "elapsed_seconds": ledger["training_seconds"]})
    finally:
        runner.close()


if __name__ == "__main__":
    main()

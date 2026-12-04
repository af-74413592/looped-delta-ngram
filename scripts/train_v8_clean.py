"""Train a fresh Qwen3-8B single-card R or X writer on the frozen 48,322-update curriculum."""
from __future__ import annotations

import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import shutil
import signal
from uuid import uuid4

from filelock import FileLock
import torch

import train_v7_curriculum as training
from v75_curriculum_inputs import load_frozen_inputs


SCHEMA = "v8_clean_8b_training_v1"
QA_MANIFEST = "5cffe797b5cf54881af8abc444fc18dc9809acd5564de61668a9fea1e38ccc7a"
JOINT_MANIFEST = "b632f85b42a702bcebf090d678ca0db594e9769913315723862be9daafa6037d"
JOINT_SCHEDULE = "b5d55fb01402ccef4c1881b2e35bf65108d555c46d2aaafa18e13a597745763c"
# The TRAIN/VAL export used by the frozen full-course 8B comparison.
WORLDS_INDEX = "ef8367c7e948513615cef7670dd151b58432ab11676a72d05b8be882dd505153"
ARTIFACTS = {
    "model_manifest": "46694cfdfde3f7d7bcb4b574ba7d3e5c8fa66aaba17fcb1537c792746e2c9634",
    "tokenizer_verification": "abbc88814696081b3b940fd73293a3c558334a6eea313a035d69a3d798c46a0b",
    "pool_calibration": "11330a0f052f218b31d75d7b05dda4db2c9bec827d7600b3c8492042e8452878",
    "cap_calibration": "c8717f2aea5ef0e61a4d9460d1c06bf4ef0eab05ef7cb9b8a74b1c2adfb7c1e2",
    "frequencies": "c18a54e4b07f8f76d4c9b0d473cd75f12766ae1e67877fe360657fff0b1a541d",
}
COUNTERS = ("no_gradient_questions", "first_token_gradient_questions", "first_token_path_questions",
            "first_token_gradient_audited_questions")


def parser_for_training():
    parser = training.v6.parser_for_training()
    parser.description = __doc__
    parser.allow_abbrev = False
    parser.set_defaults(checkpoint_every=1024)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--inputs-manifest", type=Path, required=True)
    parser.add_argument("--inputs-manifest-sha256", choices=(QA_MANIFEST,), default=QA_MANIFEST)
    parser.add_argument("--joint-inputs-manifest", type=Path, required=True)
    parser.add_argument("--joint-inputs-manifest-sha256", choices=(JOINT_MANIFEST,), default=JOINT_MANIFEST)
    parser.add_argument("--raw-inputs-manifest", type=Path, help="relocated frozen raw manifest")
    parser.add_argument("--worlds-index", type=Path,
                        help="use the verified full-course TRAIN/VAL export as --dataset")
    return parser


def _selected_worlds(dataset, index, qa, val):
    expected = {ref["world_id"]: "train" for entry in qa["entries"] for ref in entry["questions"]}
    for item in val["items"]:
        if expected.setdefault(item["world_id"], "val") != "val":
            raise ValueError("world is registered for both TRAIN and VAL")
    entries = index["entries"]
    if (index["schema"] != "bucket_delta_jsonl_index_v1" or dataset.name != index["file"]
            or dataset.stat().st_size != index["bytes"] or expected.keys() != entries.keys()
            or any(entries[wid]["split"] != split for wid, split in expected.items())):
        raise ValueError("world index differs from registered TRAIN/VAL populations")
    worlds = []
    with dataset.open("rb") as stream:
        for wid, info in entries.items():
            if stream.tell() != info["offset"]:
                raise ValueError("noncontiguous selected world offset")
            data = stream.read(info["bytes"])
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError("selected world bytes differ from the frozen export")
            world = json.loads(data)
            if world["id"] != wid or world["split"] != expected[wid]:
                raise ValueError("selected world identity differs")
            worlds.append(world)
    return worlds


def _indexed_qa_inputs(args):
    """Read the registered native curriculum with only its selected TRAIN/VAL worlds."""
    if training.file_sha(args.inputs_manifest) != QA_MANIFEST or training.file_sha(args.worlds_index) != WORLDS_INDEX:
        raise ValueError("unexpected frozen QA manifest or world index")
    binding = json.loads(args.inputs_manifest.read_bytes())
    index = json.loads(args.worlds_index.read_bytes())
    sources = {"dataset": {"path": str(args.dataset.resolve()), "sha256": index["sha256"]},
               "worlds_index": {"path": str(args.worlds_index.resolve()), "sha256": WORLDS_INDEX}}
    for name in ("curriculum", "schedule", "validation_plan"):
        path = getattr(args, name)
        digest = training.file_sha(path)
        if digest != binding["source_files"][name]["sha256"]:
            raise ValueError("frozen QA input differs: " + name)
        sources[name] = {"path": str(path.resolve()), "sha256": digest}
    qa = json.loads(args.schedule.read_bytes())
    val = json.loads(args.validation_plan.read_bytes())
    worlds = _selected_worlds(args.dataset, index, qa, val)
    dataset_sha = binding["dataset_sha256"]
    training.verify_validation_plan(val, worlds, dataset_sha256=dataset_sha)
    receipt = {"inputs_manifest_sha256": QA_MANIFEST, "source_files": sources,
        "settings": binding["settings"], "training_inputs_aggregate_sha256": training.canonical(
            [QA_MANIFEST, WORLDS_INDEX]), "selected_worlds": len(worlds),
        "original_dataset_sha256": dataset_sha, "resampled": False}
    return worlds, {"dataset_sha256": dataset_sha, "selected_worlds": len(worlds)}, qa, val, receipt


def load_inputs(args):
    if training.file_sha(args.joint_inputs_manifest) != JOINT_MANIFEST:
        raise ValueError("the 8B clean comparison requires the frozen V7.5 joint manifest")
    joint_manifest = json.loads(args.joint_inputs_manifest.read_text(encoding="utf-8"))
    if joint_manifest["files"]["joint_schedule.json"]["sha256"] != JOINT_SCHEDULE:
        raise ValueError("joint schedule bytes differ from the registered 48,322-update course")
    if getattr(args, "worlds_index", None) is not None:
        worlds, manifest, qa, val, frozen = _indexed_qa_inputs(args)
    else:
        worlds, manifest, qa, val, frozen = load_frozen_inputs(
            args.dataset, args.curriculum, args.schedule, args.validation_plan, seed=args.seed,
            inputs_manifest=args.inputs_manifest, inputs_manifest_sha256=QA_MANIFEST)
    schedule, raw, joint = training.load_joint_inputs(args.joint_inputs_manifest, JOINT_MANIFEST,
        qa, args.schedule, raw_manifest_path=args.raw_inputs_manifest)
    if ((joint["updates"], joint["qa_updates"], joint["raw_updates"]) != (48322, 38657, 9665)
            or (schedule["interleaving"]["qa_per_raw"], schedule["interleaving"]["raw_loss_weight"]) != (4, 1.)
            or frozen["settings"]["long_fraction"] != 0 or val["split"] != "val"
            or len(val["items"]) != 320 or len(val["strata"]) != 10):
        raise ValueError("frozen course or VAL320 selection layout differs")
    return worlds, manifest, schedule, val, raw, {**frozen, "joint_inputs": joint}


def artifact_receipt(args):
    records = {}
    for name, expected in ARTIFACTS.items():
        path = getattr(args, name)
        if path is None and args.prepare_only:
            continue
        if path is None or training.file_sha(path) != expected:
            raise ValueError("missing or different frozen " + name)
        records[name] = {"path": str(path.resolve()), "sha256": expected}
    return records


def source_fingerprints():
    sources = training.source_fingerprints()
    for name in ("train_v8_clean.py", "v8_clean_runtime.py", "v8_clean_raw_lm.py", "eval_v8_clean.py"):
        path = training.ROOT / "scripts" / name
        sources["scripts/" + name] = training.file_sha(path)
    return sources


def make_ledger():
    return {key: 0 for key in ("attempted_updates", "optimizer_steps", "skipped_no_gradient_updates",
        "question_exposures", "target_tokens", *COUNTERS)} | {
        "by_task": training.empty_task_ledger(), "audited_stages": [], "selection": None, "raw_validation": [],
        "history_bytes": 0, "history_sha256": hashlib.sha256(b"").hexdigest()}


def _append_update(path, row, ledger):
    record = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with path.open("ab") as output:
        output.write(record)
    ledger["history_sha256"] = hashlib.sha256(bytes.fromhex(ledger["history_sha256"]) + record).hexdigest()
    ledger["history_bytes"] += len(record)


def save_checkpoint(path, runner, optimizer, *, contract, cursor, ledger):
    from looped_delta_ngram.train.qwen38.checkpoint import _content_sha256
    writer = runner.writer.state_dict()
    saved = {"schema": SCHEMA, "method_contract": contract, "readout_arm": runner.readout_arm,
        "step": cursor, "curriculum_cursor": cursor, "ledger": ledger, "writer": writer,
        "writer_sha256": training.tensor_hash(writer.items()), "optimizer": optimizer.state_dict(),
        "rng": training.rng_state()}
    saved["content_sha256"] = _content_sha256(saved)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(saved, temporary)
    temporary.replace(path)


def _load_checkpoint(path):
    from looped_delta_ngram.train.qwen38.checkpoint import _content_sha256
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or saved.get("schema") != SCHEMA:
        raise ValueError("resume requires a matching V8 clean checkpoint")
    if saved.pop("content_sha256", None) != _content_sha256(saved):
        raise ValueError("V8 clean checkpoint content digest differs")
    return saved


def _selection_source(out, path, saved, contract, schedule):
    ledger = saved["ledger"]
    selection = None
    steps = list(range(contract["validation"]["every"], saved["step"] + 1, contract["validation"]["every"]))
    if saved["step"] == schedule["updates"] and saved["step"] not in steps:
        steps.append(saved["step"])
    for step in steps:
        directory = out / "validation" / f"step_{step:06d}"
        summary = directory / "summary.json"
        result = json.loads(summary.read_text("utf-8"))
        _selection_score(result)
        outputs = (directory / result["outputs_file"]).resolve()
        if (result["plan_sha256"] != contract["validation"]["plan_sha256"] or
                result.get("readout_arm") != contract["readout_arm"] or result["runtime"]["step"] != step or
                not outputs.is_relative_to(directory.resolve()) or training.file_sha(outputs) != result["outputs_sha256"]):
            raise ValueError("validation evidence differs on resume")
        selection, _ = training.readout.update_selection(selection, result, step=step, eligible=True,
            relative_summary=summary.relative_to(out).as_posix(), summary_sha256=training.file_sha(summary))
    if selection != ledger["selection"]:
        raise ValueError("checkpoint selection history differs from the committed validation prefix")
    if selection is None:
        return None
    step = selection["best_step"]
    best_path = path if step == saved["step"] else out / f"step_{step:06d}.pt"
    winner = saved if best_path == path else _load_checkpoint(best_path)
    if (winner["method_contract"] != contract or winner["step"] != step
            or winner["writer_sha256"] != selection["best_writer_sha256"]):
        raise ValueError("selected step checkpoint differs from its validation writer")
    return best_path


def _selection_score(result):
    if (result.get("selection_metric") != "lenient_macro" or result.get("lenient_macro") is None
            or result["macro_selection_accuracy"] != result["lenient_macro"]
            or result["macro_strict_accuracy"] != result["strict_macro"]):
        raise ValueError("V8 clean validation requires the registered lenient/strict macro scores")


def _publish_copy(source, dest):
    temporary = dest.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(dest)


def _recover_outputs(out, offset, cursor, ledger, best_source):
    """Keep uncommitted bytes and validation products before replaying their steps."""
    recovery = out / "recovery" / f"after-{cursor:06d}-{uuid4().hex}"
    def archive(path):
        dest = recovery / path.relative_to(out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        path.replace(dest)

    log = out / "train.jsonl"
    if log.exists() and log.stat().st_size > offset:
        recovery.mkdir(parents=True)
        temporary = log.with_suffix(".jsonl.tmp")
        with log.open("rb") as source, temporary.open("wb") as prefix:
            remaining = offset
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("training log shortened during recovery")
                prefix.write(chunk)
                remaining -= len(chunk)
            with (recovery / "uncommitted-train.jsonl").open("wb") as tail:
                shutil.copyfileobj(source, tail)
        temporary.replace(log)
    for directory, pattern in ((out/"validation", "step_*"), (out/"raw_validation", "step_*"), (out, "step_*.pt")):
        for item in directory.glob(pattern):
            suffix = item.stem.removeprefix("step_")
            if suffix.isdecimal() and int(suffix) > cursor:
                archive(item)
    best = out / "best.pt"
    if best.exists() and (best_source is None or training.file_sha(best) != training.file_sha(best_source)):
        archive(best)
    if best_source is not None and not best.exists():
        _publish_copy(best_source, best)
    selection = out / "selection.json"
    if selection.exists() and json.loads(selection.read_text("utf-8")) != ledger["selection"]:
        archive(selection)
    if ledger["selection"] is not None and not selection.exists():
        training.dump(selection, ledger["selection"])


def restore_checkpoint(path, runner, optimizer, *, contract, schedule, out):
    saved = _load_checkpoint(path)
    if (saved.get("method_contract") != contract
            or saved.get("readout_arm") != runner.readout_arm):
        raise ValueError("resume requires a matching V8 clean arm, initialization, curriculum and method")
    cursor, ledger = saved["curriculum_cursor"], saved["ledger"]
    if (type(cursor) is not int or cursor != saved["step"] or cursor != ledger["attempted_updates"]
            or not 0 <= cursor <= schedule["updates"]):
        raise ValueError("checkpoint update cursor differs")
    latest = out / "latest.json"
    if latest.exists() and json.loads(latest.read_text("utf-8"))["cursor"] > cursor:
        raise ValueError("checkpoint is older than the latest committed step")
    log = out / "train.jsonl"
    history_sha = hashlib.sha256(b"").digest()
    if log.exists():
        with log.open("rb") as stream:
            def committed_rows():
                nonlocal history_sha
                for line in islice(stream, cursor):
                    history_sha = hashlib.sha256(history_sha + line).digest()
                    yield json.loads(line)
            training.verify_joint_progress(schedule, committed_rows(), ledger, cursor)
            offset = stream.tell()
    else:
        training.verify_joint_progress(schedule, (), ledger, cursor)
        offset = 0
    if offset != ledger["history_bytes"] or history_sha.hex() != ledger["history_sha256"]:
        raise ValueError("training-log bytes or hash differ in the committed checkpoint prefix")
    best_source = _selection_source(out, path, saved, contract, schedule)
    training.verify_raw_validation_records(out, ledger["raw_validation"], contract["joint_inputs"],
                                          cursor, schedule, contract["validation"]["every"])
    writer = saved["writer"]
    fresh = runner.writer.state_dict()
    if (writer.keys() != fresh.keys() or any(t.shape != fresh[k].shape or t.dtype != fresh[k].dtype
            or not torch.isfinite(t).all() for k, t in writer.items())
            or training.tensor_hash(writer.items()) != saved.get("writer_sha256")):
        raise ValueError("checkpoint writer layout or digest differs")
    runner.writer.load_state_dict(writer, strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    training.restore_rng(saved["rng"])
    _recover_outputs(out, offset, cursor, ledger, best_source)
    return cursor, ledger


def run_updates(args, runner, optimizer, *, contract, cursor, ledger, worlds, schedule, val, raw):
    from eval_v8_clean import evaluate_plan, evaluate_raw_validation
    from v8_clean_raw_lm import raw_train_update

    out, joint = args.out, contract["joint_inputs"]
    indexed = {w["id"]: w for w in worlds}
    questions = {(w["id"], q["id"]): q for w in worlds for q in w["questions"]}
    episodes = {episode["id"]: episode for episode in raw["train"]}
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for entry in schedule["entries"][cursor:]:
            audit = training.qa_gradient_audit_due(schedule, cursor, entry, ledger, args.checkpoint_every)
            row = training.scheduled_update(runner, optimizer, entry, indexed, questions, episodes,
                arm=args.arm, audit=audit, qa_update=training.v6.train_update, raw_update=raw_train_update)
            cursor += 1
            row.update(step=cursor, stage=entry["stage"], warmup=entry["warmup"])
            training.record_task_update(ledger["by_task"], row)
            ledger["attempted_updates"] = cursor
            ledger["optimizer_steps"] += int(row["optimizer_step_applied"])
            ledger["skipped_no_gradient_updates"] += int(row["skipped_no_gradient"])
            for key in ("target_tokens", "question_exposures", *COUNTERS):
                ledger[key] += row[key]
            if audit and row["optimizer_step_applied"] and entry["stage_index"] not in ledger["audited_stages"]:
                ledger["audited_stages"].append(entry["stage_index"])
            _append_update(out / "train.jsonl", row, ledger)
            due = cursor % args.val_every == 0 or cursor == schedule["updates"]
            if due:
                optimizer.zero_grad(set_to_none=True)
                directory = out / "validation" / f"step_{cursor:06d}"
                result = evaluate_plan(runner, worlds, val, directory, arm=args.arm,
                    dataset_sha256=contract["dataset_sha256"], max_new_tokens=args.max_new_tokens,
                    runtime={"step": cursor, "selection_candidate": True, "architecture_schema": SCHEMA})
                _selection_score(result)
                raw_dir = out / "raw_validation" / directory.name
                raw_result = evaluate_raw_validation(runner, raw["val"], raw_dir, step=cursor, joint=joint)
                ledger["raw_validation"].append(training.raw_validation_record(raw_result, raw_dir/"summary.json", out))
                ledger["selection"], improved = training.readout.update_selection(ledger["selection"], result,
                    step=cursor, eligible=True, relative_summary=(directory/"summary.json").relative_to(out).as_posix(),
                    summary_sha256=training.file_sha(directory/"summary.json"))
            stop = stop or cursor == args.stop_after_updates
            if cursor % args.checkpoint_every == 0 or due or stop:
                path = out / f"step_{cursor:06d}.pt"
                save_checkpoint(path, runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
                if due:
                    if improved:
                        _publish_copy(path, out / "best.pt")
                    training.dump(out / "selection.json", ledger["selection"])
                training.dump(out / "latest.json", {"checkpoint": path.name, "cursor": cursor})
            print(json.dumps({k: row[k] for k in ("step", "readout_arm", "update_kind", "target_tokens",
                "full_ce_nats_per_token", "optimizer_step_applied")}), flush=True)
            if stop:
                break
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return cursor


def train(args, config, inputs, artifacts):
    from v8_clean_runtime import build_runner, protocol_contract

    worlds, manifest, schedule, val, raw, frozen = inputs
    out = args.out
    if args.resume and json.loads((out / "config.json").read_text("utf-8")) != config:
        raise ValueError("saved V8 clean execution config differs")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    runner, pooling = build_runner(config)
    try:
        if (runner.readout_arm != args.arm or hasattr(runner.writer, "readout_gate")
                or any(p.requires_grad for p in runner.pilot.base.parameters())):
            raise ValueError("V8 clean requires the frozen backbone and single-card R/X runner")
        initial = runner.memory.initialization_receipt
        digest = training.tensor_hash(runner.writer.state_dict().items())
        if (initial["seed"] != args.seed or initial["initial_writer_sha256"] != digest
                or pooling["v8_clean"] != protocol_contract() or pooling["v8_clean_initialization"] != initial):
            raise ValueError("fresh V8 clean initialization or method differs")
        preflight = training.readout.preflight_targets(runner, worlds, val, max_new_tokens=args.max_new_tokens)
        optimizer = torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],
                                      lr=args.lr, weight_decay=args.weight_decay)
        if not args.resume:
            training.dump(out / "config.json", config)
        contract = {"schema": SCHEMA, "arm": args.arm, "readout_arm": args.arm, "seed": args.seed,
            "config_sha256": training.file_sha(out/"config.json"), "dataset_sha256": manifest["dataset_sha256"],
            "schedule_sha256": frozen["joint_inputs"]["joint_schedule_sha256"], "joint_schedule_file_sha256": JOINT_SCHEDULE,
            "joint_inputs": frozen["joint_inputs"], "frozen_input_files": frozen["source_files"],
            "training_inputs_aggregate_sha256": frozen["training_inputs_aggregate_sha256"],
            "initial_writer_sha256": digest, "writer_initialization": initial, "v8_clean": protocol_contract(),
            "pooling": pooling, "protocol": training.protocol_receipt(args.protocol),
            "input_files": {**artifacts, "protocol": training.protocol_receipt(args.protocol)},
            "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay, "clip_norm": 1.},
            "checkpoint_every": args.checkpoint_every, "additional_losses": [],
            "qa_objective": "full R/X target token mean including EOS",
            "raw_objective": "original continuation token mean, unit weight",
            "validation": {"every": args.val_every, "max_new_tokens": args.max_new_tokens,
                "plan_sha256": val["plan_sha256"], "metric": "lenient_macro", "tie_break": "earliest"},
            "sources": source_fingerprints()}
        contract = training.json_snapshot(contract)
        if args.resume:
            if (json.loads((out/"method_contract.json").read_text("utf-8")) != contract or
                    json.loads((out/"frozen_inputs.json").read_text("utf-8")) != frozen):
                raise ValueError("saved method or frozen input receipt differs")
            cursor, ledger = restore_checkpoint(args.resume, runner, optimizer, contract=contract,
                                               schedule=schedule, out=out)
        else:
            cursor, ledger = 0, make_ledger()
            for name, value in (("method_contract", contract), ("frozen_inputs", frozen), ("data_manifest", manifest),
                                ("target_length_preflight", preflight)):
                training.dump(out / (name + ".json"), value)
            save_checkpoint(out / "initial.pt", runner, optimizer, contract=contract, cursor=0, ledger=ledger)
        if args.stop_after_updates is not None and args.stop_after_updates <= cursor:
            raise ValueError("stop-after-updates must exceed the current checkpoint cursor")
        versions = {n: p._version for n, p in runner.pilot.base.named_parameters()}
        cursor = run_updates(args, runner, optimizer, contract=contract, cursor=cursor, ledger=ledger,
            worlds=worlds, schedule=schedule, val=val, raw=raw)
        if versions != {n: p._version for n, p in runner.pilot.base.named_parameters()}:
            raise RuntimeError("frozen backbone parameters changed")
        save_checkpoint(out / "final.pt", runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
        training.dump(out/"summary.json", {"schema": SCHEMA, "status": "complete" if cursor == schedule["updates"]
            else "interrupted", "readout_arm": args.arm, "step": cursor, "ledger": ledger,
            "writer_sha256": training.tensor_hash(runner.writer.state_dict().items()),
            "validation_selection": ledger["selection"], "evaluation_checkpoint": "best.pt" if ledger["selection"] else None})
    finally:
        runner.close()


def main(argv=None):
    parser = parser_for_training()
    args = parser.parse_args(argv)
    if (args.seed != 17 or args.lr != 3e-4 or args.weight_decay != .01 or args.val_every != 1024
            or args.max_new_tokens != 256 or args.checkpoint_every < 1 or args.cache_sources < 0):
        parser.error("requires seed 17, AdamW 3e-4/.01, VAL every 1024, 256 generated tokens and positive checkpoint interval")
    if args.stop_after_updates is not None and not 1 <= args.stop_after_updates <= 48322:
        parser.error("stop-after-updates is an absolute cursor on the 48,322-update course")
    if (args.prepare_only and args.resume) or (not args.prepare_only and not args.model):
        parser.error("training requires --model; --prepare-only and --resume are mutually exclusive")
    inputs = load_inputs(args)
    artifacts = artifact_receipt(args)
    protocol = training.protocol_receipt(args.protocol)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("prepare_only", "resume", "stop_after_updates")}
    config.update(readout_arm=args.arm, architecture=SCHEMA)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lockpath = out/".training.lock"
    with FileLock(str(lockpath), timeout=0):
        entries = {p.name for p in out.iterdir() if p != lockpath}
        prepared_path = out/"prepared.json"
        prepared = {"schema": SCHEMA, "arm": args.arm, "seed": args.seed, "protocol": protocol,
            "joint_inputs": inputs[-1]["joint_inputs"], "inputs_manifest_sha256": QA_MANIFEST,
            "joint_schedule_file_sha256": JOINT_SCHEDULE, "expected_artifacts": ARTIFACTS,
            "validation_plan_sha256": inputs[3]["plan_sha256"]}
        if prepared_path.exists() and json.loads(prepared_path.read_text("utf-8")) != prepared:
            raise ValueError("existing prepared V8 clean run differs")
        if not args.resume and entries - {"prepared.json"}:
            raise FileExistsError("refusing to replace existing V8 clean run")
        if args.resume and ("method_contract.json" not in entries or args.resume.resolve().parent != out.resolve()):
            raise ValueError("resume checkpoint must belong to this V8 clean run")
        if not args.resume:
            training.dump(prepared_path, prepared)
        if not args.prepare_only:
            train(args, config, inputs, artifacts)


if __name__ == "__main__":
    main()

"""Read-only free-generation role diagnostics for an explicit V7 checkpoint.

This can inspect an early training checkpoint; completed curriculum selection
is not required. It never trains, resumes a trainer or selects a checkpoint.
All supplied questions are chosen in file order before model execution.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from train_v4_e01 import append, dump, tensor_hash
from train_v5_curriculum import canonical, file_sha, read_jsonl
from v6_readout_contract import validate_arm
from v7_readout import (memory_role_metadata, score_output, scoring_contract,
    summarize_memory_role_generations, summarize_forgetting_curve)
from v7_text_contract import target_text


SCHEMA = "v7_slot_retention_checkpoint_free_generation_v1"
EVALUATION_ROLES = {"train": ("training",),
    "val": ("checkpoint_selection", "soft_read_calibration"), "test": ("final_test",)}


def evaluation_role_for_split(split, evaluation_role=None):
    if split not in EVALUATION_ROLES:
        raise ValueError("a dataset split must be explicit")
    role = evaluation_role or EVALUATION_ROLES[split][0]
    if role not in EVALUATION_ROLES[split]:
        raise ValueError("evaluation role is incompatible with the requested split")
    return role


def select_samples(worlds, *, split, evaluation_role=None, max_questions=128):
    role = evaluation_role_for_split(split, evaluation_role)
    if max_questions is not None and (type(max_questions) is not int or max_questions < 1):
        raise ValueError("max questions must be positive or null for the complete split")
    result, seen = [], set()
    for world in worlds:
        if (world["split"] != split or world.get("metadata", {}).get("evaluation_role") != role
                or not any(q.get("memory_role") for q in world["questions"])):
            continue
        for question in world["questions"]:
            identity = (world["id"], question["id"])
            if identity in seen:
                raise ValueError("duplicate diagnostic question identity")
            seen.add(identity)
            result.append((world, question))
            if max_questions is not None and len(result) == max_questions:
                return result
    if not result:
        raise ValueError("selected split/evaluation role contains no labelled slot/retention worlds")
    return result


@torch.no_grad()
def evaluate_samples(runner, samples, out, *, runtime=None, max_new_tokens=256):
    """Generate from question text only and persist the exact measured rows."""
    arm = validate_arm(runner.readout_arm)
    if max_new_tokens != 256:
        raise ValueError("diagnostics retain the frozen 256-token generation cap")
    samples = list(samples)
    if not samples:
        raise ValueError("no diagnostic samples selected")
    if len({(world["id"], question["id"]) for world, question in samples}) != len(samples):
        raise ValueError("duplicate diagnostic question identity")
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace existing diagnostic evidence")
    out.mkdir(parents=True)
    writer_before = tensor_hash(runner.writer.state_dict().items())
    gradient_hash = lambda: tensor_hash((name, value.grad) for name, value in runner.writer.named_parameters()
                                       if value.grad is not None)
    gradients_before = gradient_hash()
    base = getattr(runner.pilot, "base", None)
    versions = {name: value._version for name, value in base.named_parameters()} if base is not None else {}
    previous_training = runner.writer.training
    previous_collect = getattr(runner, "collect_key_gate_diagnostics", False)
    runner.writer.eval()
    runner.collect_key_gate_diagnostics = True
    rows = []
    summary = {"schema": SCHEMA, "status": "running", "readout_arm": arm, "runtime": runtime or {},
        "writer_sha256": writer_before, "requested_questions": len(samples),
        "max_new_tokens": max_new_tokens, "optimizer_steps": 0, "selection_uses_results": False,
        "generation_protocol": "question-only unforced greedy generation; no gold target prefix, gold Recall or vocabulary mask"}
    dump(out / "summary.json", summary)
    try:
        for world, question in samples:
            state = runner.write_world(world)
            write = copy.deepcopy(getattr(runner, "last_write_diagnostics", None) or {})
            if write and write.get("world_id") != world["id"]:
                raise RuntimeError("write audit belongs to a different source world")
            generated = dict(runner.generate_question(state, question["question"], limit=max_new_tokens))
            if (generated.get("provided_action_prefix") != "" or generated.get("vocabulary_mask") is not False
                    or generated.get("memory_readonly") is not True):
                raise RuntimeError("free-generation diagnostic violated the unforced read-only protocol")
            audit = write.get("slot_retention_by_question", {}).get(question["id"])
            reference = {key: copy.deepcopy(question[key]) for key in ("answer", "kind", "needs_recall", "recall")}
            reference.update(target_text=target_text(question, arm=arm),
                **memory_role_metadata(question, audit, world=world))
            row = {"id": canonical([world["id"], question["id"]]), "world_id": world["id"],
                "world_sha256": canonical(world), "source_sha256": canonical(world["blocks"]),
                "question_id": question["id"], "question": question["question"], "readout_arm": arm,
                "family": world["family"], "split": world["split"], "reference": reference,
                "evaluation_role": world.get("metadata", {}).get("evaluation_role"),
                "generation": generated, "write_diagnostics": write}
            row["score"] = score_output(generated["text"], generated["completed"], question["answer"],
                arm=arm, kind=question["kind"], needs_recall=question["needs_recall"],
                support=question["recall"], family=world["family"])
            append(out / "outputs.jsonl", row)
            rows.append(row)
        if tensor_hash(runner.writer.state_dict().items()) != writer_before or gradient_hash() != gradients_before:
            raise RuntimeError("free-generation diagnostic changed writer parameters or gradient buffers")
        if base is not None and versions != {name: value._version for name, value in base.named_parameters()}:
            raise RuntimeError("free-generation diagnostic changed the frozen backbone")
        summary.update(status="complete", questions=len(rows), parameters_unchanged=True, gradients_unchanged=True,
            memory_role_metrics=summarize_memory_role_generations(rows, arm=arm),
            forgetting_curve=summarize_forgetting_curve(rows, arm=arm), scoring_contract=scoring_contract(),
            outputs_file="outputs.jsonl", outputs_sha256=file_sha(out / "outputs.jsonl"))
        from plot_v7_forgetting import write_curve_artifacts
        summary["forgetting_curve_artifacts"] = write_curve_artifacts({"V7": rows}, out / "forgetting_curve", arm=arm)
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**summary, "status": "failed", "completed_questions": len(rows), "error": str(error)})
        raise
    finally:
        runner.writer.train(previous_training)
        runner.collect_key_gate_diagnostics = previous_collect


def reconstruct_checkpoint(config_path, checkpoint_path, *, device):
    """Use the checkpoint's own config/runtime binding, including early steps."""
    import train_v7_curriculum as training
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    contract = checkpoint.get("method_contract", {})
    arm = validate_arm(config.get("readout_arm"))
    if (checkpoint.get("schema") != training.SCHEMA or checkpoint.get("readout_arm") != arm
            or config.get("arm") != arm or contract.get("config_sha256") != file_sha(config_path)
            or contract.get("readout_arm") != arm or contract.get("v7_runtime") != training.v7_protocol_contract(config)
            or checkpoint.get("step") != checkpoint.get("curriculum_cursor")):
        raise ValueError("checkpoint, config or current V7 runtime binding differs")
    for relative, digest in contract.get("sources", {}).items():
        path = training.ROOT / relative
        if not path.resolve().is_relative_to(training.ROOT.resolve()) or file_sha(path) != digest:
            raise ValueError("checkpoint source binding differs: " + relative)
    runner, pool_contract = training.build_runner({**config, "device": device})
    try:
        if (runner.readout_arm != arm or pool_contract != contract.get("pooling")
                or training.initialization_receipt(runner) != contract.get("writer_initialization")):
            raise ValueError("checkpoint initialization or pooling contract differs")
        runner.writer.load_state_dict(checkpoint["writer"], strict=True)
        runner.set_readout_condition("normal")
        return runner, {"config_path": str(Path(config_path).resolve()), "config_sha256": file_sha(config_path),
            "checkpoint_path": str(Path(checkpoint_path).resolve()), "checkpoint_sha256": file_sha(checkpoint_path),
            "checkpoint_step": checkpoint["step"], "method_contract_sha256": canonical(contract),
            "condition": "normal", "device": device, "completed_curriculum_required": False}
    except Exception:
        runner.close()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--evaluation-role", choices=tuple(role for roles in EVALUATION_ROLES.values() for role in roles),
        help="defaults to training/checkpoint_selection/final_test by split; soft_read_calibration requires explicit selection")
    parser.add_argument("--max-questions", type=int, default=128)
    parser.add_argument("--all-questions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    role = evaluation_role_for_split(args.split, args.evaluation_role)
    samples = select_samples(read_jsonl(args.dataset), split=args.split, evaluation_role=role,
        max_questions=None if args.all_questions else args.max_questions)
    runner, runtime = reconstruct_checkpoint(args.config, args.checkpoint, device=args.device)
    try:
        result = evaluate_samples(runner, samples, args.out, runtime={**runtime,
            "dataset_path": str(args.dataset.resolve()), "dataset_sha256": file_sha(args.dataset),
            "split": args.split, "evaluation_role": role,
            "evaluation_role_explicit": args.evaluation_role is not None,
            "selection": "file order within one split/evaluation role, before generation; all questions in labelled worlds",
            "max_questions": None if args.all_questions else args.max_questions})
        print(json.dumps({"status": result["status"], "questions": result["questions"],
            "summary": str((args.out / "summary.json").resolve())}))
    finally:
        runner.close()


if __name__ == "__main__":
    main()

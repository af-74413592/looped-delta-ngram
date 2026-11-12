"""Frozen source-only long-stream plan and post-training V7.5 inference pair.

Prepare loads a local tokenizer, never a model. Execute requires a matching
completed training receipt and reconstructs a fresh runner for each condition.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch

import eval_v7_slot_retention as evaluation
import v75_kappa_diagnostic as kappa
from train_v4_e01 import ENCODING_PREFIX, append, dump, tensor_hash
from train_v5_curriculum import canonical
from v7_readout import memory_role_metadata, score_output, summarize_memory_role_generations
from v7_runtime import state_fingerprint
from v7_text_contract import canonical_source_text, target_text


SCHEMA = "v75_source_only_long_stream_v1"
BLOCK_TOKENS = 128
DEFAULT_BOUNDARIES = (128, 512, 1024, 1536)
INTERPRETATION = (
    "Task-local original gold is preserved. Concatenated tasks may reuse entities, "
    "relations, dates or contradictory facts; cross-task semantic independence is "
    "not certified. QA changes and exact-key survival are interference diagnostics, "
    "not a clean forgetting rate or proof of semantic retention. Original slot/retain "
    "labels are not revalidated after reblocking and cross-task writes.")


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol():
    return {"block_tokens": BLOCK_TOKENS, "minimum_final_blocks_exclusive": 1024,
        "source_order": "dataset file order; original source-block order within each task",
        "source_selection": "shortest selected task prefix reaching the final boundary; later dataset records are not scanned",
        "tokenization": "V7 rendered source blocks encoded separately once, then concatenate exact IDs and reblock at 128",
        "framing": "no extra separator, question, answer, EOS, padding or repeated source is added",
        "tail": "write exactly through the last requested boundary; count unwritten tokens only within selected tasks",
        "boundary_events": "reblocking can create n-gram events across original source/task boundaries; native source prefix is excluded",
        "query_selection": "all questions of earliest and latest fully written tasks; cohorts overlap without duplicate queries",
        "state_lifetime": "one empty state per independently reconstructed condition, continued through every boundary",
        "query_protocol": "original question_loss and question-only unforced greedy generate_question, cap 256; both checked read-only",
        "interpretation": INTERPRETATION, "selection_uses_results": False,
        "optimizer_steps": 0, "drift_guarantee": False}


def _seal(payload):
    result = copy.deepcopy(payload)
    result["plan_sha256"] = canonical(payload)
    return result


def _boundaries(values):
    values = list(values)
    if (not values or any(type(n) is not int or n < 1 for n in values)
            or values != sorted(set(values)) or values[-1] <= 1024):
        raise ValueError("boundaries must be strictly increasing positive blocks, with final boundary >1024")
    return values


def tokenizer_receipt(tokenizer):
    # The serialized fast-tokenizer algorithm includes normalization, BPE and
    # added tokens. The chat template is also binding for question-only QA.
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("a local fast tokenizer with a serializable backend is required")
    # Transformers versions rename the Python fast-tokenizer wrapper. Bind the
    # actual algorithm and QA configuration, not that incidental class name.
    return {"backend_sha256": canonical(json.loads(backend.to_str())),
        "chat_template_sha256": canonical(getattr(tokenizer, "chat_template", None)),
        "special_tokens_map": dict(tokenizer.special_tokens_map),
        "eos_token_id": tokenizer.eos_token_id}


def _query_schedule(tasks, boundaries, early_tasks, latest_tasks):
    schedule = []
    for boundary in boundaries:
        eligible = [i for i, task in enumerate(tasks) if task["token_end"] <= boundary * BLOCK_TOKENS]
        if not eligible:
            raise ValueError(f"boundary {boundary} has no completely written task to query")
        early, latest = eligible[:early_tasks], eligible[-latest_tasks:]
        rows = []
        for index in sorted(set(early + latest)):
            task = tasks[index]
            cohorts = (["early"] if index in early else []) + (["latest"] if index in latest else [])
            for question in task["world"]["questions"]:
                rows.append({"task_index": index, "question_id": question["id"], "cohorts": cohorts})
        schedule.append({"block": boundary, "completed_tasks": len(eligible), "queries": rows})
    return schedule


def build_plan(worlds, tokenizer, *, split, evaluation_role, boundaries=DEFAULT_BOUNDARIES,
               early_tasks=2, latest_tasks=2, dataset=None, tokenizer_identity=None):
    """Construct a deterministic plan using only original source text for IDs."""
    boundaries = _boundaries(boundaries)
    if split not in ("val", "test"):
        raise ValueError("long-stream diagnostic requires an explicit val or test partition")
    role = evaluation.evaluation_role_for_split(split, evaluation_role)
    if any(type(n) is not int or n < 1 for n in (early_tasks, latest_tasks)):
        raise ValueError("early/latest task counts must be positive integers")
    tasks, ids, seen = [], [], set()
    required = boundaries[-1] * BLOCK_TOKENS
    for file_index, world in enumerate(worlds):
        if (world.get("split") != split or world.get("metadata", {}).get("evaluation_role") != role
                or not any(q.get("kind") == "memory" for q in world.get("questions", []))):
            continue
        if not isinstance(world.get("id"), str) or world["id"] in seen:
            raise ValueError("task identities must be unique nonempty strings")
        if not world["id"] or not isinstance(world.get("blocks"), list) or not world["blocks"]:
            raise ValueError("a selected task requires original source blocks")
        if not isinstance(world.get("family"), str) or not world["family"]:
            raise ValueError("a selected task requires its original family")
        seen.add(world["id"])
        questions = world["questions"]
        qids = [q.get("id") for q in questions]
        if any(not isinstance(q, str) or not q for q in qids) or len(qids) != len(set(qids)):
            raise ValueError("question identities must be unique nonempty strings within each task")
        for question in questions:
            # Validate the original QA contract without sending targets to the writer.
            if not isinstance(question.get("question"), str) or not question["question"]:
                raise ValueError("each selected question requires original question text")
            target_text(question, arm="R")
            target_text(question, arm="X")
        start, spans = len(ids), []
        for source_index, text in enumerate(world["blocks"]):
            source_ids = list(tokenizer.encode(canonical_source_text(text), add_special_tokens=False))
            if any(type(token) is not int or token < 0 for token in source_ids):
                raise ValueError("source token IDs must be nonnegative integers")
            spans.append({"source_block_index": source_index, "token_start": len(ids),
                "token_end": len(ids) + len(source_ids), "token_sha256": canonical(source_ids)})
            ids.extend(source_ids)
        if len(ids) == start:
            raise ValueError("a selected task has no source tokens")
        tasks.append({"file_index": file_index, "world": copy.deepcopy(world),
            "world_sha256": canonical(world), "source_sha256": canonical(world["blocks"]),
            "token_start": start, "token_end": len(ids), "source_spans": spans,
            "complete_after_block": (len(ids) + BLOCK_TOKENS - 1) // BLOCK_TOKENS})
        if len(ids) >= required:
            break
    if len(ids) < required:
        raise ValueError(f"insufficient real source: {len(ids) // BLOCK_TOKENS} full 128-token blocks; "
                         f"need {boundaries[-1]}; no repetition or padding is allowed")
    stream = ids[:required]
    selection = {"split": split, "sample_role": role, "early_tasks": early_tasks, "latest_tasks": latest_tasks}
    return _seal({"schema": SCHEMA, "protocol": protocol(), "dataset": dataset or {},
        "tokenizer": tokenizer_identity if tokenizer_identity is not None else tokenizer_receipt(tokenizer),
        "selection": selection, "boundaries": boundaries, "tasks": tasks,
        "source_tokens_available": len(ids), "source_tokens_written": required,
        "source_tokens_omitted": len(ids) - required, "available_partial_tail_tokens": len(ids) % BLOCK_TOKENS,
        "source_count_scope": "selected task prefix only; unscanned later records are not included",
        "stream_token_sha256": canonical(stream),
        "blocks": [stream[i:i + BLOCK_TOKENS] for i in range(0, required, BLOCK_TOKENS)],
        "query_schedule": _query_schedule(tasks, boundaries, early_tasks, latest_tasks)})


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("schema") != SCHEMA or plan.get("plan_sha256") != canonical(payload):
        raise ValueError("frozen long-stream plan schema or checksum differs")
    boundaries = _boundaries(plan["boundaries"])
    if plan.get("protocol") != protocol() or len(plan["blocks"]) != boundaries[-1]:
        raise ValueError("long-stream plan protocol or block count differs")
    if any(len(block) != BLOCK_TOKENS or any(type(t) is not int or t < 0 for t in block)
           for block in plan["blocks"]):
        raise ValueError("every long-stream write must contain exactly 128 source tokens")
    if canonical([token for block in plan["blocks"] for token in block]) != plan["stream_token_sha256"]:
        raise ValueError("source stream checksum differs")
    return plan


def verify_plan_tokenizer(plan, tokenizer):
    if tokenizer_receipt(tokenizer) != plan["tokenizer"]:
        raise ValueError("checkpoint tokenizer differs from the frozen long-stream plan")
    selection = plan["selection"]
    rebuilt = build_plan([t["world"] for t in plan["tasks"]], tokenizer,
        split=selection["split"], evaluation_role=selection["sample_role"],
        boundaries=plan["boundaries"], early_tasks=selection["early_tasks"],
        latest_tasks=selection["latest_tasks"], dataset=plan["dataset"])
    # Original file indices can include filtered records not embedded in the plan.
    for actual, expected in zip(rebuilt["tasks"], plan["tasks"]):
        actual["file_index"] = expected["file_index"]
    rebuilt.pop("plan_sha256")
    if canonical(rebuilt) != plan["plan_sha256"]:
        raise ValueError("source-only tokenization, task completion or query schedule differs from plan")


@torch.no_grad()
def write_next_block(runner, state, ids):
    """The published source encoder/pool/V7.5 successor writer, without reset."""
    if len(ids) != BLOCK_TOKENS:
        raise ValueError("long-stream source writes require exactly 128 token IDs")
    hidden, embeddings = runner.encode(ids, state)
    features = runner.writer.excess_pool.feature_quadruples(hidden, runner.last_attention,
        prefix_length=len(runner.pilot.ids(ENCODING_PREFIX)),
        right_window=runner.writer.config.right_window, dtype=runner.writer.head_embedding.weight.dtype)
    return runner.write_encoded_block(state, ids, hidden, embeddings, feature_quadruples=features)


def _query(runner, state, plan, query, boundary):
    task = plan["tasks"][query["task_index"]]
    if task["token_end"] > boundary * BLOCK_TOKENS:
        raise RuntimeError("future/incomplete task query is forbidden")
    world = task["world"]
    question = next(q for q in world["questions"] if q["id"] == query["question_id"])
    before = state_fingerprint(state)
    loss = runner.question_loss(state, question)
    if loss.target_tokens <= 0 or not math.isfinite(float(loss.loss_sum.detach())):
        raise RuntimeError("question loss has no target tokens or is nonfinite")
    if state_fingerprint(state) != before:
        raise RuntimeError("question loss mutated long-stream state")
    generated = dict(runner.generate_question(state, question["question"], limit=256))
    if (state_fingerprint(state) != before or generated.get("memory_readonly") is not True
            or generated.get("provided_action_prefix") != "" or generated.get("vocabulary_mask") is not False):
        raise RuntimeError("generation violated unforced read-only long-stream protocol")
    reference = {key: copy.deepcopy(question[key]) for key in ("answer", "kind", "needs_recall", "recall")}
    reference.update(target_text=target_text(question, arm=runner.readout_arm),
        **memory_role_metadata(question))  # Original world trace is invalid after reblocking.
    row = {"id": canonical([boundary, world["id"], question["id"]]), "block": boundary,
        "world_id": world["id"], "world_sha256": task["world_sha256"], "question_id": question["id"],
        "question": question["question"], "family": world["family"], "reference": reference,
        "cohorts": query["cohorts"], "task_complete_after_block": task["complete_after_block"],
        "blocks_since_task_complete": boundary - task["complete_after_block"],
        "state_sha256_before_and_after": before, "generation": generated,
        "teacher_forced": {"loss_sum": float(loss.loss_sum.detach()), "target_tokens": loss.target_tokens,
            "ce_nats_per_token": float(loss.loss_sum.detach()) / loss.target_tokens,
            "conditioning": "original target prefix; R answer sees gold Recall, separate from free generation"}}
    row["score"] = score_output(generated["text"], generated["completed"], question["answer"],
        arm=runner.readout_arm, kind=question["kind"], needs_recall=question["needs_recall"],
        support=question["recall"], family=world["family"])
    return row


def _anchor_metrics(state, anchor, counts, anchor_counts):
    surviving, distances, cosines, reexposed = 0, [], [], 0
    for row, (key, original) in anchor.items():
        reexposed += counts.get(key, 0) > anchor_counts[key]
        if state.row_keys.get(row) != key:
            continue
        surviving += 1
        current = state.delta[row].detach().cpu().float()
        distances.append(float((current - original).norm()))
        cosines.append(float(torch.nn.functional.cosine_similarity(current[None], original[None]).item()))
    return {"anchor_rows": len(anchor), "same_address_same_key_surviving_rows": surviving,
        "survival_fraction": surviving / len(anchor) if anchor else None,
        "survivor_mean_l2_change": sum(distances) / surviving if surviving else None,
        "survivor_mean_cosine": sum(cosines) / surviving if surviving else None,
        "anchor_keys_reexposed_after_anchor": reexposed,
        "interpretation": "exact key/address occupancy, not semantic retention; reappearance/rebirth can count as surviving"}


@torch.no_grad()
def run_condition(runner, plan, out, *, condition, runtime):
    """Consume one state sequentially; this helper is also exercised on tiny CPU fixtures."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    previous_training, previous_cache = runner.writer.training, runner.cache_sources
    runner.writer.eval()
    runner.cache_sources = 0
    runner.sources.clear()
    writer_before = tensor_hash(runner.writer.state_dict().items())
    gradients = lambda: tensor_hash((n, p.grad) for n, p in runner.writer.named_parameters() if p.grad is not None)
    gradients_before = gradients()
    base = runner.pilot.base
    versions = {n: p._version for n, p in base.named_parameters()}
    state = runner.empty()  # Exactly once for this entire trajectory.
    schedules = {entry["block"]: entry for entry in plan["query_schedule"]}
    early_indices = {q["task_index"] for q in plan["query_schedule"][0]["queries"] if "early" in q["cohorts"]}
    early_ranges = [(plan["tasks"][i]["token_start"], plan["tasks"][i]["token_end"]) for i in early_indices]
    counts, early_keys, anchor, anchor_counts, rows, boundaries = {}, set(), None, {}, [], []
    summary = {"schema": SCHEMA, "status": "running", "condition": condition, "runtime": runtime,
        "plan_sha256": plan["plan_sha256"], "protocol": protocol(), "writer_sha256": writer_before,
        "training_inference_frequency_mismatch": condition == kappa.KAPPA_CONDITION}
    dump(out / "summary.json", summary)
    try:
        for number, ids in enumerate(plan["blocks"], 1):
            events = runner.memory.events_for(ids)
            for key in {event[3] for event in events}:
                counts[key] = counts.get(key, 0) + 1
            for position, _, _, key in events:
                endpoint = (number - 1) * BLOCK_TOKENS + position
                if any(start <= endpoint < end for start, end in early_ranges):
                    early_keys.add(key)
            state = write_next_block(runner, state, ids)
            if state.commits["D1"] != number:
                raise RuntimeError("source block commit counter differs from trajectory clock")
            if condition == kappa.KAPPA_CONDITION and (state.exposure_blocks != number or state.exposure_counts != counts):
                raise RuntimeError("kappa exposures differ from independent pre-collision source audit")
            if number not in schedules:
                continue
            if anchor is None:
                anchor = {row: (key, state.delta[row].detach().cpu().float().clone())
                    for row, key in state.row_keys.items() if key in early_keys}
                anchor_counts = dict(counts)
                dump(out / "early_anchor.json", {"block": number, "task_indices": sorted(early_indices),
                    "event_scope": "key events whose token endpoint falls within the earliest tasks",
                    "observed_keys": len(early_keys), "rows": [{"row": row, "key": key,
                        "value_sha256": tensor_hash([("value", value)])} for row, (key, value) in sorted(anchor.items())]})
            diagnostics = runner.memory.diagnostics(state)
            # Store one complete diagnostics snapshot per boundary, not per QA.
            dump(out / f"memory_block_{number}.json", diagnostics)
            boundary_rows = []
            for query in schedules[number]["queries"]:
                row = _query(runner, state, plan, query, number)
                append(out / "outputs.jsonl", row)
                rows.append(row)
                boundary_rows.append(row)
            metric = {"block": number, "N_over_kappa": number / kappa.KAPPA,
                "completed_tasks": schedules[number]["completed_tasks"], "queries": len(boundary_rows),
                "exposure_keys": len(counts), "key_block_exposures": sum(counts.values()),
                "max_key_block_exposure": max(counts.values(), default=0),
                "early_observed_keys": len(early_keys),
                "early_observed_keys_currently_present": len(early_keys.intersection(state.row_keys.values())),
                "early_anchor": _anchor_metrics(state, anchor, counts, anchor_counts),
                "memory_diagnostics": f"memory_block_{number}.json",
                "budget": copy.deepcopy(state.budget_history[-1]) if state.budget_history else {},
                "qa_by_cohort": {cohort: summarize_memory_role_generations(
                    [r for r in boundary_rows if cohort in r["cohorts"]], arm=runner.readout_arm)
                    for cohort in ("early", "latest")}}
            boundaries.append(metric)
            append(out / "boundaries.jsonl", metric)
        if tensor_hash(runner.writer.state_dict().items()) != writer_before or gradients() != gradients_before:
            raise RuntimeError("long-stream inference changed writer parameters or gradient buffers")
        if versions != {n: p._version for n, p in base.named_parameters()}:
            raise RuntimeError("long-stream inference changed the frozen backbone")
        dump(out / "exposures.json", {"blocks": len(plan["blocks"]), "semantics": "once per key per source block before collisions/pruning",
            "counts": [{"key": key, "blocks": count} for key, count in sorted(counts.items())]})
        summary.update(status="complete", write_blocks=len(plan["blocks"]), questions=len(rows),
            boundaries=boundaries, parameters_unchanged=True, gradients_unchanged=True,
            state_sha256=state_fingerprint(state), outputs_sha256=file_sha(out / "outputs.jsonl"),
            exposures_sha256=file_sha(out / "exposures.json"))
        dump(out / "summary.json", summary)
        return summary
    except Exception as error:
        dump(out / "summary.json", {**summary, "status": "failed", "completed_queries": len(rows), "error": str(error)})
        raise
    finally:
        runner.writer.train(previous_training)
        runner.cache_sources = previous_cache
        runner.sources.clear()


def execute(plan_path, config_path, checkpoint_path, summary_path, out, *, device="cuda:0"):
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace existing long-stream evidence")
    plan = load_plan(plan_path)
    completion = kappa.validate_training_complete(summary_path, config_path, checkpoint_path)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if (config.get("write_mode") != "fixed_bias_corrected_ema" or config.get("fixed_ema_alpha") != .99
            or config.get("next_token_feature") != "first_input_then_output"):
        raise ValueError("requires the completed V7.5 fixed-EMA/successor checkpoint/config")
    out.mkdir(parents=True)
    manifest = {"schema": SCHEMA, "status": "running", "protocol": protocol(),
        "plan_path": str(Path(plan_path).resolve()), "plan_sha256": plan["plan_sha256"],
        "plan_file_sha256": file_sha(plan_path), "script_sha256": file_sha(__file__),
        "diagnostic_dependencies": {"v75_kappa_diagnostic.py": file_sha(kappa.__file__),
            "eval_v7_slot_retention.py": file_sha(evaluation.__file__)},
        "training_completion": completion, "kappa_contract": kappa.diagnostic_contract(), "results": {}}
    dump(out / "long_stream_diagnostic.json", manifest)
    try:
        for condition in (kappa.FIXED_CONDITION, kappa.KAPPA_CONDITION):
            runner, runtime = evaluation.reconstruct_checkpoint(config_path, checkpoint_path, device=device)
            try:
                kappa._validate_v75_runner(runner)
                if runner.memory.budget != 10.0:
                    raise ValueError("long-stream pair requires the original B=10 budget")
                verify_plan_tokenizer(plan, runner.pilot.tokenizer)
                if condition == kappa.KAPPA_CONDITION:
                    kappa.enable_kappa_diagnostic(runner)
                result = run_condition(runner, plan, out / condition, condition=condition,
                    runtime={**runtime, "completed_curriculum_required": True,
                        "training_completion": completion, "frequency_condition": condition})
                manifest["results"][condition] = {"summary": f"{condition}/summary.json",
                    "summary_sha256": file_sha(out / condition / "summary.json"),
                    "write_blocks": result["write_blocks"], "questions": result["questions"]}
                dump(out / "long_stream_diagnostic.json", manifest)
            finally:
                runner.close()
        manifest["status"] = "complete"
        dump(out / "long_stream_diagnostic.json", manifest)
        return manifest
    except Exception as error:
        dump(out / "long_stream_diagnostic.json", {**manifest, "status": "failed", "error": str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", allow_abbrev=False)
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--split", choices=("val", "test"), required=True)
    prepare.add_argument("--evaluation-role", required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    prepare.add_argument("--boundaries", default=",".join(map(str, DEFAULT_BOUNDARIES)))
    prepare.add_argument("--early-tasks", type=int, default=2)
    prepare.add_argument("--latest-tasks", type=int, default=2)
    prepare.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("execute", allow_abbrev=False)
    for name in ("plan", "config", "checkpoint", "training-summary", "out"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output path already exists")
    if args.command == "prepare":
        if not args.tokenizer.is_dir():
            parser.error("--tokenizer must be an existing local directory; no download is allowed")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer.resolve()), local_files_only=True,
            trust_remote_code=False, use_fast=True)
        # Large original world files can contain several GB of unrelated train
        # records. Do not materialize them just to prepare a short val prefix.
        with args.dataset.open(encoding="utf-8") as stream:
            worlds = (json.loads(line) for line in stream if line.strip())
            plan = build_plan(worlds, tokenizer, split=args.split,
                evaluation_role=args.evaluation_role, boundaries=[int(v) for v in args.boundaries.split(",")],
                early_tasks=args.early_tasks, latest_tasks=args.latest_tasks,
                dataset={"path": str(args.dataset.resolve()), "sha256": file_sha(args.dataset)})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        dump(args.out, plan)
        print(json.dumps({"status": "prepared_no_model_loaded", "plan": str(args.out.resolve()),
            "write_blocks": len(plan["blocks"]), "plan_sha256": plan["plan_sha256"]}))
    else:
        result = execute(args.plan, args.config, args.checkpoint, args.training_summary, args.out, device=args.device)
        print(json.dumps({"status": result["status"], "manifest": str((args.out / "long_stream_diagnostic.json").resolve())}))


if __name__ == "__main__":
    main()

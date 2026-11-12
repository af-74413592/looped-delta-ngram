"""Prepare and screen held-out Hotpot common candidates without changing splits.

Candidates come only from the verified existing val.jsonl and test.jsonl world
projections of official Hotpot dev. The frozen 8B R/X prompts and independent
gold scorer are shared with TRAIN screening; data and output schemas are not.
Only the explicit filter command loads a model. No command trains a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time
import types

import prepare_v7_retention as base


CANDIDATE_SCHEMA = "v7_hotpot_heldout_retention_candidate_v1"
CANDIDATE_RECEIPT_SCHEMA = "v7_heldout_retention_candidates_receipt_v1"
FILTER_SCHEMA = "v7_heldout_retention_filter_receipt_v1"
INTERSECTION_SCHEMA = "v7_heldout_retention_intersection_receipt_v1"
RANK_NAMESPACE = "v7_hotpot_heldout_retention_v1"
SPLITS = ("val", "test")
ARMS = base.ARMS
MODEL_REPO = "Qwen/Qwen3-8B"
PROVENANCE_KEYS = ("model_manifest_sha256", "model_repo", "model_revision", "dtype", "attention",
    "greedy", "max_new_tokens", "code_sha256", "filter_engine_sha256", "prompt_contract_sha256", "answer_contract_sha256")
canonical, file_sha, read_jsonl, dump, write_rows = base.canonical, base.file_sha, base.read_jsonl, base.dump, base.write_rows


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_candidate(row):
    if (row.get("schema") != CANDIDATE_SCHEMA or row.get("split") not in SPLITS
            or row.get("official_split") != "dev" or row.get("kind") != "common"
            or row.get("source_group_id") != "hotpot:" + row.get("source_id", "")
            or row.get("id") != "v7:retention:heldout:hotpot:" + row.get("source_id", "")
            or not isinstance(row.get("question"), str) or not row["question"].strip()
            or row.get("question") != row.get("original_question")
            or any(row.get(key) != value for key, value in base.gold_fields(row["original_gold"]).items())
            or row.get("question_gold_sha256") != canonical([row["source_group_id"], row["split"],
                row["question"], row["original_gold"], row["answer"]])):
        raise ValueError("invalid held-out candidate, original question/gold or split")
    if base.hotpot_normalize(row["original_gold"]) in ("yes", "no", "noanswer"):
        raise ValueError("yes/no/noanswer is not a held-out retention candidate")


def prepare_candidates(val_path, test_path, manifest_path, out, *, seed=17, limit_per_split=0):
    """Verify both split files before reading; never access the TRAIN JSONL."""
    out, manifest_path = Path(out), Path(manifest_path)
    if out.exists():
        raise FileExistsError(out)
    if seed != 17 or type(limit_per_split) is not int or limit_per_split < 0:
        raise ValueError("held-out retention requires seed 17 and a nonnegative per-split limit")
    manifest = read_json(manifest_path)
    sources = {}
    for split, incoming in (("val", val_path), ("test", test_path)):
        path = Path(incoming)
        expected = manifest.get("files", {}).get(split + ".jsonl")
        if (not expected or not path.is_file() or path.stat().st_size != expected.get("bytes")
                or file_sha(path) != expected.get("sha256")):
            raise ValueError("original " + split + " source bytes differ from the dataset manifest")
        sources[split] = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": expected["sha256"]}
    rows, seen, counts, by_split = [], {}, Counter(), {split: Counter() for split in SPLITS}
    for split in SPLITS:
        split_rows = []
        for world in read_jsonl(sources[split]["path"]):
            if world.get("split") != split:
                raise ValueError("source file contains a world outside its original " + split + " split")
            if world.get("family") != "hotpotqa":
                continue
            metadata = world.get("metadata", {})
            identifier = metadata.get("source_id")
            if (not isinstance(identifier, str) or not identifier or world.get("group_id") != "hotpot:" + identifier
                    or metadata.get("official_split") != "dev" or world.get("variant") != "base"
                    or len(world.get("questions", [])) != 1):
                raise ValueError("held-out candidates require original single-question Hotpot dev base worlds")
            question = world["questions"][0]
            if not isinstance(question.get("question"), str) or not question["question"].strip():
                raise ValueError("original held-out question is empty")
            signature = canonical([split, question["question"], question["answer"], world["blocks"]])
            if identifier in seen:
                if seen[identifier] != signature:
                    raise ValueError("Hotpot source group crosses split or has conflicting original question/gold")
                by_split[split]["deduplicated_worlds"] += 1
                continue
            seen[identifier] = signature
            by_split[split]["official_dev_records"] += 1
            fields = base.gold_fields(question["answer"])
            if base.hotpot_normalize(fields["original_gold"]) in ("yes", "no", "noanswer"):
                by_split[split]["excluded_yes_no_noanswer"] += 1
                continue
            row = {"schema": CANDIDATE_SCHEMA, "id": "v7:retention:heldout:hotpot:" + identifier,
                "source_id": identifier, "source_group_id": world["group_id"], "official_split": "dev",
                "split": split, "kind": "common", "question": question["question"],
                "original_question": question["question"], **fields, "hotpot_type": metadata.get("type"),
                "origin_titles": [p["title"] for p in metadata.get("paragraphs", [])],
                "source_world_id": world["id"], "source_world_sha256": canonical(world),
                "source_file_sha256": sources[split]["sha256"],
                "rank": canonical([RANK_NAMESPACE, seed, split, identifier]),
                "question_gold_sha256": canonical([world["group_id"], split, question["question"],
                    fields["original_gold"], fields["answer"]])}
            _validate_candidate(row)
            split_rows.append(row)
            by_split[split]["eligible_non_yes_no"] += 1
            by_split[split]["eligible_numeric"] += row["canonical_numeric_answer"] is not None
        split_rows.sort(key=lambda row: (row["rank"], row["source_id"]))
        if limit_per_split:
            split_rows = split_rows[:limit_per_split]
        if not split_rows:
            raise ValueError("no eligible " + split + " held-out retention candidates")
        rows.extend(split_rows)
        by_split[split]["selected_candidates"] = len(split_rows)
        counts.update(by_split[split])
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "candidates.jsonl", rows)
    receipt = {"schema": CANDIDATE_RECEIPT_SCHEMA, "status": "prepared", "seed": seed,
        "source_manifest": str(manifest_path.resolve()), "source_manifest_sha256": file_sha(manifest_path),
        "sources": sources, "source_revision": manifest.get("source_revision"),
        "candidates_sha256": file_sha(out / "candidates.jsonl"), "selected_candidates": len(rows),
        "counts": dict(counts), "counts_by_split": {split: dict(by_split[split]) for split in SPLITS},
        "limit_per_split": limit_per_split, "ranking": RANK_NAMESPACE,
        "source_code_sha256": file_sha(__file__), "train_sources_read": False,
        "weights_loaded": False, "gpu_used": False, "model_calls": 0,
        "ready_for_paired_training": False, "training_started": False,
        "split_policy": "original val/test only, both official dev; keep source groups and original query/gold; never reassign to train",
        "donor_policy": "no memory attached at screening; later pairing must preserve each candidate split and source_group_id"}
    dump(out / "receipt.json", receipt)
    return receipt


def load_candidates(directory):
    directory = Path(directory)
    receipt = read_json(directory / "receipt.json")
    if (receipt.get("schema") != CANDIDATE_RECEIPT_SCHEMA or receipt.get("status") != "prepared"
            or receipt.get("ready_for_paired_training") is not False
            or file_sha(directory / "candidates.jsonl") != receipt.get("candidates_sha256")):
        raise ValueError("held-out candidate receipt or bytes differ")
    rows = list(read_jsonl(directory / "candidates.jsonl"))
    if len(rows) != receipt.get("selected_candidates"):
        raise ValueError("held-out candidate count differs")
    identifiers, groups = set(), {}
    for row in rows:
        _validate_candidate(row)
        if row["id"] in identifiers or groups.setdefault(row["source_group_id"], row["split"]) != row["split"]:
            raise ValueError("duplicate or cross-split held-out candidate")
        if row.get("source_file_sha256") != receipt.get("sources", {}).get(row["split"], {}).get("sha256"):
            raise ValueError("candidate is not bound to its original split source")
        identifiers.add(row["id"])
    actual = Counter(row["split"] for row in rows)
    if set(actual) != set(SPLITS) or any(actual[s] != receipt.get("counts_by_split", {}).get(s, {}).get("selected_candidates") for s in SPLITS):
        raise ValueError("held-out candidate split counts differ")
    return rows, receipt


def _retained(candidate, checks):
    return {**candidate, "baseline_correct_by_arm": checks, "ready_for_paired_training": False,
        "ready_for_paired_evaluation": set(checks) == set(ARMS),
        "conditional_retention_set": True, "filter_prediction_id": candidate["id"]}


def _validate_provenance(provenance, candidate_receipt=None):
    if any(provenance.get(key) is None for key in PROVENANCE_KEYS):
        raise ValueError("held-out screening model/prompt/answer provenance is incomplete")
    if (provenance["model_repo"] != MODEL_REPO or provenance["dtype"] != "bfloat16"
            or provenance["attention"] != "sdpa" or provenance["greedy"] is not True
            or not 1 <= provenance["max_new_tokens"] <= 256 or provenance.get("base_parameters_frozen") is not True):
        raise ValueError("held-out screening requires the verified frozen greedy BF16 Qwen3-8B")
    if candidate_receipt is not None and provenance.get("candidates_sha256") != candidate_receipt["candidates_sha256"]:
        raise ValueError("screening provenance uses different held-out candidate bytes")


def filter_rows(candidates, generate_batch, out, *, batch_size=32, provenance=None, arms=ARMS):
    """Inference sees original questions only; output schemas forbid TRAIN use."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if type(batch_size) is not int or batch_size < 1 or not arms or len(arms) != len(set(arms)) or set(arms) - set(ARMS):
        raise ValueError("batch size and R/X arms must be valid")
    for candidate in candidates:
        _validate_candidate(candidate)
    provenance = {**(provenance or {}), "filter_engine_sha256": file_sha(base.__file__)}
    _validate_provenance(provenance)
    out.mkdir(parents=True, exist_ok=False)
    counts, by_split = Counter(), {split: Counter() for split in SPLITS}
    receipt = {"schema": FILTER_SCHEMA, "status": "running", "candidates": len(candidates),
        "provenance": provenance, "batch_size": batch_size, "required_arms": list(arms),
        "ready_for_paired_training": False, "ready_for_paired_evaluation": False,
        "target_answer_source": "original independent gold; numeric-only terminal-period canonicalization",
        "memory_used": False, "training_started": False, "optimizer_steps": 0, "automatic_retries": 0}
    dump(out / "receipt.json", receipt)
    started = time.monotonic()
    try:
        with (out / "predictions.jsonl").open("x", encoding="utf-8") as predictions, (out / "retained.jsonl").open("x", encoding="utf-8") as retained:
            for start in range(0, len(candidates), batch_size):
                batch = candidates[start:start + batch_size]
                generated = list(generate_batch([row["question"] for row in batch]))
                if len(generated) != len(batch):
                    raise ValueError("inference callback returned the wrong batch size")
                for candidate, output in zip(batch, generated):
                    row = base.evaluate_candidate(candidate, output, arms=arms)
                    row["question_gold_sha256"] = candidate["question_gold_sha256"]
                    predictions.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    for bucket in (counts, by_split[candidate["split"]]):
                        bucket["processed"] += 1
                        for arm in arms:
                            bucket["correct_" + arm] += row["by_arm"][arm]["score"]["accepted"]
                            bucket["completed_" + arm] += bool(row["by_arm"][arm]["completed"])
                        bucket["retained_required_arms"] += row["accepted"]
                    if row["accepted"]:
                        retained.write(json.dumps(_retained(candidate, {arm: True for arm in arms}), ensure_ascii=False) + "\n")
                predictions.flush()
                retained.flush()
                receipt.update(counts=dict(counts), counts_by_split={s: dict(c) for s, c in by_split.items()})
                dump(out / "receipt.json", receipt)
                print(json.dumps({"event": "heldout_retention_filter", **dict(counts), "by_split": receipt["counts_by_split"]}), flush=True)
        receipt.update(status="complete", ready_for_paired_evaluation=set(arms) == set(ARMS))
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        receipt.update(counts=dict(counts), counts_by_split={s: dict(c) for s, c in by_split.items()}, seconds=time.monotonic() - started)
        receipt["files"] = {name: file_sha(out / name) for name in ("predictions.jsonl", "retained.jsonl") if (out / name).is_file()}
        dump(out / "receipt.json", receipt)
    return receipt


def filter_with_model(candidate_dir, out, model_path, model_manifest, **kwargs):
    """Reuse the original inference body with private, held-out-only globals."""
    model = read_json(model_manifest)
    if model.get("repo_id") != MODEL_REPO:
        raise ValueError("held-out screening requires the same verified Qwen/Qwen3-8B base")
    scope = {**base.filter_with_model.__globals__, "load_candidates": load_candidates,
        "filter_rows": filter_rows, "__file__": __file__}
    adapted = types.FunctionType(base.filter_with_model.__code__, scope, base.filter_with_model.__name__,
        base.filter_with_model.__defaults__, base.filter_with_model.__closure__)
    adapted.__kwdefaults__ = dict(base.filter_with_model.__kwdefaults__ or {})
    return adapted(candidate_dir, out, model_path, model_manifest, **kwargs)


def _verified_filter(directory, candidates, candidate_receipt):
    directory = Path(directory)
    receipt = read_json(directory / "receipt.json")
    arms = receipt.get("required_arms", [])
    if (receipt.get("schema") != FILTER_SCHEMA or receipt.get("status") != "complete"
            or set(arms) not in ({"R"}, {"X"}, {"R", "X"}) or len(arms) != len(set(arms))
            or receipt.get("ready_for_paired_training") is not False or receipt.get("memory_used") is not False
            or receipt.get("optimizer_steps") != 0 or receipt.get("candidates") != len(candidates)
            or receipt.get("counts", {}).get("processed") != len(candidates)):
        raise ValueError("incomplete or incompatible held-out filter output")
    _validate_provenance(receipt.get("provenance", {}), candidate_receipt)
    for name in ("predictions.jsonl", "retained.jsonl"):
        if receipt.get("files", {}).get(name) != file_sha(directory / name):
            raise ValueError("held-out filter file bytes differ")
    predictions = list(read_jsonl(directory / "predictions.jsonl"))
    if len(predictions) != len(candidates):
        raise ValueError("held-out filter coverage differs")
    expected_retained, counts, by_split = [], Counter(), {s: Counter() for s in SPLITS}
    for candidate, row in zip(candidates, predictions):
        expected = base.evaluate_candidate(candidate, {arm: {key: value for key, value in row["by_arm"][arm].items() if key != "score"}
            for arm in arms}, arms=tuple(arms))
        expected["question_gold_sha256"] = candidate["question_gold_sha256"]
        if row != expected:
            raise ValueError("held-out prediction differs in candidate identity, split, independent gold or rescore")
        for bucket in (counts, by_split[candidate["split"]]):
            bucket["processed"] += 1
            for arm in arms:
                bucket["correct_" + arm] += row["by_arm"][arm]["score"]["accepted"]
                bucket["completed_" + arm] += bool(row["by_arm"][arm]["completed"])
            bucket["retained_required_arms"] += row["accepted"]
        if row["accepted"]:
            expected_retained.append(_retained(candidate, {arm: True for arm in arms}))
    if (list(read_jsonl(directory / "retained.jsonl")) != expected_retained or receipt.get("counts") != dict(counts)
            or receipt.get("counts_by_split") != {s: dict(c) for s, c in by_split.items()}
            or receipt.get("ready_for_paired_evaluation") != (set(arms) == set(ARMS))):
        raise ValueError("held-out retained rows or split summary differ from independent rescore")
    return receipt, predictions, expected_retained


def intersect_filters(candidate_dir, r_dir, x_dir, out):
    """Intersect separate complete arms or one complete both-arm run, on CPU."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    candidates, candidate_receipt = load_candidates(candidate_dir)
    directories = {"R": Path(r_dir), "X": Path(x_dir)}
    receipts, predictions = {}, {}
    for arm in ARMS:
        receipt, rows, _ = _verified_filter(directories[arm], candidates, candidate_receipt)
        if arm not in receipt["required_arms"]:
            raise ValueError("filter does not contain the requested arm")
        receipts[arm], predictions[arm] = receipt, rows
    for key in PROVENANCE_KEYS:
        if receipts["R"]["provenance"][key] != receipts["X"]["provenance"][key]:
            raise ValueError("R/X held-out filtering provenance differs: " + key)
    retained, joined, counts, by_split = [], [], Counter(), {s: Counter() for s in SPLITS}
    for index, candidate in enumerate(candidates):
        checks = {arm: predictions[arm][index]["by_arm"][arm]["score"]["accepted"] for arm in ARMS}
        accepted = all(checks.values())
        joined.append({"candidate_id": candidate["id"], "split": candidate["split"],
            "source_group_id": candidate["source_group_id"], "question_gold_sha256": candidate["question_gold_sha256"],
            "accepted_by_arm": checks, "accepted": accepted})
        for bucket in (counts, by_split[candidate["split"]]):
            bucket["processed"] += 1
            for arm in ARMS:
                bucket["correct_" + arm] += checks[arm]
            bucket["retained_both"] += accepted
        if accepted:
            retained.append(_retained(candidate, checks))
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "intersection.jsonl", joined)
    write_rows(out / "retained.jsonl", retained)
    receipt = {"schema": INTERSECTION_SCHEMA, "status": "complete", "candidates": len(candidates),
        "candidates_sha256": candidate_receipt["candidates_sha256"],
        "candidate_receipt_sha256": file_sha(Path(candidate_dir) / "receipt.json"),
        "candidate_directory": str(Path(candidate_dir).resolve()),
        "filter_receipts": {arm: {"directory": str(directories[arm].resolve()),
            "sha256": file_sha(directories[arm] / "receipt.json")} for arm in ARMS},
        "model_contract": {key: receipts["R"]["provenance"][key] for key in PROVENANCE_KEYS},
        "ready_for_paired_training": False, "ready_for_paired_evaluation": True,
        "counts": dict(counts), "counts_by_split": {s: dict(c) for s, c in by_split.items()},
        "training_started": False, "split_policy": "retain original val/test and source groups; never usable as train",
        "files": {name: file_sha(out / name) for name in ("intersection.jsonl", "retained.jsonl")}}
    dump(out / "receipt.json", receipt)
    return receipt


def load_retention(directory, candidate_dir, *, split=None, r_dir=None, x_dir=None,
                   expected_model_manifest_sha256=None):
    """Verify candidate bytes, complete R/X outputs, original gold and split.

    Explicit filter directory overrides allow copied evidence to be inspected
    locally without trusting paths recorded on another machine.
    """
    if split is not None and split not in SPLITS:
        raise ValueError("held-out retention cannot be loaded for train")
    directory, candidate_dir = Path(directory), Path(candidate_dir)
    candidates, candidate_receipt = load_candidates(candidate_dir)
    receipt = read_json(directory / "receipt.json")
    if (receipt.get("schema") != INTERSECTION_SCHEMA or receipt.get("status") != "complete"
            or receipt.get("ready_for_paired_training") is not False or receipt.get("ready_for_paired_evaluation") is not True
            or receipt.get("candidates_sha256") != candidate_receipt["candidates_sha256"]
            or receipt.get("candidate_receipt_sha256") != file_sha(candidate_dir / "receipt.json")):
        raise ValueError("held-out intersection receipt or candidate binding differs")
    if expected_model_manifest_sha256 is not None and receipt.get("model_contract", {}).get("model_manifest_sha256") != expected_model_manifest_sha256:
        raise ValueError("held-out intersection uses a different model manifest")
    predictions = {}
    for arm, override in (("R", r_dir), ("X", x_dir)):
        ref = receipt["filter_receipts"][arm]
        path = Path(override or ref["directory"])
        if file_sha(path / "receipt.json") != ref["sha256"]:
            raise ValueError("held-out filter receipt changed")
        filtered, rows, _ = _verified_filter(path, candidates, candidate_receipt)
        if arm not in filtered["required_arms"] or any(filtered["provenance"][key] != receipt["model_contract"][key] for key in PROVENANCE_KEYS):
            raise ValueError("held-out intersection model or arm provenance differs")
        predictions[arm] = rows
    expected, expected_joined, counts, by_split = [], [], Counter(), {s: Counter() for s in SPLITS}
    for index, candidate in enumerate(candidates):
        checks = {arm: predictions[arm][index]["by_arm"][arm]["score"]["accepted"] for arm in ARMS}
        accepted = all(checks.values())
        expected_joined.append({"candidate_id": candidate["id"], "split": candidate["split"],
            "source_group_id": candidate["source_group_id"], "question_gold_sha256": candidate["question_gold_sha256"],
            "accepted_by_arm": checks, "accepted": accepted})
        for bucket in (counts, by_split[candidate["split"]]):
            bucket["processed"] += 1
            for arm in ARMS:
                bucket["correct_" + arm] += checks[arm]
            bucket["retained_both"] += accepted
        if accepted:
            expected.append(_retained(candidate, checks))
    for name, expected_rows in (("intersection.jsonl", expected_joined), ("retained.jsonl", expected)):
        if file_sha(directory / name) != receipt.get("files", {}).get(name) or list(read_jsonl(directory / name)) != expected_rows:
            raise ValueError("held-out intersection rows differ from independent R/X rescore")
    if receipt.get("counts") != dict(counts) or receipt.get("counts_by_split") != {s: dict(c) for s, c in by_split.items()}:
        raise ValueError("held-out intersection split counts differ")
    return [row for row in expected if split is None or row["split"] == split], receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    candidates = sub.add_parser("candidates")
    candidates.add_argument("--val", type=Path, required=True)
    candidates.add_argument("--test", type=Path, required=True)
    candidates.add_argument("--worlds-manifest", type=Path, required=True)
    candidates.add_argument("--out", type=Path, required=True)
    candidates.add_argument("--limit-per-split", type=int, default=0)
    filtering = sub.add_parser("filter")
    filtering.add_argument("--candidates", type=Path, required=True)
    filtering.add_argument("--out", type=Path, required=True)
    filtering.add_argument("--model", type=Path, required=True)
    filtering.add_argument("--model-manifest", type=Path, required=True)
    filtering.add_argument("--device", required=True)
    filtering.add_argument("--arms", choices=("R", "X", "both"), default="both")
    filtering.add_argument("--batch-size", type=int, default=32)
    filtering.add_argument("--max-new-tokens", type=int, default=128)
    intersection = sub.add_parser("intersect")
    intersection.add_argument("--candidates", type=Path, required=True)
    intersection.add_argument("--r", type=Path, required=True)
    intersection.add_argument("--x", type=Path, required=True)
    intersection.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "candidates":
        result = prepare_candidates(args.val, args.test, args.worlds_manifest, args.out, limit_per_split=args.limit_per_split)
    elif args.action == "filter":
        result = filter_with_model(args.candidates, args.out, args.model, args.model_manifest,
            device=args.device, arms=args.arms, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    else:
        result = intersect_filters(args.candidates, args.r, args.x, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

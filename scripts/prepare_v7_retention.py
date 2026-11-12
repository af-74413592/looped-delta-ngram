"""Prepare Hotpot TRAIN retention candidates and filter with frozen Qwen3-8B.

The ``candidates`` command reads verified, already-local TRAIN worlds or sources;
it never downloads or loads a model. All candidates remain TRAIN and keep the
original Hotpot source group. ``filter`` explicitly loads the verified 8B base,
uses unchanged R/X question-only prompts without any memory. Separate R and X
GPU jobs can be combined by ``intersect`` after both complete. No training runs.

Outputs are new immutable directories. A failed filter keeps its partial
predictions and a failed receipt; it never silently retries or selects by test.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import string
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looped_delta_ngram.data.hotpot import _context_pairs, source_id
from v6_readout_contract import instruction, question_prompt
from v7_answer_contract import canonical_numeric_answer, is_numeric_answer, normalized_answer

CANDIDATE_SCHEMA = "v7_hotpot_train_retention_candidate_v1"
RANK_NAMESPACE = "v7_hotpot_train_retention_v1"
ARMS = ("R", "X")


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def numeric_answer(value):
    """Optional numeric-only audit field; the shared canonicalizer returns text."""
    return canonical_numeric_answer(value) if is_numeric_answer(value) else None


def hotpot_normalize(value):
    """Official Hotpot EM normalization; numeric answers use a stricter rule."""
    value = "".join(char for char in value.lower() if char not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def gold_fields(original):
    if not isinstance(original, str) or not original.strip():
        raise ValueError("official Hotpot answer must be a nonempty string")
    number = numeric_answer(original)
    return {"original_gold": original, "canonical_numeric_answer": number,
            "answer": original.strip() if number is None else number,
            "target_rule": "original gold, except a pure numeric terminal sentence period",
            "numeric_final_period_removed": number is not None and original.strip() != number}


def iter_source(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        yield from read_jsonl(path)
    elif path.suffix == ".json":
        yield from json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("source must be a local official parquet, JSON or JSONL file")


def verified_train_sources(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source manifest requires a list of official_split/path/bytes/sha256 records")
    selected = []
    for row in sources:
        if row.get("official_split") not in ("train", "dev", "test"):
            raise ValueError("source manifest has an unknown official split")
        if row["official_split"] != "train":
            continue  # Do not read holdout passages or labels for retention selection.
        path = Path(row["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        if not path.is_file() or path.stat().st_size != row["bytes"] or file_sha(path) != row["sha256"]:
            raise ValueError("official TRAIN source identity differs: " + str(path))
        selected.append({**row, "path": str(path.resolve())})
    if not selected:
        raise ValueError("no verified official TRAIN source files")
    return manifest, selected


def make_candidate(record, source, seed):
    identifier = source_id(record)
    question = record.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("official question must be a nonempty string")
    if record.get("official_split", "train") != "train":
        raise ValueError("a TRAIN file contains a different declared official split")
    fields = gold_fields(record.get("answer"))
    if hotpot_normalize(fields["original_gold"]) in ("yes", "no", "noanswer"):
        return None
    return {"schema": CANDIDATE_SCHEMA, "id": "v7:retention:hotpot:" + identifier,
        "source_id": identifier, "source_group_id": "hotpot:" + identifier,
        "official_split": "train", "split": "train", "kind": "common",
        "question": question, **fields, "hotpot_type": record.get("type"),
        "origin_titles": [title for title, _ in _context_pairs(record["context"])],
        "source_record_sha256": canonical(record), "source_file_sha256": source["sha256"],
        "rank": canonical([RANK_NAMESPACE, seed, identifier])}


def prepare_candidates(manifest_path, out, *, seed=17, limit=0):
    if type(seed) is not int or type(limit) is not int or limit < 0:
        raise ValueError("seed must be integer and candidate limit nonnegative (0 means all)")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest, sources = verified_train_sources(manifest_path)
    rows, identifiers, counts = [], set(), Counter()
    for source in sources:
        for record in iter_source(source["path"]):
            identifier = source_id(record)
            if identifier in identifiers:
                raise ValueError("duplicate official TRAIN source ID: " + identifier)
            identifiers.add(identifier)
            counts["official_train_records"] += 1
            row = make_candidate(record, source, seed)
            if row is None:
                counts["excluded_yes_no_noanswer"] += 1
                continue
            rows.append(row)
            counts["eligible_non_yes_no"] += 1
            counts["eligible_type/" + str(row["hotpot_type"])] += 1
            counts["eligible_numeric"] += row["canonical_numeric_answer"] is not None
    rows.sort(key=lambda row: (row["rank"], row["source_id"]))
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("no eligible retention candidates")
    out.mkdir(parents=True)
    write_rows(out / "candidates.jsonl", rows)
    receipt = {"schema": "v7_retention_candidates_receipt_v1", "status": "prepared",
        "source_manifest": str(Path(manifest_path).resolve()), "source_manifest_sha256": file_sha(manifest_path),
        "source_revision": manifest.get("source_revision"), "verified_train_sources": sources,
        "counts": dict(counts), "selected_candidates": len(rows), "candidate_limit": limit,
        "selected_by_type": dict(Counter(row["hotpot_type"] for row in rows)),
        "seed": seed, "ranking": RANK_NAMESPACE + ": deterministic source-ID hash, no model outputs",
        "split_policy": "official TRAIN only; retain hotpot:<source_id> group and TRAIN split across memory/common variants; no internal holdout reassignment",
        "donor_policy": "not paired to memory yet; retain origin_titles to exclude related source material at pairing",
        "candidates_sha256": file_sha(out / "candidates.jsonl"), "source_code_sha256": file_sha(__file__),
        "weights_loaded": False, "gpu_used": False, "model_calls": 0, "training_started": False,
        "heldout_records_used": False, "automatic_downloads": False}
    dump(out / "receipt.json", receipt)
    return receipt


def prepare_world_candidates(worlds_path, manifest_path, out, *, seed=17, limit=0):
    """Use the existing frozen world projection, never official dev/test rows."""
    worlds_path, out = Path(worlds_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    if type(seed) is not int or type(limit) is not int or limit < 0:
        raise ValueError("seed must be integer and candidate limit nonnegative")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = manifest.get("files", {}).get(worlds_path.name)
    if not expected or worlds_path.stat().st_size != expected["bytes"] or file_sha(worlds_path) != expected["sha256"]:
        raise ValueError("world input bytes differ from the declared dataset manifest")
    seen, group_splits, rows, counts = {}, {}, [], Counter()
    for world in read_jsonl(worlds_path):
        if world.get("family") != "hotpotqa":
            continue
        meta = world["metadata"]
        identifier = meta["source_id"]
        group = "hotpot:" + identifier
        if world["group_id"] != group:
            raise ValueError("Hotpot world does not retain its official source group")
        previous_split = group_splits.setdefault(group, world["split"])
        if previous_split != world["split"]:
            raise ValueError("Hotpot source group crosses world splits")
        if world["split"] != "train":
            counts["excluded_nontrain_worlds"] += 1
            continue
        if meta.get("official_split") != "train":
            raise ValueError("world TRAIN split includes an official heldout source")
        if world.get("variant") != "base" or len(world["questions"]) != 1:
            raise ValueError("retention preparation requires original single-question Hotpot base worlds")
        question = world["questions"][0]
        signature = canonical([question["question"], question["answer"], world["blocks"]])
        if identifier in seen:
            if seen[identifier] != signature:
                raise ValueError("conflicting worlds for one official Hotpot source ID")
            counts["deduplicated_train_worlds"] += 1
            continue
        seen[identifier] = signature
        counts["official_train_records"] += 1
        record = {"id": identifier, "question": question["question"], "answer": question["answer"],
            "type": meta.get("type"), "context": [[p["title"], p["sentences"]] for p in meta["paragraphs"]]}
        row = make_candidate(record, {"sha256": expected["sha256"]}, seed)
        if row is None:
            counts["excluded_yes_no_noanswer"] += 1
            continue
        row.update(source_world_id=world["id"], source_world_sha256=canonical(world))
        rows.append(row)
        counts["eligible_non_yes_no"] += 1
        counts["eligible_type/" + str(row["hotpot_type"])] += 1
        counts["eligible_numeric"] += row["canonical_numeric_answer"] is not None
    rows.sort(key=lambda row: (row["rank"], row["source_id"]))
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("no eligible TRAIN retention candidates")
    out.mkdir(parents=True)
    write_rows(out / "candidates.jsonl", rows)
    receipt = {"schema": "v7_retention_candidates_receipt_v1", "status": "prepared",
        "source_worlds": str(worlds_path.resolve()), "source_worlds_sha256": expected["sha256"],
        "source_manifest": str(Path(manifest_path).resolve()), "source_manifest_sha256": file_sha(manifest_path),
        "source_revision": manifest.get("source_revision"), "counts": dict(counts),
        "selected_candidates": len(rows), "candidate_limit": limit, "seed": seed,
        "selected_by_type": dict(Counter(row["hotpot_type"] for row in rows)),
        "ranking": RANK_NAMESPACE + ": deterministic source-ID hash, no model outputs",
        "split_policy": "official TRAIN and world TRAIN only; original hotpot:<source_id> group; deduplicate source IDs; no internal holdout reassignment",
        "donor_policy": "not paired to memory yet; origin_titles retained for unrelated-memory pairing",
        "candidates_sha256": file_sha(out / "candidates.jsonl"), "source_code_sha256": file_sha(__file__),
        "weights_loaded": False, "gpu_used": False, "model_calls": 0, "training_started": False,
        "heldout_records_used": False, "automatic_downloads": False}
    dump(out / "receipt.json", receipt)
    return receipt


def selected_arms(value):
    if value == "both":
        return ARMS
    if value in ARMS:
        return (value,)
    raise ValueError("arms must be R, X or both")


def answer_field(text, arm):
    text = text.replace("\r\n", "\n").strip()
    if arm == "X":
        return text if text and "\n" not in text else None
    fields = [match[1].strip() for line in text.splitlines()
              if (match := re.fullmatch(r"Answer:[ \t]*(.*)", line)) is not None]
    # Route choice is not correctness. Recall before the final Answer is allowed,
    # but an absent/duplicated/nonfinal answer field is not accepted.
    return fields[0] if len(fields) == 1 and text.splitlines()[-1].startswith("Answer:") and fields[0] else None


def score_prediction(candidate, prediction, arm):
    field = answer_field(prediction["text"], arm)
    correct = field is not None and normalized_answer(field) == normalized_answer(candidate["answer"])
    return {"answer_field": field, "gold_correct": bool(correct),
        "accepted": bool(prediction["completed"] and correct),
        "scorer": "v7-field-casefold-whitespace-numeric-final-period",
        "hotpot_em_diagnostic": bool(field is not None and hotpot_normalize(field) == hotpot_normalize(candidate["original_gold"])),
        "route_unrestricted": True, "completed_required": True}


def evaluate_candidate(candidate, generated, *, arms=ARMS):
    if set(generated) != set(arms):
        raise ValueError("retention output does not match its declared R/X prompts")
    by_arm = {arm: {**generated[arm], "score": score_prediction(candidate, generated[arm], arm)} for arm in arms}
    return {"candidate_id": candidate["id"], "source_id": candidate["source_id"],
        "source_group_id": candidate["source_group_id"], "split": candidate["split"],
        "original_gold": candidate["original_gold"], "answer": candidate["answer"],
        "by_arm": by_arm, "required_arms": list(arms),
        "accepted": all(by_arm[arm]["score"]["accepted"] for arm in arms)}


def load_candidates(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    path = directory / "candidates.jsonl"
    if (receipt.get("schema") != "v7_retention_candidates_receipt_v1"
            or receipt.get("status") != "prepared" or file_sha(path) != receipt["candidates_sha256"]):
        raise ValueError("retention candidate receipt or bytes differ")
    rows = list(read_jsonl(path))
    if len(rows) != receipt["selected_candidates"]:
        raise ValueError("candidate count differs")
    seen = set()
    for row in rows:
        if (row.get("schema") != CANDIDATE_SCHEMA or row.get("official_split") != "train"
                or row.get("split") != "train" or row["source_group_id"] != "hotpot:" + row["source_id"]
                or row["id"] in seen or any(row.get(key) != value for key, value in gold_fields(row["original_gold"]).items())):
            raise ValueError("invalid or mixed-split retention candidate")
        seen.add(row["id"])
    return rows, receipt


def filter_rows(candidates, generate_batch, out, *, batch_size=32, provenance=None, arms=ARMS):
    """Callback receives only question strings; gold/context never reach inference."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch size must be positive")
    if not arms or len(arms) != len(set(arms)) or set(arms) - set(ARMS):
        raise ValueError("declared filtering arms must be a nonempty unique R/X subset")
    out.mkdir(parents=True)
    counts = Counter()
    receipt = {"schema": "v7_retention_filter_receipt_v1", "status": "running", "candidates": len(candidates),
        "provenance": provenance or {}, "batch_size": batch_size, "counts": {}, "required_arms": list(arms),
        "acceptance": "EOS-complete and independent-gold correct in all declared arms; route unrestricted",
        "ready_for_paired_training": False,
        "target_answer_source": "official original gold with numeric-only terminal-period canonicalization; never the model answer",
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
                    row = evaluate_candidate(candidate, output, arms=arms)
                    predictions.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    counts["processed"] += 1
                    for arm in arms:
                        counts["correct_" + arm] += row["by_arm"][arm]["score"]["accepted"]
                        counts["completed_" + arm] += bool(row["by_arm"][arm]["completed"])
                    counts["retained_required_arms"] += row["accepted"]
                    if row["accepted"]:
                        retained.write(json.dumps({**candidate, "baseline_correct_by_arm": {arm: True for arm in arms},
                            "ready_for_paired_training": set(arms) == set(ARMS),
                            "conditional_retention_set": True, "filter_prediction_id": candidate["id"]}, ensure_ascii=False) + "\n")
                predictions.flush()
                retained.flush()
                receipt["counts"] = dict(counts)
                dump(out / "receipt.json", receipt)
                print(json.dumps({"event": "retention_filter", **dict(counts)}), flush=True)
        receipt.update(status="complete", ready_for_paired_training=set(arms) == set(ARMS))
    except Exception as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        receipt.update(counts=dict(counts), seconds=time.monotonic() - started)
        receipt["files"] = {name: file_sha(out / name) for name in ("predictions.jsonl", "retained.jsonl") if (out / name).is_file()}
        dump(out / "receipt.json", receipt)
    return receipt


def filter_with_model(candidate_dir, out, model_path, model_manifest, *, device, batch_size=32, max_new_tokens=128, arms="both"):
    """Explicit local-only BF16 8B inference; called only by the filter command."""
    if not 1 <= max_new_tokens <= 256:
        raise ValueError("retention decoding cap must be in 1..256")
    if Path(out).exists():
        raise FileExistsError(out)
    arms = selected_arms(arms)
    candidates, candidate_receipt = load_candidates(candidate_dir)
    from prepare_v6_model_manifest import verify_model_files
    manifest = json.loads(Path(model_manifest).read_text(encoding="utf-8"))
    verify_model_files(model_path, manifest)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    versions = {name: parameter._version for name, parameter in model.named_parameters()}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    if not eos or None in eos:
        raise ValueError("verified model must declare EOS token IDs")

    def generate(questions):
        results = [{} for _ in questions]
        for arm in arms:
            prompts = [question_prompt(tokenizer, question, arm=arm) for question in questions]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.inference_mode():
                sequences = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
            for i, tokens in enumerate(sequences[:, inputs.input_ids.shape[1]:].tolist()):
                stop = next((j for j, token in enumerate(tokens) if token in eos), None)
                emitted = tokens if stop is None else tokens[:stop]
                results[i][arm] = {"text": tokenizer.decode(emitted, skip_special_tokens=True),
                    "tokens": emitted, "completed": stop is not None, "eos_token_id": None if stop is None else tokens[stop],
                    "prompt_sha256": hashlib.sha256(prompts[i].encode()).hexdigest(),
                    "provided_action_prefix": "", "vocabulary_mask": False}
        if versions != {name: parameter._version for name, parameter in model.named_parameters()} or any(
                parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("closed-book filtering changed the frozen base")
        return results

    provenance = {"candidate_directory": str(Path(candidate_dir).resolve()),
        "candidate_receipt_sha256": file_sha(Path(candidate_dir) / "receipt.json"),
        "candidates_sha256": candidate_receipt["candidates_sha256"],
        "model": str(Path(model_path).resolve()), "model_manifest_sha256": file_sha(model_manifest),
        "model_repo": manifest["repo_id"], "model_revision": manifest["revision"],
        "device": device, "dtype": "bfloat16", "attention": "sdpa", "greedy": True,
        "max_new_tokens": max_new_tokens, "instruction_by_arm": {arm: instruction(arm) for arm in arms},
        "code_sha256": file_sha(__file__), "prompt_contract_sha256": file_sha(ROOT / "scripts/v6_readout_contract.py"),
        "answer_contract_sha256": file_sha(ROOT / "scripts/v7_answer_contract.py"),
        "automatic_downloads": False, "base_parameters_frozen": True}
    try:
        return filter_rows(candidates, generate, out, batch_size=batch_size, provenance=provenance, arms=arms)
    finally:
        del model


def intersect_filters(candidate_dir, r_dir, x_dir, out):
    """Join complete independent R/X runs by frozen candidate ID, never row count alone."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    candidates, candidate_receipt = load_candidates(candidate_dir)
    directories, receipts = {"R": Path(r_dir), "X": Path(x_dir)}, {}
    for arm, directory in directories.items():
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        if (receipt.get("schema") != "v7_retention_filter_receipt_v1" or receipt.get("status") != "complete"
                or receipt.get("required_arms") != [arm] or receipt.get("candidates") != len(candidates)
                or receipt.get("counts", {}).get("processed") != len(candidates)
                or receipt.get("provenance", {}).get("candidates_sha256") != candidate_receipt["candidates_sha256"]
                or receipt.get("files", {}).get("predictions.jsonl") != file_sha(directory / "predictions.jsonl")):
            raise ValueError("incomplete or mismatched frozen " + arm + " filter output")
        receipts[arm] = receipt
    keys = ("model_manifest_sha256", "model_repo", "model_revision", "dtype", "attention", "greedy",
            "max_new_tokens", "code_sha256", "prompt_contract_sha256", "answer_contract_sha256")
    for key in keys:
        values = [receipts[arm]["provenance"].get(key) for arm in ARMS]
        if any(value is None for value in values) or values[0] != values[1]:
            raise ValueError("R/X filtering provenance differs or is missing: " + key)
    out.mkdir(parents=True)
    summary = {"schema": "v7_retention_intersection_receipt_v1", "status": "running",
        "candidates": len(candidates), "candidates_sha256": candidate_receipt["candidates_sha256"],
        "filter_receipts": {arm: {"directory": str(directories[arm].resolve()),
            "sha256": file_sha(directories[arm] / "receipt.json")} for arm in ARMS},
        "ready_for_paired_training": False, "counts": {}, "training_started": False}
    dump(out / "receipt.json", summary)
    counts = Counter()
    try:
        with (out / "intersection.jsonl").open("x", encoding="utf-8") as joined, (out / "retained.jsonl").open("x", encoding="utf-8") as retained:
            sentinel = object()
            for candidate, r, x in zip_longest(candidates, read_jsonl(directories["R"] / "predictions.jsonl"),
                                               read_jsonl(directories["X"] / "predictions.jsonl"), fillvalue=sentinel):
                if any(value is sentinel for value in (candidate, r, x)):
                    raise ValueError("R/X prediction coverage differs from the candidate list")
                checks = {}
                for arm, prediction in (("R", r), ("X", x)):
                    if (prediction["candidate_id"] != candidate["id"] or prediction["source_id"] != candidate["source_id"]
                            or prediction["source_group_id"] != candidate["source_group_id"]
                            or prediction["split"] != "train" or prediction["original_gold"] != candidate["original_gold"]
                            or prediction["answer"] != candidate["answer"] or set(prediction["by_arm"]) != {arm}):
                        raise ValueError("R/X prediction identity, order or independent gold differs")
                    check = score_prediction(candidate, prediction["by_arm"][arm], arm)
                    if check != prediction["by_arm"][arm]["score"] or check["accepted"] != prediction["accepted"]:
                        raise ValueError("saved correctness flag differs from an independent rescore")
                    checks[arm] = check["accepted"]
                accepted = all(checks.values())
                counts["processed"] += 1
                counts["correct_R"] += checks["R"]
                counts["correct_X"] += checks["X"]
                counts["retained_both"] += accepted
                joined.write(json.dumps({"candidate_id": candidate["id"], "accepted_by_arm": checks,
                                         "accepted": accepted}) + "\n")
                if accepted:
                    retained.write(json.dumps({**candidate, "baseline_correct_by_arm": checks,
                        "ready_for_paired_training": True, "conditional_retention_set": True,
                        "filter_prediction_id": candidate["id"]}, ensure_ascii=False) + "\n")
        summary.update(status="complete", ready_for_paired_training=True)
    except Exception as error:
        summary.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        summary["counts"] = dict(counts)
        summary["files"] = {name: file_sha(out / name) for name in ("intersection.jsonl", "retained.jsonl") if (out / name).is_file()}
        dump(out / "receipt.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("candidates", help="CPU only: verify local sources and freeze TRAIN candidates")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-manifest", type=Path, help="raw official local source manifest")
    source.add_argument("--worlds", type=Path, help="existing frozen TRAIN/worlds JSONL; preferred current input")
    prepare.add_argument("--worlds-manifest", type=Path, help="required with --worlds; verifies exact source bytes")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--limit", type=int, default=0, help="deterministic prefix count; 0 keeps all eligible candidates")
    filtering = sub.add_parser("filter", help="explicit frozen 8B inference, no memory and no training")
    filtering.add_argument("--candidates", type=Path, required=True)
    filtering.add_argument("--out", type=Path, required=True)
    filtering.add_argument("--model", type=Path, required=True)
    filtering.add_argument("--model-manifest", type=Path, required=True)
    filtering.add_argument("--device", required=True)
    filtering.add_argument("--arms", choices=("R", "X", "both"), default="both")
    filtering.add_argument("--batch-size", type=int, default=32)
    filtering.add_argument("--max-new-tokens", type=int, default=128)
    intersection = sub.add_parser("intersect", help="CPU only: verify and intersect complete independent R/X runs")
    intersection.add_argument("--candidates", type=Path, required=True)
    intersection.add_argument("--r", type=Path, required=True)
    intersection.add_argument("--x", type=Path, required=True)
    intersection.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "candidates":
        if args.worlds:
            if not args.worlds_manifest:
                parser.error("--worlds requires --worlds-manifest")
            result = prepare_world_candidates(args.worlds, args.worlds_manifest, args.out, seed=args.seed, limit=args.limit)
        else:
            result = prepare_candidates(args.source_manifest, args.out, seed=args.seed, limit=args.limit)
    elif args.action == "filter":
        result = filter_with_model(args.candidates, args.out, args.model, args.model_manifest,
            device=args.device, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, arms=args.arms)
    else:
        result = intersect_filters(args.candidates, args.r, args.x, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

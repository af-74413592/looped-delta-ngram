"""Grade paired F0/F7 math chat and raw HumanEval generations on CPU.

HumanEval requires the validated CPython WASI worker, runtime and
validation report. No model, tokenizer, checkpoint or guest code runs on the host.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import _math, _wasi, probe_data as pd, prompts
from .journal import hash_value, read, require, sha


def _validate_job(job, probes, kinds):
    expected = {"math": prompts.MATH_PROTOCOL, "code": prompts.CODE_PROTOCOL}
    require(job["protocol"] == "qwen8b_evaluation" and job["retention"] == pd.RECORDS_SHA256
            and hash_value(job["generation"]) == hash_value(expected), "wrong evaluation protocol")
    states = job["state_content_sha256"]
    require(states["F7"] == job["commits"][7]["state_content_sha256"]
            and all(re.fullmatch("[0-9a-f]{64}", states[s]) for s in ("F0", "F7")), "wrong source state")
    available = set(job.get("suites", pd.COUNTS))
    require(set(kinds) <= available, "requested suite absent from job")
    rendered = {p["id"]: p["prompt_sha256"] for p in probes if p["kind"] in available}
    for p in prompts.math_items(probes) if "math" in available else ():
        text = "<|im_start|>user\n" + prompts.PROMPT + p["problem"] + "<|im_end|>\n" + prompts.END
        rendered[p["id"]] = prompts.sha_text(text)
    ids = job["input_ids_sha256"]
    require(job["rendered_prompt_sha256"] == rendered and ids.keys() == rendered.keys()
            and all(re.fullmatch("[0-9a-f]{64}", value) for value in ids.values()), "wrong prompt bindings")


def _validate_row(row, probe, job):
    uid = probe["id"]
    require(row["task_id"] == uid and row["prompt_sha256"] == probe["prompt_sha256"]
            and row["rendered_prompt_sha256"] == job["rendered_prompt_sha256"][uid]
            and row["input_ids_sha256"] == job["input_ids_sha256"][uid], "wrong task or prompt: " + uid)
    protocol = job["generation"][probe["kind"]]
    limit, eos = protocol["max_new_tokens"], protocol["stop_token_ids"]
    tokens = row["token_ids"]
    require(isinstance(row["completion"], str) and type(row["prompt_tokens"]) is int and row["prompt_tokens"] > 0
            and isinstance(tokens, list) and all(type(t) is int and t >= 0 and t not in eos for t in tokens)
            and type(row["generated_tokens"]) is int and row["generated_tokens"] == len(tokens) <= limit,
            "invalid token trace: " + uid)
    stop, marker = row["stop_token_id"], row["stop_string"]
    # A textual stop can complete on the last token. EOS is excluded from token_ids.
    if marker is not None:
        require(marker in protocol["stop_strings"] and stop is None and tokens, "invalid text stop: " + uid)
    elif stop is not None:
        require(type(stop) is int and stop in eos and len(tokens) < limit, "invalid EOS: " + uid)
    else:
        require(len(tokens) == limit, "early truncation: " + uid)
    complete = marker is not None or stop is not None
    require(row["truncated"] is (not complete) and row["completed"] is complete
            and row["stopped_on_eos"] is (stop is not None), "inconsistent stop metadata: " + uid)


def _endpoint(source, job, job_hash, kind, stage, probes):
    key = f"answers/F{stage}/{kind}"
    folder = source / key
    files = {name: (folder / name).read_bytes() for name in ("summary.json", "result.json", "trace.jsonl")}
    digests = {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}
    expected = dict(key=key, job=job_hash, files=digests)
    receipt = read(folder / "receipt.json")
    require(receipt == dict(**expected, sha256=hash_value(expected)), "invalid receipt or artifact: " + key)
    run = job["source_run"]
    summary = json.loads(files["summary.json"])
    fields = dict(suite=kind, stage=stage, method=run["method"], source_run=run["chain_run_id"],
                  source_checkpoint=run["checkpoint"], status="completed", n=len(probes),
                  state_content_sha256=job["state_content_sha256"][f"F{stage}"],
                  protocol=job["generation"][kind], trace_sha256=digests["trace.jsonl"])
    require(hash_value(summary) == hash_value(json.loads(files["result.json"]))
            and hash_value({k: summary.get(k) for k in fields}) == hash_value(fields),
            "wrong generation binding: " + key)
    rows = [json.loads(line) for line in files["trace.jsonl"].splitlines()]
    require(len(rows) == len(probes), "partial or extra rows: " + key)
    for row, probe in zip(rows, probes):
        _validate_row(row, probe, job)
    return rows, receipt["sha256"]


def _prepare(source, job, job_hash, data, probes, kind):
    selected = [p for p in probes if p["kind"] == kind]
    keys = pd.load_grading(kind, data / pd.GRADING_FOLDER)
    require([p["id"] for p in selected] == list(keys) and len(keys) == pd.COUNTS[kind],
            "wrong reference population")
    if kind == "code":
        require(all(keys[p["id"]]["prompt"] == p["question"] for p in selected), "wrong HumanEval prefix")
    endpoints = {s: _endpoint(source, job, job_hash, kind, s, selected) for s in (0, 7)}
    require([r["prompt_tokens"] for r in endpoints[0][0]] == [r["prompt_tokens"] for r in endpoints[7][0]],
            "different prompt lengths across endpoints")
    return keys, endpoints


def _score(kind, scorer, row, gold):
    if kind == "math":
        # Truncation is diagnostic only. Preserve the generated text verbatim.
        return dict(row, **scorer.score(gold["answer"], row["completion"]))
    result = scorer.check(row["task_id"], _wasi.build_program(gold, row["completion"]))
    if (result.get("status") == "runtime_compatibility_error"
            and result.get("result") == "runtime_compatibility_error"
            and result.get("passed") is None):
        return {**row, **result, "passed": False, "correct": False}
    if result.get("status") != "completed" or type(result.get("passed")) is not bool:
        raise RuntimeError("WASI infrastructure failure: " + row["task_id"])
    return dict(row, **result, correct=result["passed"])


def _metrics(kind, results, ids):
    metrics = _math.result_metrics(results, ids)
    counts = {"truncated": sum(r["truncated"] for r in results)}
    if kind == "math":
        counts["boxed"] = sum(bool(re.search(r"\\boxed\s*\{", r["completion"])) for r in results)
        counts["terminal_box"] = sum(r["extraction"] == "terminal_box" for r in results)
    else:
        passed = metrics["correct_count"]
        metrics.update(passed=passed, pass_at_1=passed / len(ids),
                       wilson_95_interval=_wasi.wilson_interval(passed, len(ids)))
    for name, count in counts.items():
        metrics[name + "_count"] = count
        metrics[name + "_rate"] = count / len(ids)
    metrics["mean_generated_tokens"] = sum(r["generated_tokens"] for r in results) / len(ids)
    metrics["stop_counts"] = dict(Counter("length" if r["truncated"] else
                                          r["stop_string"] or str(r["stop_token_id"]) for r in results))
    return metrics


def _write(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def _grade_pair(folder, job_hash, kind, prepared, scorer, report):
    keys, endpoints = prepared
    ids = list(keys)
    paired = report["results"][kind] = {}
    summaries = report["endpoints"][kind] = {}
    grades = {}
    for stage, (rows, receipt) in endpoints.items():
        label = f"F{stage}"
        target = folder / kind / label
        target.mkdir(parents=True)
        results = grades[stage] = [_score(kind, scorer, row, keys[row["task_id"]]) for row in rows]
        require([r["task_id"] for r in results] == ids, "partial scoring")
        paired[label] = stats = _metrics(kind, results, ids)
        _write(target / "results.json", results)
        with (target / "trace.jsonl").open("wb") as trace:
            for r in results:
                trace.write((json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode())
        if stats["unresolved_count"]:
            report["status"] = "completed_with_unresolved"
        summary = dict(stage=stage, suite=kind, job_sha256=job_hash, scored_count=len(results),
                       status="completed_with_unresolved" if stats["unresolved_count"] else "completed",
                       source_receipt_sha256=receipt, metrics=stats, results_sha256=sha(target / "results.json"),
                       trace_sha256=sha(target / "trace.jsonl"))
        if stage:
            transitions = _math.transition_counts(grades[0], grades[7], ids)
            if transitions["lost"] is not None:
                transitions["both_correct"] = paired["F0"]["correct_count"] - transitions["lost"]
                transitions["both_wrong"] = len(ids) - paired["F0"]["correct_count"] - transitions["gained"]
                if kind == "code":
                    transitions["pass_at_1_change"] = -transitions["accuracy_drop"]
            summary["transitions"] = paired["transitions"] = transitions
        _write(target / "summary.json", summary)
        summaries[label] = sha(target / "summary.json")


def score_pair(source, output, data, *, suite=None, wasi_worker=_wasi.WORKER, runtime=None, validation=None):
    """Verify both endpoint receipts before starting any scoring worker."""
    if output.exists():
        raise FileExistsError(output)
    payload = (source / "job.json").read_bytes()
    job, job_hash = json.loads(payload), hashlib.sha256(payload).hexdigest()
    probes = pd.load_probes(data / pd.PROBE_FOLDER)
    kinds = (suite,) if suite else tuple(pd.COUNTS)
    _validate_job(job, probes, kinds)
    prepared = {kind: _prepare(source, job, job_hash, data, probes, kind) for kind in kinds}
    report = dict(job_sha256=job_hash, protocol=job["protocol"], generation=job["generation"],
                  method=job["source_run"]["method"], source_run=job["source_run"]["chain_run_id"],
                  status="completed", scorer={}, results={}, endpoints={})
    if "math" in kinds:
        if importlib.metadata.version("math-verify") != _math.MATH_VERIFY_VERSION:
            raise RuntimeError(f"requires math-verify=={_math.MATH_VERIFY_VERSION}")
        report["scorer"]["math"] = _math.scoring_protocol()
    if "code" in kinds:
        report["scorer"]["code"] = _wasi.validate(wasi_worker, runtime, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        folder = Path(scratch) / "grades"
        for kind in kinds:
            worker = closing(_math.MathScorer()) if kind == "math" else _wasi.Worker(wasi_worker, runtime)
            with worker as scorer:
                _grade_pair(folder, job_hash, kind, prepared[kind], scorer, report)
        require(sha(source / "job.json") == job_hash, "job changed while grading")
        _write(folder / "paired.json", report)
        folder.rename(output)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="method directory containing job.json and answers/")
    cli.add_argument("--output", type=Path, required=True, help="fresh directory for paired grades")
    cli.add_argument("--data", type=Path, default=Path("data"), help="root containing both retention directories")
    cli.add_argument("--suite", choices=tuple(pd.COUNTS), help="default: grade both suites")
    cli.add_argument("--wasi-worker", type=Path, default=_wasi.WORKER, help="override the bundled, pinned worker")
    cli.add_argument("--runtime", type=Path, help="validated CPython WASM binary")
    cli.add_argument("--validation", type=Path, help="directory containing validated summary and canonical results")
    args = cli.parse_args(argv)
    if args.suite != "math" and not all((args.runtime, args.validation)):
        cli.error("HumanEval requires --runtime and --validation")
    report = score_pair(args.input, args.output, args.data, suite=args.suite, wasi_worker=args.wasi_worker,
                        runtime=args.runtime, validation=args.validation)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

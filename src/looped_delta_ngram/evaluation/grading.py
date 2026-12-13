"""Paired CPU scoring for the pinned MATH and HumanEval populations.

Generation backends verify their source receipts before opening a scoring worker.
The symbolic checker and isolated WASI worker retain their original file pins.
"""
from collections import Counter
from contextlib import closing
import importlib.metadata
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..qwen8b.evaluation import _math, _wasi, probe_data as pd
from .journal import require, sha


def validate_row(row, probe, job):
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


def population(data, probes, kind):
    selected = [p for p in probes if p["kind"] == kind]
    keys = pd.load_grading(kind, data / pd.GRADING_FOLDER)
    require([p["id"] for p in selected] == list(keys) and len(keys) == pd.COUNTS[kind],
            "wrong reference population")
    if kind == "code":
        require(all(keys[p["id"]]["prompt"] == p["question"] for p in selected), "wrong HumanEval prefix")
    return selected, keys


def check_lengths(endpoints):
    require([r["prompt_tokens"] for r in endpoints[0][0]] == [r["prompt_tokens"] for r in endpoints[7][0]],
            "different prompt lengths across endpoints")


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


def _grade_pair(folder, job_hash, kind, prepared, scorer, report, source_field):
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
                       **{source_field: receipt}, metrics=stats, results_sha256=sha(target / "results.json"),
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


def publish(output, prepared, report, *, runtime=None, validation=None, wasi_worker=_wasi.WORKER,
            source_field="source_receipt_sha256", job_file=None):
    """Score both stages and publish their paired report together in a new directory."""
    job_hash = report["job_sha256"]
    kinds = tuple(prepared)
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
                _grade_pair(folder, job_hash, kind, prepared[kind], scorer, report, source_field)
        if job_file is not None:
            require(sha(job_file) == job_hash, "job changed while grading")
        _write(folder / "paired.json", report)
        folder.rename(output)
    return report

"""Grade paired F0/F7 math chat and raw HumanEval generations on CPU.

HumanEval requires the validated CPython WASI worker, runtime and
validation report. No model, tokenizer, checkpoint or guest code runs on the host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from ...evaluation import grading
from ...evaluation.endpoints import math_text
from ...evaluation.grading import _metrics, _score, _write, validate_row as _validate_row
from . import _wasi, probe_data as pd, prompts
from .journal import hash_value, read, require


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
        text = math_text(p["problem"])
        rendered[p["id"]] = prompts.sha_text(text)
    ids = job["input_ids_sha256"]
    require(job["rendered_prompt_sha256"] == rendered and ids.keys() == rendered.keys()
            and all(re.fullmatch("[0-9a-f]{64}", value) for value in ids.values()), "wrong prompt bindings")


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
    selected, keys = grading.population(data, probes, kind)
    endpoints = {s: _endpoint(source, job, job_hash, kind, s, selected) for s in (0, 7)}
    grading.check_lengths(endpoints)
    return keys, endpoints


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
    return grading.publish(output, prepared, report, runtime=runtime, validation=validation,
                           wasi_worker=wasi_worker, job_file=source / "job.json")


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

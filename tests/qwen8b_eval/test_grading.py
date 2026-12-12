"""Portable controls for locked questions, grading receipts and paired score reports."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from looped_delta_ngram.qwen8b.evaluation import _math, _wasi, grade, probe_data as pd, prompts, validate_wasi
from looped_delta_ngram.qwen8b.evaluation.journal import Journal, hash_value, read, sha


def synthetic():
    records, grading = [], {"math": {}, "code": {}}
    for kind, n in pd.COUNTS.items():
        for i in range(n):
            uid = f"{kind}/{i}"
            prompt = pd.MATH_PROMPT.format(problem=str(i)) if kind == "math" else f"def f{i}():\n"
            records.append(dict(id=uid, task_id=uid, kind=kind, question=prompt,
                                prompt_sha256=prompts.sha_text(prompt), reference="    return 1\n"))
            grading[kind][uid] = dict(prompt=prompt, answer=str(i))
    return records, grading


def fixture_job(root, probes, keys, suites=("math", "code")):
    items = [p for p in probes if p["kind"] in suites]
    rendered = {p["id"]: p["prompt_sha256"] for p in items}
    if "math" in suites:
        for p in prompts.math_items(items):
            rendered[p["id"]] = prompts.sha_text(
                "<|im_start|>user\n" + prompts.PROMPT + p["problem"] + "<|im_end|>\n" + prompts.END)
    job = dict(protocol="qwen8b_evaluation", retention=pd.RECORDS_SHA256, suites=list(suites),
               generation=dict(math=prompts.MATH_PROTOCOL, code=prompts.CODE_PROTOCOL),
               source_run=dict(method="mean_slot", checkpoint="fixture", chain_run_id="cpu"),
               commits=[{}]*7 + [dict(state_content_sha256="7"*64)],
               state_content_sha256={"F0": "0"*64, "F7": "7"*64}, rendered_prompt_sha256=rendered,
               input_ids_sha256={uid: hash_value(uid) for uid in rendered})
    journal = Journal(root, job, SimpleNamespace(publish_json=grade._write))
    for stage in (0, 7):
        for kind in suites:
            rows = []
            for p in items:
                if p["kind"] != kind:
                    continue
                uid = p["id"]
                text = r"\boxed{" + keys[kind][uid]["answer"] + "}" if kind == "math" else p["reference"]
                if stage and not rows:
                    text = "No final answer" if kind == "math" else "    raise AssertionError\n"
                capped = len(rows) == 1
                marker = "\ndef" if kind == "code" and len(rows) == 2 else None
                ids = [27] * (pd.MAX_NEW_TOKENS[kind] if capped else 4)
                eos = not capped and not marker
                rows.append(dict(task_id=uid, prompt_sha256=p["prompt_sha256"],
                                 rendered_prompt_sha256=rendered[uid], input_ids_sha256=job["input_ids_sha256"][uid],
                                 completion=text, token_ids=ids, generated_tokens=len(ids), prompt_tokens=7,
                                 stopped_on_eos=eos, stop_token_id=151645 if eos else None, stop_string=marker,
                                 truncated=capped, completed=not capped))
            key = f"answers/F{stage}/{kind}"
            folder = root / key
            folder.mkdir(parents=True)
            trace = folder / "trace.jsonl"
            trace.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
            meta = dict(suite=kind, method="mean_slot", source_run="cpu", source_checkpoint="fixture",
                        stage=stage, n=len(rows), status="completed", trace_sha256=sha(trace),
                        state_content_sha256=job["state_content_sha256"][f"F{stage}"], protocol=job["generation"][kind])
            grade._write(folder / "summary.json", meta)
            journal.commit(key, meta, files=["summary.json", "trace.jsonl"])
    return job


@pytest.mark.parametrize("suites", [("math",), ("code",), ("math", "code")])
def test_validate_population_and_receipts(tmp_path, monkeypatch, suites):
    probes, keys = synthetic()
    monkeypatch.setattr(pd, "load_grading", lambda kind, _: keys[kind])
    job = fixture_job(tmp_path, probes, keys, suites)
    grade._validate_job(job, probes, suites)
    digest = sha(tmp_path / "job.json")
    for kind in suites:
        _, endpoints = grade._prepare(tmp_path, job, digest, tmp_path, probes, kind)
        assert len(endpoints[0][0]) == len(endpoints[7][0]) == pd.COUNTS[kind]
        folder = tmp_path / f"answers/F7/{kind}"
        (folder / "trace.jsonl").write_bytes(b"{}\n")
        with pytest.raises(ValueError, match="receipt"):
            grade._prepare(tmp_path, job, digest, tmp_path, probes, kind)
    job["rendered_prompt_sha256"][next(iter(job["rendered_prompt_sha256"]))] = "f"*64
    with pytest.raises(ValueError, match="prompt"):
        grade._validate_job(job, probes, suites)


def test_text_stop_at_budget_and_malformed_metadata(tmp_path):
    probes, keys = synthetic()
    job = fixture_job(tmp_path, probes, keys, ("code",))
    probe = probes[pd.COUNTS["math"]]
    trace = tmp_path / "answers/F0/code/trace.jsonl"
    row = json.loads(trace.read_bytes().splitlines()[0])
    full = dict(row, token_ids=[77]*256, generated_tokens=256, stopped_on_eos=False,
                stop_token_id=None, stop_string="\ndef")
    grade._validate_row(full, probe, job)
    for bad in (dict(full, stop_token_id=151645), dict(full, stop_string="invalid"),
                dict(full, stop_string=None), dict(row, token_ids=[151645]*4),
                dict(row, generated_tokens=True), dict(row, task_id="new"), dict(row, input_ids_sha256="new")):
        with pytest.raises(ValueError):
            grade._validate_row(bad, probe, job)


def test_strict_parser_and_unresolved():
    assert _math.extract_final_answer(r"Work \boxed{3}.") == ("3", "terminal_box")
    assert _math.extract_final_answer(r"\boxed{3} more")[0] is None
    assert _math.extract_final_answer(r"\boxed{3} \boxed{")[0] is None
    assert _math.extract_final_answer("Answer: 7") == ("7", "terminal_answer_line")
    unknown = [dict(task_id="q", correct=None, status="checker_timeout")]
    assert _math.result_metrics(unknown, ["q"])["accuracy"] is None
    assert _math.transition_counts(unknown, unknown, ["q"])["lost"] is None


def test_code_score_treats_guest_compatibility_error_as_failed_candidate():
    row = dict(task_id="code/0", completion="    import numpy\n    return 0\n",
               truncated=False, generated_tokens=6, stop_string=None, stop_token_id=151645)
    gold = dict(prompt="def f():\n", test="def check(c): assert c() == 0\n", entry_point="f")
    compat = SimpleNamespace(check=lambda tid, _: dict(
        task_id=tid, status="runtime_compatibility_error", result="runtime_compatibility_error",
        passed=None, exception_type="ModuleNotFoundError", module="numpy"))
    scored = grade._score("code", compat, row, gold)
    assert scored["passed"] is False and scored["correct"] is False
    assert scored["status"] == "runtime_compatibility_error"
    assert scored["exception_type"] == "ModuleNotFoundError" and scored["module"] == "numpy"
    metrics = grade._metrics("code", [scored], ["code/0"])
    assert metrics["unresolved_count"] == 0 and metrics["pass_at_1"] == 0.0
    assert metrics["status_counts"] == {"runtime_compatibility_error": 1}

    infra = SimpleNamespace(check=lambda tid, _: dict(
        task_id=tid, status="infrastructure_error", passed=None, error="boom"))
    with pytest.raises(RuntimeError, match="WASI infrastructure failure"):
        grade._score("code", infra, row, gold)


def test_no_unvalidated_host_execution(tmp_path):
    marker = tmp_path / "untrusted.py"
    marker.write_text("raise AssertionError('never execute this worker')", encoding="utf-8")
    with pytest.raises(ValueError, match="WASI worker"):
        _wasi.validate(marker, marker, tmp_path)
    with pytest.raises(ValueError, match="WASI worker"):
        _wasi.Worker(marker, marker).start()


def test_bundled_worker_and_dataset_pin(tmp_path):
    assert sha(_wasi.WORKER) == _wasi.WORKER_SHA256
    bad = tmp_path / "untrusted.gz"
    bad.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="wrong HumanEval archive"):
        validate_wasi._canonical(bad)
    with pytest.raises(ValueError, match="wrong WASI runtime"):
        validate_wasi.validate(bad, bad, tmp_path / "validation")
    assert not (tmp_path / "validation").exists()


def external(key):
    if not os.environ.get(key):
        pytest.skip(f"set {key} for this offline integration test")
    return Path(os.environ[key])


def test_locked_data():
    data = external("QWEN8B_DATA")
    report = pd.audit(data / pd.PROBE_FOLDER, data / pd.GRADING_FOLDER)
    assert {k: g["count"] for k, g in report["groups"].items()} == {"math": 128, "code": 64}
    assert not report["model_loaded"] and not report["code_executed"]


@pytest.mark.parametrize("kind", ["math", "code"])
def test_cli_positive_and_negative_controls(tmp_path, kind):
    data = external("QWEN8B_DATA")
    python = os.environ.get("QWEN8B_GRADING_PYTHON", sys.executable)
    package = "math_verify" if kind == "math" else "wasmtime"
    if python == sys.executable and not importlib.util.find_spec(package):
        pytest.skip(f"install {package} in the grading environment")
    args = []
    if kind == "code":
        args = ["--runtime", external("QWEN8B_WASI_RUNTIME"),
                "--validation", external("QWEN8B_WASI_VALIDATION")]
        if os.environ.get("QWEN8B_WASI_WORKER"):
            args.extend(["--wasi-worker", external("QWEN8B_WASI_WORKER")])
    probes = pd.load_probes(data / pd.PROBE_FOLDER)
    keys = {kind: pd.load_grading(kind, data / pd.GRADING_FOLDER)}
    fixture_job(tmp_path / "input", probes, keys, (kind,))
    dest = tmp_path / "grades"
    env = dict(os.environ, PYTHONPATH=str(Path(pd.__file__).resolve().parents[3]))
    command = [grade.__name__] if kind == "math" else [grade.__package__, "grade"]
    subprocess.run([python, "-B", "-m", *command, "--suite", kind, "--input", tmp_path / "input",
                    "--output", dest, "--data", data, *args], check=True, env=env, timeout=240)
    result = read(dest / "paired.json")
    panel = result["results"][kind]
    n = pd.COUNTS[kind]
    assert result["status"] == "completed"
    assert panel["F0"]["correct_count"] == n and panel["F7"]["correct_count"] == n-1
    assert panel["transitions"]["lost"] == 1 and panel["transitions"]["gained"] == 0
    assert panel["F0"]["truncated_count"] == 1
    if kind == "code":
        assert panel["F7"]["pass_at_1"] == (n-1)/n
    else:
        assert panel["F0"]["terminal_box_rate"] == 1.
    assert sha(dest / kind / "F7/summary.json") == result["endpoints"][kind]["F7"]

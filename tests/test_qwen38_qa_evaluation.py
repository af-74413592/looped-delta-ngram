from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from looped_delta_ngram.memory_qa_scoring import V75_VALIDATION_STRATA
from looped_delta_ngram.train.qwen38.qa_evaluation import MemoryQAEvaluationQueue, score_memory_qa
from looped_delta_ngram.train.qwen38.evaluation import EvaluationQueue, EvaluationSpec, _canonical, _digest
from looped_delta_ngram.train.qwen38.drift import evaluate_drift
from test_qwen38_drift import CONTRACT, fixture, protocol


COUNTS = {"memory": 4, "unknown": 3, "common": 3}


def references():
    return [{"id": f"q{i}", "stratum": stratum,
             "reference": {"kind": stratum.rsplit("/", 1)[1],
                           "answer": "unknown" if stratum.endswith("/absent") else "Paris"}}
            for i, stratum in enumerate(V75_VALIDATION_STRATA)]


def records(*, correct=True, text=None, completed=True):
    return [{**row, "generation": {"text": text if text is not None else (
        "Answer: " + row["reference"]["answer"] if correct else "Answer: wrong"),
        "completed": completed}} for row in references()]


def queue(path, *, drift=False, arm="X"):
    return MemoryQAEvaluationQueue(path, training_contract_sha256=CONTRACT,
        dataset_sha256="a" * 64, reference_rows=references(), arm=arm,
        expected_counts=COUNTS, require_drift=drift)


def publish(q, tmp_path, step=1, drift_protocol=None):
    path = tmp_path / f"checkpoint-{step}.pt"
    path.write_bytes(f"checkpoint {step}".encode())
    return q.publish(path, step=step, training_contract_sha256=CONTRACT, drift_protocol=drift_protocol)


def record(q, job, rows=None, drift_report=None):
    return q.record_generations(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
        evaluation_sha256=job["evaluation_sha256"], records=records() if rows is None else rows,
        drift_report=drift_report)


def test_selection_uses_lenient_macro_with_strict_as_diagnostic_and_keeps_first(tmp_path):
    q = queue(tmp_path / "qa")
    first = publish(q, tmp_path, 1)
    record(q, first)
    second = publish(q, tmp_path, 2)
    worse = records(correct=False)
    record(q, second, worse)
    best = q.best()
    assert best["step"] == 1
    assert best["metrics"]["lenient_macro"] == 1.
    assert best["metrics"]["strict_macro_diagnostic"] == 0.  # X extra Answer: fails strict.
    assert best["summary"]["headline"]["group"] == "memory"
    assert best["summary"]["groups"]["unknown"]["lenient"]["total"] == 3
    record(q, second)  # A better retry is audit only.
    restarted = MemoryQAEvaluationQueue.open(q.directory)
    assert restarted.best()["step"] == 1
    assert len(restarted.observations(second["job_id"])) == 2


def test_same_parser_for_arms_and_normal_completion_required():
    raw = records()
    raw[0]["generation"]["text"] = "Recall:\nextra content\nAnswer: " + raw[0]["reference"]["answer"]
    _, r = score_memory_qa(raw, reference_rows=references(), arm="R", expected_counts=COUNTS)
    _, x = score_memory_qa(raw, reference_rows=references(), arm="X", expected_counts=COUNTS)
    assert r["lenient_macro"] == x["lenient_macro"] == 1.
    raw[0]["generation"]["completed"] = False
    _, summary = score_memory_qa(raw, reference_rows=references(), arm="X", expected_counts=COUNTS)
    assert summary["lenient_macro"] == .9


@pytest.mark.parametrize("change", ["missing", "duplicate", "answer", "stratum", "completion", "arm"])
def test_complete_reference_bound_raw_is_required(tmp_path, change):
    q = queue(tmp_path / "qa")
    job = publish(q, tmp_path)
    raw = records()
    if change == "missing": raw.pop()
    elif change == "duplicate": raw[-1] = deepcopy(raw[0])
    elif change == "answer": raw[0]["reference"] = {**raw[0]["reference"], "answer": "wrong"}
    elif change == "stratum": raw[0]["stratum"] = "different"
    elif change == "completion": raw[0]["generation"].pop("completed")
    else: raw[0]["readout_arm"] = "R"
    with pytest.raises(ValueError): record(q, job, raw)
    assert q.best() is None
    with pytest.raises(TypeError):
        q.record_generations(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
            evaluation_sha256=job["evaluation_sha256"], metrics={"lenient_macro": 1.})


def test_raw_evidence_corruption_is_detected_before_selection(tmp_path):
    q = queue(tmp_path / "qa")
    job = publish(q, tmp_path)
    record(q, job)
    path, = (q.directory / "evidence").glob("*.json")
    evidence = json.loads(path.read_text())
    evidence["records"][0]["generation"]["text"] = "wrong"
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="content"): q.best()


def test_no_conversion_of_old_queue_or_policy_reinterpretation(tmp_path):
    directory = tmp_path / "old"
    EvaluationQueue(directory, training_contract_sha256=CONTRACT)
    old = (directory / "run.json").read_bytes()
    with pytest.raises(ValueError, match="immutable"): queue(directory)
    assert (directory / "run.json").read_bytes() == old
    q = queue(tmp_path / "new")
    with pytest.raises(ValueError, match="immutable"): queue(q.directory, arm="R")


def test_native_selection_requires_all_ten_strata_and_explicit_alternate_counts(tmp_path):
    args = dict(training_contract_sha256=CONTRACT, dataset_sha256="a" * 64,
                reference_rows=references(), arm="X", require_drift=False)
    with pytest.raises(ValueError, match="all 10"):
        MemoryQAEvaluationQueue(tmp_path / "partial", **args,
            expected_strata=V75_VALIDATION_STRATA[:-1], expected_counts=COUNTS)
    with pytest.raises(ValueError, match="denominators"):
        MemoryQAEvaluationQueue(tmp_path / "default", **args)
    with pytest.raises(ValueError, match="held-out"):
        MemoryQAEvaluationQueue(tmp_path / "test", **args, expected_counts=COUNTS, split="test")
    q = MemoryQAEvaluationQueue(tmp_path / "registered", **args, expected_counts=COUNTS)
    assert q.profile["policy"]["expected_counts"] == COUNTS
    assert len(q.spec.protocol_sha256) == 64


@pytest.mark.parametrize("field", ["arm", "references", "expected_counts", "disk"])
def test_fixed_profile_cannot_be_changed_in_place(tmp_path, field):
    q = queue(tmp_path / "qa")
    job = publish(q, tmp_path)
    record(q, job)
    if field == "arm": q.arm = "R"
    elif field == "references": q.references[0]["reference"]["answer"] = "wrong"
    elif field == "expected_counts": q.expected_counts["memory"] = 5
    else: (q.directory / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="profile changed"):
        q.best()


def test_generic_job_cannot_change_the_qa_selection_policy(tmp_path):
    q = queue(tmp_path / "qa")
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"checkpoint")
    generic = EvaluationSpec("a" * 64, "b" * 64, "c" * 64, "normal", "strict_macro_diagnostic")
    job = q._queue.publish(path, step=1, training_contract_sha256=CONTRACT, evaluation=generic)
    with pytest.raises(ValueError, match="frozen QA profile"):
        q.pending_jobs()
    with pytest.raises(ValueError, match="frozen QA profile"):
        record(q, job)


def test_summary_is_recomputed_even_if_raw_content_hash_is_replaced(tmp_path):
    q = queue(tmp_path / "qa")
    job = publish(q, tmp_path)
    result = record(q, job)
    identity = result["observation"]["observation_id"]
    binding_path = q.directory / "bindings" / (identity + ".json")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    evidence_path = q.directory / "evidence" / (binding["evidence_sha256"] + ".json")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["summary"]["lenient_macro"] = 0.
    altered_hash = _digest(evidence)
    (q.directory / "evidence" / (altered_hash + ".json")).write_bytes(_canonical(evidence))
    binding["evidence_sha256"] = altered_hash
    binding_path.write_bytes(_canonical(binding))
    with pytest.raises(ValueError, match="recomputed raw"):
        q.best()


def test_drift_gate_still_precedes_qa_benefit_and_survives_reopen(tmp_path):
    q = queue(tmp_path / "qa", drift=True)
    checkpoint = tmp_path / "checkpoint-1.pt"
    identity = hashlib.sha256(b"checkpoint 1").hexdigest()
    p = replace(protocol(.4), checkpoint_sha256=identity)
    job = publish(q, tmp_path, drift_protocol=p)
    refs, values = fixture(p)
    with pytest.raises(ValueError): record(q, job)
    assert not list((q.directory / "evidence").glob("*.json"))
    record(q, job, drift_report=evaluate_drift(p, refs, values))
    assert MemoryQAEvaluationQueue.open(q.directory).best()["step"] == 1


def test_score_worker_produces_test_summary_without_checkpoint_selection(tmp_path):
    reference = tmp_path / "references.json"
    raw = tmp_path / "raw.json"
    counts = tmp_path / "counts.json"
    out = tmp_path / "test-summary.json"
    for path, value in ((reference, references()), (raw, records()), (counts, COUNTS)):
        path.write_text(json.dumps(value), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_qwen38_memory_qa.py"
    subprocess.run([sys.executable, str(script), "score", "--references-json", str(reference),
        "--raw-json", str(raw), "--arm", "X", "--expected-counts-json", str(counts),
        "--out", str(out)], check=True, capture_output=True)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["headline"]["group"] == "memory"
    assert result["summary"]["lenient_macro"] == 1.
    assert not result["selection_uses_this_file"]


def test_publish_worker_requires_generation_time_checkpoint_identity(tmp_path):
    q = queue(tmp_path / "qa")
    job = publish(q, tmp_path)
    raw = tmp_path / "raw.json"
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_qwen38_memory_qa.py"
    command = [sys.executable, str(script), "publish", "--queue", str(q.directory),
               "--job-id", job["job_id"], "--raw-json", str(raw)]
    raw.write_text(json.dumps(records()), encoding="utf-8")
    rejected = subprocess.run(command, capture_output=True)
    assert rejected.returncode != 0 and b"generation receipt" in rejected.stderr
    receipt = {"schema": "qwen38_memory_qa_generations_v1", "job_id": job["job_id"],
               "checkpoint_sha256": "f" * 64, "evaluation_sha256": job["evaluation_sha256"],
               "records": records()}
    raw.write_text(json.dumps(receipt), encoding="utf-8")
    rejected = subprocess.run(command, capture_output=True)
    assert rejected.returncode != 0 and b"different checkpoint" in rejected.stderr
    assert q.best() is None
    receipt["checkpoint_sha256"] = job["checkpoint_sha256"]
    raw.write_text(json.dumps(receipt), encoding="utf-8")
    published = subprocess.run(command, check=True, capture_output=True)
    assert json.loads(published.stdout)["metrics"]["lenient_macro"] == 1.
    assert MemoryQAEvaluationQueue.open(q.directory).best()["step"] == 1

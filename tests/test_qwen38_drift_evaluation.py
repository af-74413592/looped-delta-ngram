from dataclasses import replace
import hashlib
import json

import pytest
import torch

from looped_delta_ngram.train.qwen38.drift import DriftReport, evaluate_drift
from looped_delta_ngram.train.qwen38.evaluation import EvaluationQueue, EvaluationSpec
from test_qwen38_drift import CONTRACT, fixture, protocol, snapshot


def spec():
    return EvaluationSpec("5" * 64, "6" * 64, "7" * 64, "normal", "accuracy")


def prepared(tmp_path, *, bound=.4):
    checkpoint = tmp_path / "writer.pt"
    checkpoint.write_bytes(b"first frozen writer checkpoint")
    identity = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    p = replace(protocol(bound), checkpoint_sha256=identity)
    queue = EvaluationQueue(tmp_path / "queue", training_contract_sha256=CONTRACT, require_drift=True)
    job = queue.publish(checkpoint, step=1, training_contract_sha256=CONTRACT,
                        evaluation=spec(), drift_protocol=p)
    references, observations = fixture(p)
    return queue, job, p, references, observations


def record(queue, job, report, score=.5):
    return queue.record_result(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
        evaluation_sha256=job["evaluation_sha256"], metrics={"accuracy": score}, drift_report=report)


def test_required_drift_mode_is_persistent_and_cannot_reopen_ungated(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    with pytest.raises(ValueError, match="immutable"):
        EvaluationQueue(queue.directory, training_contract_sha256=CONTRACT)
    reopened = EvaluationQueue(queue.directory, training_contract_sha256=CONTRACT, require_drift=True)
    assert reopened.require_drift and reopened.pending_jobs() == [job]
    with pytest.raises(AttributeError):
        reopened.require_drift = False
    old = EvaluationQueue(tmp_path / "old", training_contract_sha256=CONTRACT)
    with pytest.raises(ValueError, match="immutable"):
        EvaluationQueue(old.directory, training_contract_sha256=CONTRACT, require_drift=True)


def test_publish_requires_checkpoint_and_training_bound_protocol(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    checkpoint = tmp_path / "writer.pt"
    with pytest.raises(ValueError, match="preregistered"):
        queue.publish(checkpoint, step=2, training_contract_sha256=CONTRACT, evaluation=spec())
    with pytest.raises(ValueError, match="different checkpoint"):
        queue.publish(checkpoint, step=2, training_contract_sha256=CONTRACT, evaluation=spec(),
                      drift_protocol=replace(p, checkpoint_sha256="9" * 64))
    with pytest.raises(ValueError, match="matching preregistered"):
        queue.publish(checkpoint, step=2, training_contract_sha256=CONTRACT, evaluation=spec(),
                      drift_protocol=replace(p, training_contract_sha256="9" * 64))
    assert queue.pending_jobs() == [job]


def test_invalid_drift_cannot_publish_metrics_or_become_selection_candidate(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    with pytest.raises(ValueError, match="different"):
        record(queue, job, None, 1.)
    observations[("later", "code")] = snapshot(p, "code",
        values={l.name: torch.full((1, l.width), 2., dtype=torch.float64) for l in p.locations})
    report = evaluate_drift(p, refs, observations)
    assert not report.accepted
    with pytest.raises(ValueError, match="fails"):
        record(queue, job, report, 1.)
    assert queue.best(spec()) is None
    assert not list((queue.directory / "results").glob("*.json"))
    assert not list((queue.directory / "drift_reports").glob("*.json"))


def test_gate_checks_required_coverage_and_recomputes_ratio_not_passed_flag(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    report = evaluate_drift(p, refs, observations)
    with pytest.raises(ValueError, match="complete"):
        record(queue, job, replace(report, measurements=report.measurements[:-1]))
    bad_measurement = replace(report.measurements[0], scaled_difference_energy=1.)
    bad = replace(report, measurements=(bad_measurement,) + report.measurements[1:])
    assert not bad.accepted  # Stored ratio says zero but energies disagree.
    with pytest.raises(ValueError, match="complete"):
        record(queue, job, bad)
    payload = bad.state_dict()
    payload["accepted"] = True
    with pytest.raises(ValueError, match="stored drift acceptance"):
        DriftReport.from_state_dict(payload)
    assert not list((queue.directory / "results").glob("*.json"))


def test_gate_precedes_even_inspection_of_supplied_benefit_metrics(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    class NotYetEligible(dict):
        def __contains__(self, key):
            raise AssertionError("benefit metrics inspected before drift accepted")
    with pytest.raises(ValueError, match="different"):
        queue.record_result(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
            evaluation_sha256=job["evaluation_sha256"], metrics=NotYetEligible(), drift_report=None)


def test_valid_drift_evidence_survives_restart_and_numeric_repeat_keeps_first_selection(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    report = evaluate_drift(p, refs, observations)
    first = record(queue, job, report, .5)
    second = record(queue, job, report, .9)
    assert first["observation"]["selection_baseline"]
    assert not second["observation"]["selection_baseline"]
    report_path = queue.directory / "drift_reports" / (first["drift_report_sha256"] + ".json")
    assert DriftReport.from_state_dict(json.loads(report_path.read_text())) == report
    restarted = EvaluationQueue(queue.directory, training_contract_sha256=CONTRACT, require_drift=True)
    assert restarted.best(spec())["metrics"]["accuracy"] == .5
    assert len(restarted.observations(job["job_id"])) == 2
    assert not restarted.pending_jobs()


def test_new_checkpoint_must_keep_same_preregistered_policy(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    record(queue, job, evaluate_drift(p, refs, observations), .5)
    later = tmp_path / "later.pt"
    later.write_bytes(b"second frozen writer checkpoint")
    identity = hashlib.sha256(later.read_bytes()).hexdigest()
    q = replace(p, checkpoint_sha256=identity,
                cohorts=tuple(replace(c, reference_state_sha256="8" * 64 if c.kind != "small_task" else "9" * 64)
                              for c in p.cohorts))
    assert q.sha256 != p.sha256 and q.policy_sha256 == p.policy_sha256
    next_job = queue.publish(later, step=2, training_contract_sha256=CONTRACT,
                            evaluation=spec(), drift_protocol=q)
    next_refs, next_observations = fixture(q)
    record(queue, next_job, evaluate_drift(q, next_refs, next_observations), .7)
    assert queue.best(spec())["step"] == 2
    loosened = replace(q, bounds=tuple(replace(b, upper_bound=2.) for b in q.bounds))
    with pytest.raises(ValueError, match="immutable"):
        queue.publish(later, step=3, training_contract_sha256=CONTRACT,
                      evaluation=spec(), drift_protocol=loosened)


@pytest.mark.parametrize("artifact", ["report", "protocol", "policy"])
def test_best_revalidates_saved_drift_artifacts(artifact, tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    result = record(queue, job, evaluate_drift(p, refs, observations))
    if artifact == "report":
        path = queue.directory / "drift_reports" / (result["drift_report_sha256"] + ".json")
        saved = json.loads(path.read_text())
        saved["measurements"][0]["relative_rms"] = .99
    elif artifact == "protocol":
        path = queue.directory / "drift_protocols" / (p.sha256 + ".json")
        saved = json.loads(path.read_text())
        saved["bounds"][0]["upper_bound"] = 100.
    else:
        path = queue.directory / "drift_policy.json"
        saved = json.loads(path.read_text())
        saved["bounds"][0]["upper_bound"] = 100.
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError):
        queue.best(spec())


def test_ungated_legacy_api_does_not_silently_ignore_supplied_drift(tmp_path):
    queue, job, p, refs, observations = prepared(tmp_path)
    old = EvaluationQueue(tmp_path / "legacy", training_contract_sha256=CONTRACT)
    with pytest.raises(ValueError, match="require_drift"):
        old.publish(tmp_path / "writer.pt", step=1, training_contract_sha256=CONTRACT,
                    evaluation=spec(), drift_protocol=p)
    old_job = old.publish(tmp_path / "writer.pt", step=1, training_contract_sha256=CONTRACT,
                          evaluation=spec())
    with pytest.raises(ValueError, match="require_drift"):
        record(old, old_job, evaluate_drift(p, refs, observations))

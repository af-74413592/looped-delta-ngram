from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from threading import Barrier

import pytest

from looped_delta_ngram.train.qwen38.evaluation import EvaluationQueue, EvaluationSpec


def spec(**changes):
    return EvaluationSpec(**({"dataset_sha256": "a" * 64, "evaluator_sha256": "b" * 64,
                             "protocol_sha256": "c" * 64, "condition": "normal",
                             "metric": "qa_macro_f1"} | changes))


def publish(queue, tmp_path, step, evaluation=None):
    source = tmp_path / "latest.pt"
    source.write_bytes(f"saved checkpoint {step}".encode())
    job = queue.publish(source, step=step, training_contract_sha256="d" * 64,
                        evaluation=evaluation or spec())
    return source, job


def result(queue, job, value):
    return queue.record_result(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
                               evaluation_sha256=job["evaluation_sha256"],
                               metrics={"qa_macro_f1": value})


def test_late_result_selects_its_immutable_snapshot_and_survives_restart(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    source, earlier = publish(queue, tmp_path, 10)
    _, later = publish(queue, tmp_path, 20)
    assert [job["step"] for job in queue.pending_jobs()] == [10, 20]
    result(queue, later, .3)
    result(queue, earlier, .7)
    source.write_bytes(b"new live weights at step 30")
    restarted = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
    best = restarted.best(spec())
    assert best["step"] == 10
    assert best["checkpoint_sha256"] == hashlib.sha256(b"saved checkpoint 10").hexdigest()
    assert restarted.verified_checkpoint(earlier["job_id"]).read_bytes() == b"saved checkpoint 10"
    assert restarted.pending_jobs() == []


def test_numeric_reevaluations_are_persisted_and_identical_retries_are_idempotent(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    source, job = publish(queue, tmp_path, 10)
    assert queue.publish(source, step=10, training_contract_sha256="d" * 64,
                         evaluation=spec()) == job
    assert queue.observations(job["job_id"]) == []
    first = result(queue, job, .5)
    baseline_path = queue.directory / "results" / (job["job_id"] + ".json")
    original = baseline_path.read_bytes()
    higher = result(queue, job, .6)
    lower = result(queue, job, .4)
    assert first == result(queue, job, .5)
    assert higher == result(queue, job, .6)
    assert lower == result(queue, job, .4)
    assert first["observation"]["selection_baseline"] is True
    assert first["observation"]["metric_deltas"] == {"qa_macro_f1": 0.}
    assert higher["observation"]["selection_baseline"] is False
    assert higher["observation"]["metric_deltas"]["qa_macro_f1"] == pytest.approx(.1)
    assert lower["observation"]["metric_deltas"]["qa_macro_f1"] == pytest.approx(-.1)
    observed = queue.observations(job["job_id"])
    assert observed[0] == first
    assert len(observed) == 3  # Content-distinct records, not a count of evaluation attempts.
    assert observed[1:] == sorted([higher, lower], key=lambda row: row["observation"]["observation_id"])
    assert len(list((queue.directory / "observations" / job["job_id"]).glob("*.json"))) == 2
    assert baseline_path.read_bytes() == original
    assert queue.pending_jobs() == []
    assert queue.best(spec())["metrics"]["qa_macro_f1"] == .5
    restarted = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
    assert restarted.observations(job["job_id"]) == observed
    assert result(restarted, job, .6) == higher
    assert restarted.best(spec())["metrics"]["qa_macro_f1"] == .5


def test_wrong_identity_and_tampered_checkpoint_are_rejected(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    first = result(queue, job, .5)
    second = result(queue, job, .6)
    for checkpoint, evaluation in (("e" * 64, job["evaluation_sha256"]),
                                   (job["checkpoint_sha256"], "e" * 64)):
        with pytest.raises(ValueError, match="different"):
            queue.record_result(job["job_id"], checkpoint_sha256=checkpoint,
                                evaluation_sha256=evaluation, metrics={"qa_macro_f1": .5})
    assert queue.observations(job["job_id"]) == [first, second]
    queue.verified_checkpoint(job["job_id"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="content"):
        result(queue, job, .5)
    with pytest.raises(ValueError, match="content"):
        queue.observations(job["job_id"])


def test_eval_protocols_are_not_mixed_and_diagnostics_do_not_select(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, normal = publish(queue, tmp_path, 10)
    _, diagnostic = publish(queue, tmp_path, 20, spec(split="diagnostic", condition="zero"))
    _, different = publish(queue, tmp_path, 30, spec(dataset_sha256="f" * 64))
    result(queue, normal, .2)
    result(queue, diagnostic, 1.)
    result(queue, different, .9)
    assert queue.best(spec())["step"] == 10
    with pytest.raises(ValueError, match="diagnostic"):
        queue.best(spec(split="diagnostic"))
    with pytest.raises(ValueError, match="held-out test"):
        spec(split="test")


def test_ties_choose_earlier_snapshot_independent_of_result_arrival(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, earlier = publish(queue, tmp_path, 10)
    _, later = publish(queue, tmp_path, 20)
    result(queue, later, .5)
    result(queue, earlier, .5)
    assert queue.best(spec())["step"] == 10


def test_minimization_and_invalid_metrics(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    minimizing = spec(maximize=False)
    _, job = publish(queue, tmp_path, 10, minimizing)
    with pytest.raises(ValueError, match="missing"):
        queue.record_result(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
                            evaluation_sha256=job["evaluation_sha256"], metrics={"unrelated": 1})
    for value in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite"):
            result(queue, job, value)
    result(queue, job, .2)
    _, later = publish(queue, tmp_path, 20, minimizing)
    result(queue, later, .3)
    result(queue, later, .01)  # A favorable repeat must not displace the first .3.
    assert queue.best(minimizing)["step"] == 10


def test_identity_paths_cannot_escape_queue(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    with pytest.raises(ValueError, match="SHA256"):
        queue.verified_checkpoint("../outside")


def test_resumed_queue_cannot_mix_training_contracts(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    source, job = publish(queue, tmp_path, 10)
    result(queue, job, .99)
    with pytest.raises(ValueError, match="conflicting immutable record"):
        EvaluationQueue(queue.directory, training_contract_sha256="e" * 64)
    with pytest.raises(ValueError, match="training contract"):
        queue.publish(source, step=20, training_contract_sha256="e" * 64, evaluation=spec())
    assert queue.best(spec())["step"] == 10


def test_higher_reevaluation_never_changes_checkpoint_selection(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, earlier = publish(queue, tmp_path, 10)
    _, later = publish(queue, tmp_path, 20)
    result(queue, earlier, .4)
    result(queue, later, .5)
    for score in (.6, .8, 1., .6):
        result(queue, earlier, score)
    assert queue.best(spec())["step"] == 20
    restarted = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
    assert restarted.best(spec())["step"] == 20
    assert len(restarted.observations(earlier["job_id"])) == 4


def test_legacy_v1_baseline_is_kept_without_migration_or_reselection(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    legacy = {"schema": "qwen38_evaluation_result_v1", "job_id": job["job_id"],
              "step": job["step"], "checkpoint_sha256": job["checkpoint_sha256"],
              "evaluation_sha256": job["evaluation_sha256"], "metrics": {"qa_macro_f1": .5}}
    path = queue.directory / "results" / (job["job_id"] + ".json")
    # Simulate a previous version, including noncanonical JSON formatting.
    path.write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    original = path.read_bytes()
    restarted = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
    first, = restarted.observations(job["job_id"])
    assert first == result(restarted, job, .5)
    noisy = result(restarted, job, .9)
    assert noisy["observation"]["baseline_observation_id"] == first["observation"]["observation_id"]
    assert restarted.observations(job["job_id"]) == [first, noisy]
    assert restarted.best(spec())["metrics"] == legacy["metrics"]
    assert path.read_bytes() == original


def test_concurrent_first_publication_elects_one_durable_baseline(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    values = (.2, .4, .6, .2, .4, .6)
    barrier = Barrier(len(values))

    def submit(value):
        worker = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
        barrier.wait(timeout=10)
        return result(worker, job, value)

    with ThreadPoolExecutor(max_workers=len(values)) as workers:
        returned = list(workers.map(submit, values))
    restarted = EvaluationQueue(queue.directory, training_contract_sha256="d" * 64)
    observations = restarted.observations(job["job_id"])
    assert len(observations) == 3
    first = observations[0]
    baseline_id = first["observation"]["observation_id"]
    assert first["observation"]["selection_baseline"] is True
    assert all(row["observation"]["baseline_observation_id"] == baseline_id for row in returned)
    assert {row["metrics"]["qa_macro_f1"] for row in observations} == set(values)
    assert restarted.best(spec())["metrics"] == first["metrics"]
    assert restarted.pending_jobs() == []
    for value, recorded in zip(values, returned):
        assert result(restarted, job, value) == recorded


def test_metric_differences_disclose_added_and_missing_auxiliary_metrics(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)

    def submit(metrics):
        return queue.record_result(job["job_id"], checkpoint_sha256=job["checkpoint_sha256"],
                                   evaluation_sha256=job["evaluation_sha256"], metrics=metrics)

    submit({"qa_macro_f1": .5, "nll": 2.})
    metrics = {"latency_seconds": 3., "qa_macro_f1": .52}
    noisy = submit(metrics)
    assert noisy == submit(dict(reversed(list(metrics.items()))))
    assert noisy["observation"]["metrics_added"] == ["latency_seconds"]
    assert noisy["observation"]["metrics_missing"] == ["nll"]
    assert noisy["observation"]["metric_deltas"] == {"qa_macro_f1": pytest.approx(.02)}
    before = queue.observations(job["job_id"])
    for invalid in ({"qa_macro_f1": .53, "auxiliary": float("nan")}, {"nll": 3.}, None):
        with pytest.raises(ValueError, match="finite|missing"):
            submit(invalid)
    assert queue.observations(job["job_id"]) == before


def test_finite_metrics_with_overflowing_difference_stay_json_auditable(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    result(queue, job, -1e308)
    noisy = result(queue, job, 1e308)
    assert noisy["observation"]["metric_deltas"]["qa_macro_f1"] == "2E+308"
    assert queue.observations(job["job_id"])[1] == noisy
    assert queue.best(spec())["metrics"]["qa_macro_f1"] == -1e308


@pytest.mark.parametrize("corruption", ["identity", "delta", "baseline", "metadata_type", "filename"])
def test_stored_reevaluation_identity_and_delta_are_checked(tmp_path, corruption):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    result(queue, job, .5)
    noisy = result(queue, job, .6)
    path = (queue.directory / "observations" / job["job_id"]
            / (noisy["observation"]["observation_id"] + ".json"))
    if corruption == "identity":
        noisy["checkpoint_sha256"] = "f" * 64
    elif corruption == "delta":
        noisy["observation"]["metric_deltas"]["qa_macro_f1"] = .9
    elif corruption == "baseline":
        noisy["observation"]["baseline_observation_id"] = "f" * 64
    elif corruption == "metadata_type":
        noisy["observation"]["selection_baseline"] = 0  # Equal to False in Python, different record type.
    else:
        path.rename(path.with_name("f" * 64 + ".json"))
    if corruption != "filename":
        path.write_text(json.dumps(noisy), encoding="utf-8")
    with pytest.raises(ValueError, match="identity|content"):
        queue.observations(job["job_id"])
    # Numeric appendices never participate in selection, even if corrupted.
    assert queue.best(spec())["metrics"]["qa_macro_f1"] == .5

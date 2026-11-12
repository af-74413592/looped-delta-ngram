import hashlib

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


def test_retries_are_idempotent_but_conflicting_results_are_rejected(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    source, job = publish(queue, tmp_path, 10)
    assert queue.publish(source, step=10, training_contract_sha256="d" * 64,
                         evaluation=spec()) == job
    assert result(queue, job, .5) == result(queue, job, .5)
    with pytest.raises(ValueError, match="conflicting"):
        result(queue, job, .6)
    assert queue.best(spec())["metrics"]["qa_macro_f1"] == .5


def test_wrong_identity_and_tampered_checkpoint_are_rejected(tmp_path):
    queue = EvaluationQueue(tmp_path / "evaluation", training_contract_sha256="d" * 64)
    _, job = publish(queue, tmp_path, 10)
    for checkpoint, evaluation in (("e" * 64, job["evaluation_sha256"]),
                                   (job["checkpoint_sha256"], "e" * 64)):
        with pytest.raises(ValueError, match="different"):
            queue.record_result(job["job_id"], checkpoint_sha256=checkpoint,
                                evaluation_sha256=evaluation, metrics={"qa_macro_f1": .5})
    queue.verified_checkpoint(job["job_id"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="content"):
        result(queue, job, .5)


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

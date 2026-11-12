"""Immutable checkpoint handoff for a separate evaluator; no worker is launched.

The trainer publishes only fully saved checkpoints. The first valid result for
each job remains its selection baseline. Content-distinct reevaluations are
recorded with metric differences, never used to cherry-pick a higher score.
The queue is local filesystem coordination, not a model/checkpoint serializer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Mapping

from .drift import DriftProtocol, DriftReport, require_accepted


def _canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(value: str) -> None:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("expected a lowercase SHA256 identity")


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _publish_bytes(path: Path, content: bytes, *, first_wins: bool = False) -> bytes:
    """Publish a complete file once and return its durable bytes.

    The default rejects conflicting records. Only selection-baseline election
    uses first_wins: an existing complete file wins regardless of arrival order
    at the caller, and its contents must then be validated by that caller.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            stored = path.read_bytes()
            if not first_wins and stored != content:
                raise ValueError("conflicting immutable record: " + path.name)
            return stored
        return content
    finally:
        temporary.unlink(missing_ok=True)


def _validate_metrics(metrics: Mapping[str, float], selection_metric: str) -> None:
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be named finite numeric values")
    if selection_metric not in metrics:
        raise ValueError("selection metric is missing from evaluation result")
    for name, value in metrics.items():
        try:
            valid = (isinstance(name, str) and type(value) in (float, int)
                     and math.isfinite(value))
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("metrics must be named finite numeric values")


def _metric_delta(observed: float, baseline: float):
    """Observed minus baseline; decimal text preserves finite overflow cases."""
    difference = observed - baseline
    if isinstance(difference, int) or math.isfinite(difference):
        return difference
    # Two finite float metrics can have a difference outside float's range.
    # Keep a signed finite decimal value instead of serializing JSON Infinity.
    with localcontext() as context:
        context.prec = max(len(str(observed)), len(str(baseline))) + 2
        return str(Decimal(str(observed)) - Decimal(str(baseline)))


@dataclass(frozen=True)
class EvaluationSpec:
    dataset_sha256: str
    evaluator_sha256: str
    protocol_sha256: str
    condition: str
    metric: str
    split: str = "validation"
    maximize: bool = True

    def __post_init__(self):
        for name in ("dataset_sha256", "evaluator_sha256", "protocol_sha256"):
            _sha(getattr(self, name))
        if not self.condition or not self.metric:
            raise ValueError("condition and selection metric must be explicit")
        if self.split not in ("validation", "diagnostic"):
            raise ValueError("training handoff excludes held-out test evaluation")
        if type(self.maximize) is not bool:
            raise ValueError("maximize must be boolean")

    @property
    def sha256(self) -> str:
        return _digest(asdict(self))


class EvaluationQueue:
    """Persistent jobs/results bound to checkpoint bytes and evaluation identity.

    Different queues should be used for different training runs. Workers obtain a
    job with pending_jobs(), validate it with verified_checkpoint(), evaluate the
    frozen file, and return record_result(). The first atomically published
    valid result is the immutable selection baseline, including across restarts.
    Later numeric observations are audit records, not selection candidates.

    Identical result payloads are deduplicated. observations() therefore counts
    content-distinct submissions, not independent samples or evaluation attempts.
    A fixed-repetition mean needs a separately declared evaluation protocol;
    this queue does not infer one from resubmissions or implement early stopping.
    """

    def __init__(self, directory: str | Path, *, training_contract_sha256: str,
                 require_drift: bool = False):
        _sha(training_contract_sha256)
        if type(require_drift) is not bool:
            raise ValueError("require_drift must be boolean")
        self.directory = Path(directory).resolve()
        self.training_contract_sha256 = training_contract_sha256
        self._require_drift = require_drift
        for name in ("checkpoints", "jobs", "results", "observations"):
            (self.directory / name).mkdir(parents=True, exist_ok=True)
        contract = {
            "schema": "qwen38_evaluation_queue_v1",
            "training_contract_sha256": training_contract_sha256}
        if require_drift:
            contract.update(schema="qwen38_drift_evaluation_queue_v1", require_drift=True)
            for name in ("drift_protocols", "drift_reports"):
                (self.directory / name).mkdir(parents=True, exist_ok=True)
        _publish_bytes(self.directory / "run.json", _canonical(contract))

    @property
    def require_drift(self) -> bool:
        return self._require_drift

    def publish(self, checkpoint: str | Path, *, step: int,
                training_contract_sha256: str, evaluation: EvaluationSpec,
                drift_protocol: DriftProtocol | None = None) -> dict:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        _sha(training_contract_sha256)
        if training_contract_sha256 != self.training_contract_sha256:
            raise ValueError("checkpoint training contract differs from this queue")
        if self.require_drift:
            if (not isinstance(drift_protocol, DriftProtocol)
                    or drift_protocol.training_contract_sha256 != self.training_contract_sha256):
                raise ValueError("drift-gated jobs require the matching preregistered protocol")
        elif drift_protocol is not None:
            raise ValueError("this queue was not created with require_drift=True")
        source = Path(checkpoint).resolve()
        before = source.stat()
        fd, temporary_name = tempfile.mkstemp(
            prefix=".pending-", dir=self.directory / "checkpoints")
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        try:
            with source.open("rb") as reader, os.fdopen(fd, "wb") as writer:
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    digest.update(block)
                    writer.write(block)
                writer.flush()
                os.fsync(writer.fileno())
            after = source.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino):
                raise ValueError("checkpoint changed during publication")
            checkpoint_sha256 = digest.hexdigest()
            destination = self.directory / "checkpoints" / (checkpoint_sha256 + ".pt")
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if _file_sha(destination) != checkpoint_sha256:
                    raise ValueError("existing checkpoint content is corrupt")
        finally:
            temporary.unlink(missing_ok=True)
        job = {"schema": "qwen38_evaluation_job_v1", "step": step,
               "training_contract_sha256": training_contract_sha256,
               "checkpoint_sha256": checkpoint_sha256,
               "evaluation_sha256": evaluation.sha256,
               "evaluation": asdict(evaluation)}
        if self.require_drift:
            if drift_protocol.checkpoint_sha256 != checkpoint_sha256:
                raise ValueError("drift protocol belongs to a different checkpoint")
            _publish_bytes(self.directory / "drift_policy.json", _canonical(drift_protocol.policy_state_dict()))
            job["drift_protocol_sha256"] = drift_protocol.publish(
                self.directory / "drift_protocols" / (drift_protocol.sha256 + ".json"))
        job["job_id"] = _digest(job)
        _publish_bytes(self.directory / "jobs" / (job["job_id"] + ".json"), _canonical(job))
        return job

    def _job(self, job_id: str) -> dict:
        _sha(job_id)
        job = json.loads((self.directory / "jobs" / (job_id + ".json")).read_text("utf-8"))
        identity = {k: v for k, v in job.items() if k != "job_id"}
        if job.get("job_id") != job_id or _digest(identity) != job_id:
            raise ValueError("job identity mismatch")
        if job.get("training_contract_sha256") != self.training_contract_sha256:
            raise ValueError("job training contract differs from this queue")
        if EvaluationSpec(**job["evaluation"]).sha256 != job["evaluation_sha256"]:
            raise ValueError("evaluation identity mismatch")
        if self.require_drift:
            self._drift_protocol(job)
        elif "drift_protocol_sha256" in job:
            raise ValueError("drift-gated job cannot be consumed by an ungated queue")
        return job

    def _drift_protocol(self, job: dict) -> DriftProtocol:
        identity = job.get("drift_protocol_sha256")
        _sha(identity)
        stored = json.loads((self.directory / "drift_protocols" / (identity + ".json")).read_text("utf-8"))
        protocol = DriftProtocol.from_state_dict(stored, expected_sha256=identity)
        if (protocol.training_contract_sha256 != self.training_contract_sha256
                or protocol.checkpoint_sha256 != job["checkpoint_sha256"]):
            raise ValueError("stored drift protocol does not match the job's checkpoint/contract")
        policy = json.loads((self.directory / "drift_policy.json").read_text("utf-8"))
        if _digest(policy) != protocol.policy_sha256:
            raise ValueError("stored drift protocol changed the run's acceptance policy")
        return protocol

    def _validate_drift(self, job: dict, report: DriftReport) -> None:
        require_accepted(self._drift_protocol(job), report,
                         checkpoint_sha256=job["checkpoint_sha256"])

    def _stored_drift(self, job: dict, identity: str) -> DriftReport:
        _sha(identity)
        stored = json.loads((self.directory / "drift_reports" / (identity + ".json")).read_text("utf-8"))
        if _digest(stored) != identity:
            raise ValueError("stored drift report content changed")
        report = DriftReport.from_state_dict(stored)
        self._validate_drift(job, report)
        return report

    def verified_checkpoint(self, job_id: str) -> Path:
        job = self._job(job_id)
        _sha(job["checkpoint_sha256"])
        checkpoint = self.directory / "checkpoints" / (job["checkpoint_sha256"] + ".pt")
        if _file_sha(checkpoint) != job["checkpoint_sha256"]:
            raise ValueError("checkpoint content does not match the evaluation job")
        return checkpoint

    def pending_jobs(self) -> list[dict]:
        jobs = [self._job(path.stem) for path in (self.directory / "jobs").glob("*.json")
                if not (self.directory / "results" / path.name).exists()]
        return sorted(jobs, key=lambda job: (job["step"], job["job_id"]))

    def _validated_result(self, result: dict, job: dict) -> dict:
        fields = {"schema", "job_id", "step", "checkpoint_sha256", "evaluation_sha256", "metrics"}
        schema = "qwen38_evaluation_result_v1"
        if self.require_drift:
            fields.add("drift_report_sha256")
            schema = "qwen38_drift_evaluation_result_v1"
        if (not isinstance(result, dict) or set(result) != fields
                or result.get("schema") != schema
                or type(result.get("step")) is not int
                or any(result.get(name) != job[name] for name in (
                    "job_id", "step", "checkpoint_sha256", "evaluation_sha256"))):
            raise ValueError("stored result identity mismatch")
        if self.require_drift:
            self._stored_drift(job, result["drift_report_sha256"])
        _validate_metrics(result["metrics"], job["evaluation"]["metric"])
        return result

    @staticmethod
    def _observation(result: dict, baseline: dict) -> dict:
        metrics, reference = result["metrics"], baseline["metrics"]
        identity, baseline_identity = _digest(result), _digest(baseline)
        return {**result, "observation": {
            "schema": "qwen38_evaluation_observation_v1",
            "observation_id": identity,
            "baseline_observation_id": baseline_identity,
            "selection_baseline": identity == baseline_identity,
            "metric_deltas": {name: _metric_delta(metrics[name], reference[name])
                              for name in sorted(metrics.keys() & reference.keys())},
            "metrics_added": sorted(metrics.keys() - reference.keys()),
            "metrics_missing": sorted(reference.keys() - metrics.keys()),
        }}

    def observations(self, job_id: str) -> list[dict]:
        """Return the baseline and content-distinct reevaluations, if any.

        The baseline is persisted in results/<job>.json, including legacy v1
        records; additional observations live in observations/<job>/<digest>.json.
        Ordering is baseline first, then content digest, not completion time.
        Deltas are observed minus baseline regardless of maximize/minimize;
        unavailable auxiliary metrics are listed as added/missing. A difference
        outside finite float range is represented as signed decimal text.
        Counts do not measure independent samples or retry multiplicity.
        """
        job = self._job(job_id)
        self.verified_checkpoint(job_id)
        path = self.directory / "results" / (job_id + ".json")
        if not path.exists():
            return []
        baseline = self._validated_result(json.loads(path.read_text("utf-8")), job)
        records = [self._observation(baseline, baseline)]
        for path in sorted((self.directory / "observations" / job_id).glob("*.json")):
            _sha(path.stem)
            stored = json.loads(path.read_text("utf-8"))
            if not isinstance(stored, dict):
                raise ValueError("stored observation identity or content mismatch")
            result = self._validated_result(
                {key: value for key, value in stored.items() if key != "observation"}, job)
            expected = self._observation(result, baseline)
            if (_canonical(stored) != _canonical(expected)
                    or path.stem != expected["observation"]["observation_id"]
                    or expected["observation"]["selection_baseline"]):
                raise ValueError("stored observation identity or content mismatch")
            records.append(expected)
        return records

    def record_result(self, job_id: str, *, checkpoint_sha256: str,
                      evaluation_sha256: str, metrics: Mapping[str, float],
                      drift_report: DriftReport | None = None) -> dict:
        """Persist a result and return it with observation audit metadata.

        First valid publication wins the selection baseline. Different metrics
        for the same verified identity append an immutable observation; canonical
        identical payloads are idempotent, including after restart. Original
        result fields are retained in the return value, with an added observation
        field. Neither a higher reevaluation nor repeated submission changes
        best(). No evaluation-attempt count or sample mean is inferred.
        """
        job = self._job(job_id)
        if (checkpoint_sha256 != job["checkpoint_sha256"]
                or evaluation_sha256 != job["evaluation_sha256"]):
            raise ValueError("result belongs to a different checkpoint or evaluation")
        self.verified_checkpoint(job_id)
        if self.require_drift:
            self._validate_drift(job, drift_report)
        elif drift_report is not None:
            raise ValueError("this queue was not created with require_drift=True")
        _validate_metrics(metrics, job["evaluation"]["metric"])
        result = {"schema": "qwen38_evaluation_result_v1", "job_id": job_id,
                  "step": job["step"], "checkpoint_sha256": checkpoint_sha256,
                  "evaluation_sha256": evaluation_sha256, "metrics": dict(metrics)}
        if self.require_drift:
            stored_report = drift_report.state_dict()
            identity = _digest(stored_report)
            _publish_bytes(self.directory / "drift_reports" / (identity + ".json"), _canonical(stored_report))
            result.update(schema="qwen38_drift_evaluation_result_v1", drift_report_sha256=identity)
        stored = _publish_bytes(self.directory / "results" / (job_id + ".json"),
                                _canonical(result), first_wins=True)
        baseline = self._validated_result(json.loads(stored), job)
        observation = self._observation(result, baseline)
        if not observation["observation"]["selection_baseline"]:
            destination = (self.directory / "observations" / job_id
                           / (observation["observation"]["observation_id"] + ".json"))
            _publish_bytes(destination, _canonical(observation))
        return observation

    def best(self, evaluation: EvaluationSpec) -> dict | None:
        """Select using each job's immutable first result, never a best retry."""
        if evaluation.split != "validation":
            raise ValueError("diagnostic results do not select training checkpoints")
        candidates = []
        for path in (self.directory / "results").glob("*.json"):
            job = self._job(path.stem)
            result = self._validated_result(json.loads(path.read_text("utf-8")), job)
            if result["evaluation_sha256"] != evaluation.sha256:
                continue
            score = result["metrics"][evaluation.metric]
            if type(score) not in (float, int) or not math.isfinite(score):
                raise ValueError("stored selection metric is not finite")
            candidates.append(((-score if evaluation.maximize else score),
                               job["step"], job["job_id"], result))
        if not candidates:
            return None
        result = min(candidates, key=lambda candidate: candidate[:3])[3]
        return {**result, "checkpoint": str(self.verified_checkpoint(result["job_id"]))}

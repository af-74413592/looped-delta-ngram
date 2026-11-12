"""Immutable checkpoint handoff for a separate evaluator; no worker is launched.

The trainer publishes only fully saved checkpoints. A result always selects the
checkpoint it actually evaluated, even when newer training steps have finished.
The queue is local filesystem coordination, not a model/checkpoint serializer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Mapping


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


def _publish_bytes(path: Path, content: bytes) -> None:
    """Publish a complete file exactly once; identical retries are idempotent."""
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
            if path.read_bytes() != content:
                raise ValueError("conflicting immutable record: " + path.name)
    finally:
        temporary.unlink(missing_ok=True)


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
    frozen file, and return record_result(). There is no automatic stopping rule.
    """

    def __init__(self, directory: str | Path, *, training_contract_sha256: str):
        _sha(training_contract_sha256)
        self.directory = Path(directory).resolve()
        self.training_contract_sha256 = training_contract_sha256
        for name in ("checkpoints", "jobs", "results"):
            (self.directory / name).mkdir(parents=True, exist_ok=True)
        _publish_bytes(self.directory / "run.json", _canonical({
            "schema": "qwen38_evaluation_queue_v1",
            "training_contract_sha256": training_contract_sha256}))

    def publish(self, checkpoint: str | Path, *, step: int,
                training_contract_sha256: str, evaluation: EvaluationSpec) -> dict:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        _sha(training_contract_sha256)
        if training_contract_sha256 != self.training_contract_sha256:
            raise ValueError("checkpoint training contract differs from this queue")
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
        return job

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

    def record_result(self, job_id: str, *, checkpoint_sha256: str,
                      evaluation_sha256: str, metrics: Mapping[str, float]) -> dict:
        job = self._job(job_id)
        if (checkpoint_sha256 != job["checkpoint_sha256"]
                or evaluation_sha256 != job["evaluation_sha256"]):
            raise ValueError("result belongs to a different checkpoint or evaluation")
        self.verified_checkpoint(job_id)
        if job["evaluation"]["metric"] not in metrics:
            raise ValueError("selection metric is missing from evaluation result")
        if any(not isinstance(name, str) or type(value) not in (float, int)
               or not math.isfinite(value) for name, value in metrics.items()):
            raise ValueError("metrics must be named finite numeric values")
        result = {"schema": "qwen38_evaluation_result_v1", "job_id": job_id,
                  "step": job["step"], "checkpoint_sha256": checkpoint_sha256,
                  "evaluation_sha256": evaluation_sha256, "metrics": dict(metrics)}
        _publish_bytes(self.directory / "results" / (job_id + ".json"), _canonical(result))
        return result

    def best(self, evaluation: EvaluationSpec) -> dict | None:
        """Select the evaluated snapshot, never the current training weights."""
        if evaluation.split != "validation":
            raise ValueError("diagnostic results do not select training checkpoints")
        candidates = []
        for path in (self.directory / "results").glob("*.json"):
            result = json.loads(path.read_text("utf-8"))
            job = self._job(path.stem)
            if (result.get("job_id") != job["job_id"]
                    or result.get("step") != job["step"]
                    or result.get("checkpoint_sha256") != job["checkpoint_sha256"]
                    or result.get("evaluation_sha256") != job["evaluation_sha256"]):
                raise ValueError("stored result identity mismatch")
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

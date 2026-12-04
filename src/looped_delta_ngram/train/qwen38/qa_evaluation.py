"""Memory-QA postprocessing for frozen native checkpoints.

This consumes actual completed generation records; it does not load a model
or claim a native generation runtime. The generic queue remains available for
other tasks. This profile always selects equal-stratum lenient macro and stores
raw evidence so neither supplied aggregate metrics nor formatted strict scores
can silently determine the main checkpoint selection.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from ...memory_qa_scoring import (
    V75_VALIDATION_COUNTS, V75_VALIDATION_STRATA, policy_contract,
    summarize_outputs,
)
from .evaluation import EvaluationQueue, EvaluationSpec, _canonical, _digest, _publish_bytes, _sha


SELECTION_METRIC = "lenient_macro"


def _json_copy(value):
    return json.loads(_canonical(value))


def _metrics(summary):
    result = {SELECTION_METRIC: summary["lenient_macro"],
              "strict_macro_diagnostic": summary["strict_macro"]}
    for name, group in summary["groups"].items():
        for mode in ("strict", "lenient"):
            for field in ("correct", "total", "rate"):
                result[f"{name}_{mode}_{field}"] = group[mode][field]
    return result


def score_memory_qa(records, *, reference_rows, arm, expected_strata=None,
                    expected_counts=None):
    """Score one complete validation/test cohort against frozen references.

    Prediction dictionaries must contain their id/stratum/reference and raw
    generation{text, completed}; reference data are checked, never trusted as
    evaluator output. This function has no checkpoint selection side effect.
    """
    references = _json_copy(reference_rows)
    if not isinstance(references, list) or not references:
        raise ValueError("a nonempty frozen reference cohort is required")
    by_id = {}
    for row in references:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not row["id"] or row["id"] in by_id
                or not isinstance(row.get("reference"), dict) or not row.get("stratum")
                or "generation" in row):
            raise ValueError("reference cohort needs unique IDs, strata and references only")
        by_id[row["id"]] = row
    if not isinstance(records, (list, tuple)) or len(records) != len(references):
        raise ValueError("complete per-question raw records are required")
    normalized, seen = [], set()
    for row in records:
        if not isinstance(row, dict) or row.get("id") not in by_id or row["id"] in seen:
            raise ValueError("raw question IDs must match the frozen cohort exactly once")
        expected = by_id[row["id"]]
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError("raw question reference/stratum differs from the frozen cohort")
        if row.get("readout_arm", arm) != arm:
            raise ValueError("raw record belongs to a different readout arm")
        generation = row.get("generation")
        if (not isinstance(generation, dict) or not isinstance(generation.get("text"), str)
                or type(generation.get("completed")) is not bool):
            raise ValueError("raw generation text and explicit boolean completion are required")
        normalized.append({**expected, "generation": _json_copy(generation)})
        seen.add(row["id"])
    normalized.sort(key=lambda row: row["id"])
    summary = summarize_outputs(normalized, arm=arm, full_plan=True,
        expected_strata=V75_VALIDATION_STRATA if expected_strata is None else expected_strata,
        expected_counts=V75_VALIDATION_COUNTS if expected_counts is None else expected_counts)
    if (summary["selection_metric"] != SELECTION_METRIC
            or summary["lenient_macro"] is None or summary["strict_macro"] is None):
        raise ValueError("complete equal-stratum QA macro is required")
    return normalized, summary


class MemoryQAEvaluationQueue:
    """Separate, evidence-backed QA profile over the immutable generic queue.

    Drift acceptance remains mandatory by default. A dedicated new directory
    and policy/evaluator hashes prevent mixing old strict selection results.
    The actual native launcher must publish frozen checkpoint bytes and produce
    generation records; this postprocessor never launches training/generation.
    """

    def __init__(self, directory, *, training_contract_sha256, dataset_sha256,
                 reference_rows, arm, expected_strata=None, expected_counts=None,
                 condition="normal", split="validation", require_drift=True):
        _sha(training_contract_sha256)
        if type(require_drift) is not bool:
            raise ValueError("require_drift must be boolean")
        self.directory = Path(directory).resolve()
        self.references = _json_copy(reference_rows)
        self.arm = arm
        registered = V75_VALIDATION_STRATA if expected_strata is None else expected_strata
        if (not isinstance(registered, (list, tuple))
                or len(registered) != len(V75_VALIDATION_STRATA)
                or any(name not in V75_VALIDATION_STRATA for name in registered)
                or len(set(registered)) != len(V75_VALIDATION_STRATA)):
            raise ValueError("native QA selection requires all 10 registered validation strata")
        self.expected_strata = list(V75_VALIDATION_STRATA)
        self.expected_counts = _json_copy(V75_VALIDATION_COUNTS if expected_counts is None else expected_counts)
        # Validate only cohort shape here; these placeholders are never saved
        # as evaluation observations or confused with real model generations.
        placeholders = [{**row, "generation": {"text": "", "completed": False}}
                        for row in self.references]
        self._score(placeholders)
        policy = {"schema": "qwen38_memory_qa_policy_v1", "shared_scoring": policy_contract(),
                  "selection_metric": SELECTION_METRIC, "strict_role": "diagnostic_only",
                  "headline": "memory", "arm": arm,
                  "references_sha256": _digest(self.references),
                  "expected_strata": self.expected_strata, "expected_counts": self.expected_counts}
        evaluator = _digest({"postprocessor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                             "shared_scoring": policy["shared_scoring"]})
        self.spec = EvaluationSpec(dataset_sha256, evaluator, _digest(policy),
                                   condition, SELECTION_METRIC, split=split, maximize=True)
        self.profile = {"schema": "qwen38_memory_qa_queue_v1",
            "training_contract_sha256": training_contract_sha256,
            "require_drift": require_drift, "evaluation": asdict(self.spec),
            "policy": policy, "reference_rows": self.references}
        self._profile_bytes = _canonical(self.profile)
        _publish_bytes(self.directory / "run.json", self._profile_bytes)
        self._queue = EvaluationQueue(self.directory / "handoff",
            training_contract_sha256=training_contract_sha256, require_drift=require_drift)

    @classmethod
    def open(cls, directory):
        profile = json.loads((Path(directory) / "run.json").read_text(encoding="utf-8"))
        if profile.get("schema") != "qwen38_memory_qa_queue_v1":
            raise ValueError("not a memory-QA queue; create a separate new profile directory")
        policy, evaluation = profile["policy"], profile["evaluation"]
        return cls(directory, training_contract_sha256=profile["training_contract_sha256"],
            dataset_sha256=evaluation["dataset_sha256"], reference_rows=profile["reference_rows"],
            arm=policy["arm"], expected_strata=policy["expected_strata"],
            expected_counts=policy["expected_counts"], condition=evaluation["condition"],
            split=evaluation["split"], require_drift=profile["require_drift"])

    def _score(self, records):
        return score_memory_qa(records, reference_rows=self.references, arm=self.arm,
            expected_strata=self.expected_strata, expected_counts=self.expected_counts)

    def _validate_profile(self):
        profile = json.loads(self._profile_bytes)
        policy = profile["policy"]
        if (self._profile_bytes != (self.directory / "run.json").read_bytes()
                or self._profile_bytes != _canonical(self.profile)
                or self.references != profile["reference_rows"]
                or self.arm != policy["arm"]
                or self.expected_strata != policy["expected_strata"]
                or self.expected_counts != policy["expected_counts"]
                or asdict(self.spec) != profile["evaluation"]):
            raise ValueError("frozen QA profile changed; create a separate queue")

    def _job(self, job_id):
        self._validate_profile()
        job = self._queue._job(job_id)
        if job["evaluation_sha256"] != self.spec.sha256:
            raise ValueError("job evaluation differs from the frozen QA profile")
        return job

    def publish(self, checkpoint, *, step, training_contract_sha256, drift_protocol=None):
        self._validate_profile()
        return self._queue.publish(checkpoint, step=step,
            training_contract_sha256=training_contract_sha256,
            evaluation=self.spec, drift_protocol=drift_protocol)

    def pending_jobs(self):
        self._validate_profile()
        return [self._job(job["job_id"]) for job in self._queue.pending_jobs()]

    def verified_checkpoint(self, job_id):
        self._job(job_id)
        return self._queue.verified_checkpoint(job_id)

    def record_generations(self, job_id, *, checkpoint_sha256, evaluation_sha256,
                           records, drift_report=None):
        job = self._job(job_id)
        if (checkpoint_sha256 != job["checkpoint_sha256"]
                or evaluation_sha256 != job["evaluation_sha256"]):
            raise ValueError("generation evidence belongs to a different checkpoint or evaluation")
        self.verified_checkpoint(job_id)
        if self._queue.require_drift:
            self._queue._validate_drift(job, drift_report)
        elif drift_report is not None:
            raise ValueError("this QA queue was not created with require_drift=True")
        raw, summary = self._score(records)
        metrics = _metrics(summary)
        result = {"schema": "qwen38_evaluation_result_v1", "job_id": job_id,
            "step": job["step"], "checkpoint_sha256": checkpoint_sha256,
            "evaluation_sha256": evaluation_sha256, "metrics": metrics}
        if self._queue.require_drift:
            result.update(schema="qwen38_drift_evaluation_result_v1",
                          drift_report_sha256=_digest(drift_report.state_dict()))
        evidence = {"schema": "qwen38_memory_qa_evidence_v1", "job_id": job_id,
            "checkpoint_sha256": checkpoint_sha256, "evaluation_sha256": evaluation_sha256,
            "records": raw, "summary": summary, "metrics": metrics}
        evidence_id, result_id = _digest(evidence), _digest(result)
        _publish_bytes(self.directory / "evidence" / (evidence_id + ".json"), _canonical(evidence))
        binding = {"result_sha256": result_id, "evidence_sha256": evidence_id}
        _publish_bytes(self.directory / "bindings" / (result_id + ".json"),
                       _canonical(binding), first_wins=True)
        observation = self._queue.record_result(job_id, checkpoint_sha256=checkpoint_sha256,
            evaluation_sha256=evaluation_sha256, metrics=metrics, drift_report=drift_report)
        self._verified_evidence(observation)
        return observation

    def _verified_evidence(self, result):
        payload = {key: value for key, value in result.items() if key not in ("observation", "checkpoint")}
        identity = _digest(payload)
        binding = json.loads((self.directory / "bindings" / (identity + ".json")).read_text("utf-8"))
        if set(binding) != {"result_sha256", "evidence_sha256"} or binding["result_sha256"] != identity:
            raise ValueError("QA result evidence binding changed")
        _sha(binding["evidence_sha256"])
        evidence = json.loads((self.directory / "evidence" / (binding["evidence_sha256"] + ".json")).read_text("utf-8"))
        if (_digest(evidence) != binding["evidence_sha256"] or evidence.get("schema") != "qwen38_memory_qa_evidence_v1"
                or any(evidence.get(key) != result[key] for key in ("job_id", "checkpoint_sha256", "evaluation_sha256"))):
            raise ValueError("QA raw evidence content or checkpoint identity changed")
        _, summary = self._score(evidence["records"])
        if summary != evidence["summary"] or _metrics(summary) != result["metrics"] or evidence["metrics"] != result["metrics"]:
            raise ValueError("QA result metrics do not match recomputed raw generations")
        return evidence

    def observations(self, job_id):
        self._job(job_id)
        observations = self._queue.observations(job_id)
        for result in observations:
            self._verified_evidence(result)
        return observations

    def best(self):
        # Validate all candidates, not only a winner whose score could have
        # changed after publication, before allowing the generic queue to rank.
        self._validate_profile()
        for path in (self._queue.directory / "results").glob("*.json"):
            self.observations(path.stem)
        selected = self._queue.best(self.spec)
        if selected is None:
            return None
        evidence = self._verified_evidence(selected)
        return {**selected, "summary": evidence["summary"],
                "evidence_sha256": _digest(evidence)}

"""Score saved native QA generations or publish them to a QA checkpoint queue.

No model is loaded and no training process is contacted. Completion metadata
must come from the generator's normal-EOS outcome, not answer correctness.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looped_delta_ngram.train.qwen38.qa_evaluation import MemoryQAEvaluationQueue, score_memory_qa
from looped_delta_ngram.train.qwen38.drift import DriftReport
from looped_delta_ngram.train.qwen38.evaluation import _canonical, _publish_bytes


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    score = sub.add_parser("score", help="postprocess a full validation/test cohort")
    score.add_argument("--references-json", required=True)
    score.add_argument("--raw-json", required=True)
    score.add_argument("--arm", choices=("R", "X"), required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--expected-strata-json")
    score.add_argument("--expected-counts-json")
    publish = sub.add_parser("publish", help="publish verified per-question generations")
    publish.add_argument("--queue", required=True)
    publish.add_argument("--job-id", required=True)
    publish.add_argument("--raw-json", required=True, help=(
        "generator receipt: schema=qwen38_memory_qa_generations_v1, job_id, "
        "checkpoint_sha256, evaluation_sha256, and records; identities must be "
        "recorded by the generation worker"))
    publish.add_argument("--drift-report-json")
    args = parser.parse_args()
    records = read(args.raw_json)
    if args.action == "score":
        raw, summary = score_memory_qa(records, reference_rows=read(args.references_json), arm=args.arm,
            expected_strata=read(args.expected_strata_json) if args.expected_strata_json else None,
            expected_counts=read(args.expected_counts_json) if args.expected_counts_json else None)
        result = {"schema": "qwen38_memory_qa_postprocessing_v1", "records": raw, "summary": summary,
                  "selection_uses_this_file": False}
        _publish_bytes(Path(args.out), _canonical(result))
        print(json.dumps(summary, ensure_ascii=False))
    else:
        queue = MemoryQAEvaluationQueue.open(args.queue)
        if (not isinstance(records, dict)
                or records.get("schema") != "qwen38_memory_qa_generations_v1"
                or records.get("job_id") != args.job_id
                or not isinstance(records.get("records"), list)):
            raise ValueError("publish requires a raw generation receipt bound to this job")
        report = DriftReport.from_state_dict(read(args.drift_report_json)) if args.drift_report_json else None
        result = queue.record_generations(args.job_id,
            checkpoint_sha256=records.get("checkpoint_sha256"),
            evaluation_sha256=records.get("evaluation_sha256"),
            records=records["records"], drift_report=report)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

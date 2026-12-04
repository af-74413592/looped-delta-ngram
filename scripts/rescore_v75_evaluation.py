"""Read-only V7.5 rescoring and auditable post-hoc validation selection.

Never writes inside the training run or replaces its original selection/best.
The separate test executor consumes only a finalized sidecar from this tool.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v75_posthoc_memory_qa_selection_v1"


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scoring():
    path = ROOT / "src/looped_delta_ngram/memory_qa_scoring.py"
    spec = importlib.util.spec_from_file_location("_v75_shared_memory_qa_scoring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def contained(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("artifact path must be a nonempty POSIX relative path")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("artifact escapes the run directory")
    return path


def load_outputs(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def check_declaration(value):
    if (value.get("schema") != "v75_posthoc_selection_amendment_v1"
            or value.get("declared_after_validation_review") is not True
            or value.get("selection_uses_test") is not False
            or not isinstance(value.get("declared_at"), str)
            or not value["declared_at"].strip()
            or not isinstance(value.get("rationale"), str) or not value["rationale"].strip()):
        raise ValueError("explicit post-validation-review amendment and no-test-selection declaration required")
    try:
        declared_at = datetime.fromisoformat(value["declared_at"].replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("declaration timestamp must be ISO 8601 with a timezone") from error
    if declared_at.utcoffset() is None:
        raise ValueError("declaration timestamp must be ISO 8601 with a timezone")


def check_validation_plan(plan, plan_path, contract, scorer):
    content = {key: value for key, value in plan.items() if key != "plan_sha256"}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    if (plan.get("plan_sha256") != digest
            or contract.get("validation", {}).get("plan_sha256") != digest
            or contract.get("frozen_input_files", {}).get("validation_plan", {}).get("sha256") != file_sha(plan_path)):
        raise ValueError("validation plan differs from its frozen digest or training contract")
    if set(plan.get("strata", [])) != set(scorer.V75_VALIDATION_STRATA):
        raise ValueError("V7.5 selection requires the ten frozen validation strata")


def choose(history, metric):
    candidates = [row for row in history if row["eligible"] and row["full_plan"]]
    if not candidates:
        return None
    # The frozen rule updates only on strict improvement: equal scores retain
    # the earliest eligible checkpoint, independently of file enumeration.
    winner = min(candidates, key=lambda row: (-row[metric], row["step"]))
    return {key: winner[key] for key in ("step", "writer_sha256", "summary_file", "summary_sha256") } | {
        "metric": metric, "score": winner[metric], "checkpoint": f"step_{winner['step']:06d}.pt"}


def rescore_run(run, plan_path, declaration_path, *, final=False):
    run = Path(run).resolve()
    plan, declaration = read_json(plan_path), read_json(declaration_path)
    check_declaration(declaration)
    if plan.get("split") != "val":
        raise ValueError("held-out test outputs may not select a checkpoint")
    scorer = scoring()
    config, contract = read_json(run / "config.json"), read_json(run / "method_contract.json")
    check_validation_plan(plan, plan_path, contract, scorer)
    arm = config.get("readout_arm")
    if arm not in ("R", "X") or contract.get("readout_arm") != arm:
        raise ValueError("run arm differs from its method contract")
    if file_sha(run / "config.json") != contract.get("config_sha256"):
        raise ValueError("run config differs from frozen contract")
    ledger = read_json(run / "selection.json")
    if ledger.get("readout_arm", arm) != arm or not isinstance(ledger.get("history"), list):
        raise ValueError("selection ledger arm/history differs")
    if final:
        completed = read_json(run / "summary.json")
        if (completed.get("status") != "complete" or completed.get("validation_selection") != ledger):
            raise ValueError("final sidecar requires a completed run and final immutable selection ledger")
    history, seen = [], set()
    for entry in ledger["history"]:
        step = entry["step"]
        if type(step) is not int or step < 0 or step in seen or (history and step <= history[-1]["step"]):
            raise ValueError("validation steps must uniquely increase")
        seen.add(step)
        summary_path = contained(run, entry["summary_file"])
        if file_sha(summary_path) != entry["summary_sha256"]:
            raise ValueError("validation summary differs from frozen selection ledger")
        original = read_json(summary_path)
        if (original.get("status") != "complete" or original.get("split") != "val"
                or original.get("readout_arm") != arm
                or original.get("writer_sha256") != entry["writer_sha256"]
                or original.get("plan_sha256") != plan.get("plan_sha256")
                or entry.get("plan_sha256") != plan.get("plan_sha256")
                or original.get("full_plan") != entry.get("full_plan")
                or type(entry.get("full_plan")) is not bool
                or type(entry.get("eligible")) is not bool):
            raise ValueError("validation evidence identity/full-plan status differs")
        raw_path = contained(summary_path.parent, original["outputs_file"])
        if file_sha(raw_path) != original["outputs_sha256"]:
            raise ValueError("raw generation bytes differ from the saved validation summary")
        old_score = entry["macro_selection_accuracy"]
        if (type(old_score) not in (float, int) or not math.isfinite(old_score) or not 0 <= old_score <= 1
                or old_score != original["macro_selection_accuracy"]):
            raise ValueError("old selection metric differs from original summary")
        rows = load_outputs(raw_path)
        summary = scorer.summarize_outputs(rows, arm=arm, plan=plan,
            full_plan=entry["full_plan"], expected_strata=scorer.V75_VALIDATION_STRATA,
            expected_counts=scorer.V75_VALIDATION_COUNTS if entry["full_plan"] else None)
        if entry["eligible"] and not entry["full_plan"]:
            raise ValueError("eligible checkpoints require the whole validation plan")
        history.append({"step": step, "eligible": entry["eligible"], "full_plan": entry["full_plan"],
            "writer_sha256": entry["writer_sha256"], "summary_file": entry["summary_file"],
            "summary_sha256": entry["summary_sha256"], "outputs_sha256": file_sha(raw_path),
            "original_selection_macro": old_score, "strict_macro": summary["strict_macro"],
            "lenient_macro": summary["lenient_macro"], "summary": summary})
    original = choose(history, "original_selection_macro")
    chosen = choose(history, "lenient_macro")
    if original and (original["step"] != ledger.get("best_step")
                     or original["score"] != ledger.get("best_score")
                     or original["writer_sha256"] != ledger.get("best_writer_sha256")):
        raise ValueError("original-rule counterfactual failed to reproduce frozen best selection")
    if original is None and any(ledger.get(key) is not None for key in ("best_step", "best_score", "best_writer_sha256")):
        raise ValueError("frozen best selection has no eligible validation evidence")
    if final and chosen is None:
        raise ValueError("final sidecar requires an eligible full-plan checkpoint")
    jobs = []
    for label, selected in (("lenient_macro", chosen), ("original_rule", original)):
        if selected is None:
            continue
        existing = next((job for job in jobs if job["step"] == selected["step"]), None)
        if existing:
            existing["selected_by"].append(label)
        else:
            jobs.append({"step": selected["step"], "checkpoint": selected["checkpoint"],
                "writer_sha256": selected["writer_sha256"], "selected_by": [label],
                "condition": "normal", "split": "test", "selection_uses_test": False,
                "status": "ready_for_checkpoint_verification" if final else "await_final_validation_selection"})
    return {"schema": SCHEMA, "status": "final" if final else "interim", "readout_arm": arm,
        "run": str(run), "config_sha256": file_sha(run / "config.json"),
        "method_contract_sha256": file_sha(run / "method_contract.json"),
        "original_selection_sha256": file_sha(run / "selection.json"),
        "validation_plan_sha256": plan["plan_sha256"], "validation_plan_file_sha256": file_sha(plan_path),
        "declaration": declaration, "declaration_sha256": file_sha(declaration_path),
        "scoring_policy": scorer.policy_contract(), "scoring_policy_sha256": scorer.policy_sha256(),
        "selection_metric": "lenient_macro", "tie_break": "earliest eligible full-plan step",
        "original_rule_note": "Exact frozen macro_selection_accuracy, including any historical Hotpot official-EM exception; strict_macro is also reported separately.",
        "history": history, "original_rule_selected": original, "lenient_selected": chosen,
        "selections_differ": bool(original and chosen and original["step"] != chosen["step"]),
        "required_test_jobs": jobs, "selection_uses_test": False,
        "training_files_modified": False}


def immutable_output(path, value):
    path = Path(path)
    content = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("refusing to overwrite a different post-hoc artifact")
        return
    with path.open("xb") as stream:
        stream.write(content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args(argv)
    if args.out.resolve().is_relative_to(args.run.resolve()):
        raise ValueError("sidecars must be outside the unchanged training run")
    result = rescore_run(args.run, args.plan, args.declaration, final=args.final)
    immutable_output(args.out / "selection.json", result)
    immutable_output(args.out / "required_test_jobs.json", {"selection_sha256": file_sha(args.out / "selection.json"),
        "status": result["status"], "jobs": result["required_test_jobs"]})
    print(json.dumps({key: result[key] for key in ("status", "readout_arm", "original_rule_selected",
        "lenient_selected", "selections_differ")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

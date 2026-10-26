"""Read-only v2 rollout diagnostic; never changes the training protocol.

A is the stored free-facts/free-QA evaluation. B teacher-forces only the fact
reply derived from the actual fact input, then generates both QA replies freely.
The reference stops the original teacher-forced episode before its first QA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from looped_delta_ngram.model.pilot import Pilot
from looped_delta_ngram.eval.scoring import score
from looped_delta_ngram.train.checkpoint import load_checkpoint, load_addons_strict, package_source_hashes
from looped_delta_ngram.diagnostics.common import resolve_saved_asset


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_memory(state):
    rows = sorted(state.delta)
    values = (torch.stack([state.delta[row].detach().float().cpu() for row in rows])
              if rows else torch.empty((0, 0)))
    metadata = {"owner": state.owner, "rows": rows,
                "counts": [state.counts.get(row, 0) for row in rows],
                "commits": dict(state.commits), "events": dict(state.events)}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    digest.update(values.contiguous().numpy().tobytes())
    betas = {}
    for stage, chunks in state.beta_values.items():
        betas[stage] = (torch.cat([x.detach().float().reshape(-1).cpu() for x in chunks])
                        if chunks else torch.empty(0))
        digest.update(stage.encode())
        digest.update(betas[stage].numpy().tobytes())
    return metadata, values, betas, digest.hexdigest()


def compare_memory(reference, candidate):
    rm, rv, rb, rh = reference
    cm, cv, cb, ch = candidate
    metadata_equal = rm == cm
    values_equal = rv.shape == cv.shape and torch.equal(rv, cv)
    betas_equal = set(rb) == set(cb) and all(torch.equal(rb[k], cb[k]) for k in rb)
    return {"bit_exact": metadata_equal and values_equal and betas_equal,
            "metadata_equal": metadata_equal, "row_values_equal": values_equal,
            "beta_logs_equal": betas_equal, "reference_sha256": rh,
            "candidate_sha256": ch, "registered_rows": len(rm["rows"]),
            "max_abs_delta_difference": (float((rv - cv).abs().max())
                                         if rv.shape == cv.shape and rv.numel() else 0.0)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--writer-bundle", type=Path)
    options = parser.parse_args(argv)
    root = options.root.resolve()
    options.out = options.out.resolve()
    if not options.out.is_relative_to(root / "results"):
        raise ValueError("Diagnostic outputs must stay under the new root/results directory")
    run = root / "runs" / options.run
    if (options.out / "results.json").exists():
        raise FileExistsError("Use a new diagnostic output directory")
    options.out.mkdir(parents=True, exist_ok=True)
    class ReferenceBoundary(Exception):
        pass

    class RolloutPilot(Pilot):
        diagnostic_mode = "reference"
        pre_question_memory = None
        question_target_forcing_count = 0

        def answer(self, state, qa, training, *args, **kwargs):
            if qa["turn_type"] == "question" and self.pre_question_memory is None:
                self.pre_question_memory = capture_memory(state)
                if self.diagnostic_mode == "reference":
                    raise ReferenceBoundary()
            if self.diagnostic_mode == "B":
                if qa["turn_type"] == "fact":
                    if qa["target"] != "Noted. " + qa["question"]:
                        raise AssertionError("Fact reply must come only from actual input")
                    training = True
                else:
                    if training:
                        self.question_target_forcing_count += 1
                        raise AssertionError("B must never teacher-force a QA answer")
            return super().answer(state, qa, training, *args, **kwargs)

    checkpoint_path = run / "final_addons.pt"
    checkpoint, compatibility_receipt = load_checkpoint(checkpoint_path, purpose='weights')
    config = compatibility_receipt['effective_args']
    source = run / ('source_snapshot' if compatibility_receipt.get('historical_source_sha256')
                    else 'package_source_snapshot')
    pilot = RolloutPilot(
        str(resolve_saved_asset(options.model or config['model'], checkpoint_path, root)),
        options.device or config['device'], config["input_mode"], config["seed"],
        writer_bundle=str(resolve_saved_asset(options.writer_bundle or config['writer_bundle'], checkpoint_path, root)),
        score_mode=config["score_mode"], temperature=config["temperature"],
        gate_policy=config["gate_policy"], diagnostics=True, retrieval_space=config['retrieval_space'],
    )
    load_addons_strict(pilot, checkpoint["addons"])
    pilot.eval().requires_grad_(False)
    pilot.gate_warmup = False
    samples = json.loads((run / "data.json").read_text())["train"]
    original = json.loads((run / "train_fit.json").read_text())
    a_questions = [p for p in original["predictions"] if p["turn_type"] == "question"]
    result = {
        "status": "running", "run": str(run), "source_snapshot": str(source),
        "checkpoint_sha256": file_sha(checkpoint_path),
        "checkpoint_compatibility": compatibility_receipt, "package_source_sha256": package_source_hashes(),
        "checkpoint_step": checkpoint["step"], "input_mode": config["input_mode"],
        "protocol": "diagnostic_only_force_actual_fact_replies_free_QA_v1",
        "training_protocol_changed": False, "backward_called": False,
        "qa_gold_used_for_B_generation": False,
        "A_source": str(run / "train_fit.json"), "A_question_metrics": score(a_questions),
        "A_predictions": original["predictions"],
        "B_predictions": [], "pre_question_memory_checks": [], "completed_episodes": 0,
    }
    started = time.monotonic()
    with torch.no_grad():
        for sample in samples:
            pilot.diagnostic_mode = "reference"
            pilot.pre_question_memory = None
            try:
                pilot.episode(sample, training=True, retrieval_mode="hard", alpha=1.0)
            except ReferenceBoundary:
                pass
            else:
                raise AssertionError("Reference did not stop at its first QA boundary")
            reference = pilot.pre_question_memory
            pilot.diagnostic_mode = "B"
            pilot.pre_question_memory = None
            _, predictions, state = pilot.episode(
                sample, training=False, retrieval_mode="hard", alpha=1.0, trace=True)
            check = {"episode": sample["id"], **compare_memory(reference, pilot.pre_question_memory)}
            if not check["bit_exact"]:
                raise AssertionError("B fact prefix differs from the original TF fact prefix")
            result["pre_question_memory_checks"].append(check)
            for prediction in predictions:
                prediction["episode"] = sample["id"]
                prediction["fact_reply_forced_from_actual_input"] = prediction["turn_type"] == "fact"
            result["B_predictions"].extend(predictions)
            result["completed_episodes"] += 1
            result["elapsed_seconds"] = round(time.monotonic() - started, 3)
            dump(options.out / "results.json", result)
            print(json.dumps({"run": options.run, "episodes": result["completed_episodes"],
                              "pre_Q_memory_bit_exact": check["bit_exact"],
                              "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
            pilot.last_trace = []
            pilot.last_read_result = None
            del state
    b_questions = [p for p in result["B_predictions"] if p["turn_type"] == "question"]
    result["B_question_metrics"] = score(b_questions)
    result["B_fact_metrics"] = score([p for p in result["B_predictions"] if p["turn_type"] == "fact"])
    result["question_target_forcing_count"] = pilot.question_target_forcing_count
    result["all_pre_Q_memory_bit_exact"] = all(x["bit_exact"] for x in result["pre_question_memory_checks"])
    result["status"] = "complete"
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    dump(options.out / "results.json", result)
    summary = {key: value for key, value in result.items()
               if key not in {"A_predictions", "B_predictions", "pre_question_memory_checks"}}
    dump(options.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

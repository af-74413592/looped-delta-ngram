"""Verify and optionally execute the separate V7.5 post-hoc held-out test.

The default is CPU-only checkpoint verification. --frozen-source must point to
the original, hash-verified training source tree. --execute explicitly enables
model loading and generation after the full training run has completed. The
original run, best.pt, validation ledger and frozen evaluator stay unchanged.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import stat
import sys

import rescore_v75_evaluation as rescore

SCHEMA = "v75_posthoc_test_comparison_v1"


def assert_frozen_imports(frozen_source):
    """Fail on an already mixed runtime instead of reloading its object graph."""
    root = Path(frozen_source).resolve()
    script_names = {path.stem for directory in (root / "scripts", rescore.ROOT / "scripts")
                    for path in directory.glob("*.py")}
    script_names -= {"eval_v75_posthoc", "rescore_v75_evaluation"}
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        if name in script_names:
            expected = root / "scripts" / (name + ".py")
            if not getattr(module, "__file__", None) or Path(module.__file__).resolve() != expected:
                raise ValueError("runtime module already imported outside --frozen-source; use a fresh process: " + name)
        elif name == "looped_delta_ngram" or name.startswith("looped_delta_ngram."):
            package = root / "src" / "looped_delta_ngram"
            locations = [getattr(module, "__file__", None), *getattr(module, "__path__", [])]
            if not locations or any(path is None or not Path(path).resolve().is_relative_to(package)
                                    for path in locations):
                raise ValueError("runtime package already imported outside --frozen-source; use a fresh process: " + name)


def bind_frozen_source(run, frozen_source):
    """Verify the original source closure, then bind imports before any helper."""
    root = Path(frozen_source).resolve()
    contract = rescore.read_json(Path(run) / "method_contract.json")
    sources = contract.get("sources")
    required = {"scripts/eval_v7_campaign.py", "scripts/train_v4_e01.py",
                "scripts/train_v7_curriculum.py", "src/looped_delta_ngram/__init__.py"}
    if not isinstance(sources, dict) or not required <= set(sources):
        raise ValueError("training contract lacks the frozen runtime source closure")
    for relative, digest in sources.items():
        path = rescore.contained(root, relative)
        if not path.is_file() or rescore.file_sha(path) != digest:
            raise ValueError("frozen runtime source hash differs: " + relative)
    assert_frozen_imports(root)
    # The maintained repo owns this extension and its shared scorer, which are
    # already imported. All legacy runtime modules must resolve from the frozen
    # closure instead of falling back to the maintained repo's scripts/src.
    excluded = {rescore.ROOT / "scripts", rescore.ROOT / "src", root / "scripts", root / "src"}
    sys.path[:] = [str(root / "scripts"), str(root / "src"),
                  *[entry for entry in sys.path if Path(entry or ".").resolve() not in excluded]]
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    return {"path": str(root), "source_files_verified": len(sources),
            "bytecode_writes_disabled": True,
            "method_contract_sha256": rescore.file_sha(Path(run) / "method_contract.json")}


def verify_selection(run, selection_path, validation_plan, declaration):
    """Recompute the choice using validation only, before any test is read."""
    selected = rescore.read_json(selection_path)
    if selected.get("schema") != rescore.SCHEMA or selected.get("status") != "final":
        raise ValueError("test requires a finalized post-hoc validation sidecar")
    expected = rescore.rescore_run(run, validation_plan, declaration, final=True)
    if selected != expected:
        raise ValueError("post-hoc sidecar differs from independently rescored frozen validation evidence")
    return selected


def verify_checkpoint(run, job, selection, *, load_checkpoint=None, hash_writer=None):
    """Verify a saved writer on CPU without constructing the backbone."""
    if load_checkpoint is None:
        import torch
        load_checkpoint = lambda path: torch.load(path, map_location="cpu", weights_only=False)
    if hash_writer is None:
        from train_v4_e01 import tensor_hash
        hash_writer = lambda writer: tensor_hash(writer.items())
    if job not in selection["required_test_jobs"]:
        raise ValueError("checkpoint job is not part of the frozen test comparison")
    if (job.get("split") != "test" or job.get("condition") != "normal"
            or job.get("selection_uses_test") is not False
            or job.get("checkpoint") != f"step_{job['step']:06d}.pt"):
        raise ValueError("test job identity differs")
    run = Path(run).resolve()
    checkpoint = rescore.contained(run, job["checkpoint"])
    before = rescore.file_sha(checkpoint)
    saved = load_checkpoint(checkpoint)
    contract = rescore.read_json(run / "method_contract.json")
    step = job["step"]
    if (saved.get("schema") != "v7_curriculum_training_v1"
            or saved.get("method_contract") != contract or saved.get("gate") is not None
            or saved.get("readout_arm") != selection["readout_arm"]
            or saved.get("step") != step or saved.get("curriculum_cursor") != step
            or saved.get("ledger", {}).get("attempted_updates") != step
            or hash_writer(saved["writer"]) != job["writer_sha256"]):
        raise ValueError("selected checkpoint architecture, cursor, contract or writer identity differs")
    original = rescore.read_json(run / "selection.json")
    prefix = [row for row in original["history"] if row["step"] <= step]
    if (saved["ledger"].get("selection", {}).get("history") != prefix
            or not prefix or prefix[-1]["step"] != step or not prefix[-1]["eligible"]
            or not prefix[-1]["full_plan"] or prefix[-1]["writer_sha256"] != job["writer_sha256"]):
        raise ValueError("selected checkpoint does not bind its eligible validation history")
    if rescore.file_sha(checkpoint) != before:
        raise ValueError("selected checkpoint changed during verification")
    return {**job, "checkpoint_sha256": before, "status": "verified"}, saved


def verify_jobs(run, selected):
    verified = []
    for job in selected["required_test_jobs"]:
        receipt, saved = verify_checkpoint(run, job, selected)
        verified.append(receipt)
        del saved
    return verified


def check_output_destination(path, run):
    """Reject aliases into the run and links in any existing cache subtree."""
    path, run = Path(path), Path(run).resolve()
    if path.resolve().is_relative_to(run):
        raise ValueError("post-hoc destination resolves inside the unchanged training run")
    pending = [path]
    while pending:
        current = pending.pop()
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        # Windows junctions and other reparse points are not necessarily
        # reported as symlinks. Inspect lstat before traversing any directory.
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
            raise ValueError("post-hoc output caches may not contain symlinks or junctions: " + str(current))
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise ValueError("post-hoc output cache files may not have hard links: " + str(current))
        if stat.S_ISDIR(info.st_mode):
            pending.extend(current.iterdir())


def execute_tests(run, selection_path, selected, verified, test_plan_path, out, *, device, frozen_source,
                  evaluation_dataset=None):
    run, out = Path(run).resolve(), Path(out).resolve()
    if out.is_relative_to(run):
        raise ValueError("post-hoc outputs must be outside the unchanged training run")
    destinations = [out / f"step_{job['step']:06d}" for job in selected["required_test_jobs"]]
    comparison_path = out / "posthoc_test_comparison.json"
    # Check every real destination before reconstructing any model. Checking
    # only out would miss a linked step cache or an ancestor of the run.
    for path in [*destinations, comparison_path]:
        check_output_destination(path, run)
    source_receipt = bind_frozen_source(run, frozen_source)
    # Imports and every model allocation are below the explicit --execute gate.
    import eval_v7_campaign as campaign
    import train_v7_curriculum as training
    from train_v4_e01 import tensor_hash

    assert_frozen_imports(frozen_source)
    if (Path(campaign.ROOT).resolve() != Path(frozen_source).resolve()
            or Path(training.ROOT).resolve() != Path(frozen_source).resolve()):
        raise ValueError("runtime evaluator/trainer root differs from --frozen-source")

    plan = campaign.read_frozen_plan(test_plan_path, "test")
    if plan.get("split") != "test":
        raise ValueError("post-hoc execution accepts only the frozen held-out test plan")
    evaluation_worlds = evaluation_manifest = None
    if evaluation_dataset is not None:
        evaluation_worlds, evaluation_manifest = campaign.evaluation_plan.load_evaluation_worlds(evaluation_dataset)
        if evaluation_manifest["dataset_sha256"] != plan["dataset_sha256"]:
            raise ValueError("held-out dataset differs from its frozen test plan")
    # Retain the full frozen reconstruction checks, including the original
    # best/final relationship, before substituting a separately verified writer.
    runner, worlds, original_runtime = campaign.reconstruct_selected(run, device=device, condition="normal")
    results = []
    try:
        for job, expected_receipt in zip(selected["required_test_jobs"], verified, strict=True):
            receipt, saved = verify_checkpoint(run, job, selected)
            if receipt != expected_receipt:
                raise ValueError("selected checkpoint changed after preflight")
            runner.writer.load_state_dict(saved["writer"], strict=True)
            del saved
            runner.writer.eval().requires_grad_(False)
            training.pool_state_receipt(runner.writer, rescore.read_json(run / "method_contract.json")["pooling"])
            if tensor_hash(runner.writer.state_dict().items()) != job["writer_sha256"]:
                raise ValueError("writer identity changed during post-hoc reconstruction")
            runtime = {**original_runtime,
                "original_selected_checkpoint": original_runtime["checkpoint"],
                "original_selected_checkpoint_sha256": original_runtime["checkpoint_sha256"],
                "original_selected_step": original_runtime["checkpoint_step"],
                "checkpoint": receipt["checkpoint"], "checkpoint_sha256": receipt["checkpoint_sha256"],
                "checkpoint_step": receipt["step"], "selected_writer_sha256": receipt["writer_sha256"],
                "posthoc_selection_sha256": rescore.file_sha(selection_path),
                "posthoc_scoring_policy_sha256": selected["scoring_policy_sha256"],
                "posthoc_frozen_source": source_receipt,
                "selected_by": receipt["selected_by"], "selection_uses_test": False}
            test_worlds = worlds
            if evaluation_worlds is not None:
                runtime = campaign.bind_evaluation_dataset(runtime, worlds, evaluation_worlds,
                    evaluation_manifest, evaluation_dataset, plan)
                test_worlds = evaluation_worlds
            directory = out / f"step_{receipt['step']:06d}"
            check_output_destination(directory, run)
            generated = campaign.evaluate_cached(runner, test_worlds, runtime, plan, directory, kind="test")
            raw_path = rescore.contained(directory, generated["outputs_file"])
            if rescore.file_sha(raw_path) != generated["outputs_sha256"]:
                raise ValueError("held-out outputs differ from the completed generation receipt")
            summary = rescore.scoring().summarize_outputs(rescore.load_outputs(raw_path),
                arm=selected["readout_arm"], plan=plan, full_plan=True)
            scored = {"schema": SCHEMA, "checkpoint": receipt, "summary": summary,
                "raw_outputs_sha256": generated["outputs_sha256"],
                "generation_summary_sha256": rescore.file_sha(directory / "summary.json"),
                "selection_uses_test": False}
            rescore.immutable_output(directory / "posthoc_scoring.json", scored)
            results.append(scored)
        result = {"schema": SCHEMA, "status": "complete", "readout_arm": selected["readout_arm"],
            "selection_sha256": rescore.file_sha(selection_path),
            "test_plan_sha256": plan["plan_sha256"], "test_plan_file_sha256": rescore.file_sha(test_plan_path),
            "selections_differ": selected["selections_differ"], "condition": "normal",
            "frozen_source": source_receipt,
            "selection_uses_test": False, "training_files_modified": False, "results": results}
        check_output_destination(comparison_path, run)
        rescore.immutable_output(comparison_path, result)
        return result
    finally:
        runner.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--validation-plan", required=True, type=Path)
    parser.add_argument("--declaration", required=True, type=Path)
    parser.add_argument("--frozen-source", required=True, type=Path,
                        help="original runtime source tree matching every method_contract.sources hash")
    parser.add_argument("--execute", action="store_true", help="explicitly enable model loading and held-out generation")
    parser.add_argument("--test-plan", type=Path)
    parser.add_argument("--evaluation-dataset", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.execute and (args.test_plan is None or args.out is None):
        parser.error("--execute requires --test-plan and --out")
    if args.out is not None and args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error("post-hoc outputs must be outside the unchanged training run")
    selected = verify_selection(args.run, args.selection, args.validation_plan, args.declaration)
    source_receipt = bind_frozen_source(args.run, args.frozen_source)
    verified = verify_jobs(args.run, selected)
    assert_frozen_imports(args.frozen_source)
    if args.execute:
        result = execute_tests(args.run, args.selection, selected, verified, args.test_plan, args.out,
                               device=args.device, frozen_source=args.frozen_source,
                               evaluation_dataset=args.evaluation_dataset)
        result = {key: result[key] for key in ("status", "readout_arm", "selections_differ")}
    else:
        result = {"status": "verified_only", "model_loaded": False, "test_generated": False,
                  "readout_arm": selected["readout_arm"], "frozen_source": source_receipt, "jobs": verified}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

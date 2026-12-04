"""Validation-only reselection, immutable evidence, and CPU writer checks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_v75_posthoc as evaluation
import rescore_v75_evaluation as rescore
from tiny_native_binding_probe import tensor_hash


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


@pytest.fixture
def campaign(tmp_path):
    run = tmp_path / "training_run"
    run.mkdir()
    plan_path = tmp_path / "validation_plan.json"
    declaration_path = tmp_path / "declaration.json"
    declaration = {"schema": "v75_posthoc_selection_amendment_v1",
        "declared_at": "2026-11-14T14:00:00+08:00", "declared_after_validation_review": True,
        "selection_uses_test": False, "rationale": "Common R/X completed-answer parser; disclose validation review."}
    write_json(declaration_path, declaration)
    items = []
    for family, amounts in (("babi_qa1", (48, 24, 24)), ("babi_qa2", (48, 24, 24)),
                            ("controlled_relation_time", (48, 8, 8)), ("hotpotqa", (64, 0, 0))):
        for kind, amount in zip(("memory", "absent", "common"), amounts):
            for index in range(amount):
                items.append({"id": f"{family}/{kind}/{index}", "family": family,
                              "stratum": f"{family}/{kind}"})
    plan = {"split": "val", "items": items, "strata": sorted({item["stratum"] for item in items})}
    plan["plan_sha256"] = canonical(plan)
    write_json(plan_path, plan)
    config = {"arm": "R", "readout_arm": "R"}
    write_json(run / "config.json", config)
    contract = {"schema": "v7_curriculum_training_v1", "readout_arm": "R", "pooling": {},
        "config_sha256": rescore.file_sha(run / "config.json"),
        "validation": {"plan_sha256": plan["plan_sha256"]},
        "frozen_input_files": {"validation_plan": {"sha256": rescore.file_sha(plan_path)}}}
    write_json(run / "method_contract.json", contract)
    history, writers = [], {}
    # Step 5 is a perfect but ineligible preselection diagnostic. Step 10 wins
    # the old rule. Step 20 wins lenient; its tie at 30 must not replace it.
    for step, eligible, full, old_score in ((5, False, False, 1.), (10, True, True, .5),
                                            (20, True, True, .1), (30, True, True, .1)):
        writer = {"weight": torch.tensor([float(step)])}
        writers[step] = writer
        directory = run / "validation" / f"step_{step:06d}"
        directory.mkdir(parents=True)
        rows = []
        for item in (items if full else items[:10]):
            kind = item["stratum"].split("/")[1]
            answer = "unknown" if kind == "absent" else "Paris"
            index = int(item["id"].split("/")[-1])
            if step == 10:
                text = "Answer: " + (answer if index % 2 == 0 else "wrong")
            elif step in (20, 30):
                text = "Recall: remembered fact\nAnswer: " + answer
            else:
                text = "Answer: " + answer
            rows.append({**item, "readout_arm": "R", "reference": {"kind": kind, "answer": answer},
                         "generation": {"text": text, "completed": True}})
        raw_path = directory / "outputs.jsonl"
        raw_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        summary = {"status": "complete", "split": "val", "readout_arm": "R", "full_plan": full,
            "writer_sha256": tensor_hash(writer.items()), "plan_sha256": plan["plan_sha256"],
            "outputs_file": "outputs.jsonl", "outputs_sha256": rescore.file_sha(raw_path),
            "macro_selection_accuracy": old_score}
        write_json(directory / "summary.json", summary)
        history.append({"step": step, "eligible": eligible, "full_plan": full,
            "summary_file": (directory / "summary.json").relative_to(run).as_posix(),
            "summary_sha256": rescore.file_sha(directory / "summary.json"),
            "writer_sha256": summary["writer_sha256"], "plan_sha256": plan["plan_sha256"],
            "macro_selection_accuracy": old_score})
    ledger = {"readout_arm": "R", "best_step": 10, "best_score": .5,
              "best_writer_sha256": history[1]["writer_sha256"], "history": history}
    write_json(run / "selection.json", ledger)
    write_json(run / "summary.json", {"status": "complete", "validation_selection": ledger})
    for step in writers:
        saved = {"schema": "v7_curriculum_training_v1", "method_contract": contract,
            "readout_arm": "R", "step": step, "curriculum_cursor": step, "gate": None,
            "writer": writers[step], "ledger": {"attempted_updates": step,
                "selection": {"history": [item for item in history if item["step"] <= step]}}}
        torch.save(saved, run / f"step_{step:06d}.pt")
    return {"run": run, "plan": plan_path, "declaration": declaration_path, "out": tmp_path / "posthoc"}


def score(campaign, *, final=False):
    return rescore.rescore_run(campaign["run"], campaign["plan"], campaign["declaration"], final=final)


def snapshot(directory):
    return {path.relative_to(directory).as_posix(): rescore.file_sha(path)
            for path in directory.rglob("*") if path.is_file()}


def test_new_macro_preserves_eligibility_ties_old_rule_and_denominators(campaign):
    before = snapshot(campaign["run"])
    result = score(campaign)
    assert result["status"] == "interim"
    assert result["original_rule_selected"]["step"] == 10
    assert result["lenient_selected"]["step"] == 20
    assert result["selections_differ"]
    assert result["history"][0]["lenient_macro"] is None
    selected = result["history"][2]
    assert selected["strict_macro"] == 0.
    # Preserve the historical Hotpot official-EM exception, rather than
    # mislabelling the old ledger's metric as the new uniform strict macro.
    assert selected["original_selection_macro"] == .1
    assert selected["lenient_macro"] == 1.
    assert selected["summary"]["headline"]["lenient"] == {"correct": 208, "total": 208, "rate": 1.}
    assert {k: v["total"] for k, v in selected["summary"]["groups"].items()} == {
        "memory": 208, "unknown": 56, "common": 56}
    assert [job["step"] for job in result["required_test_jobs"]] == [20, 10]
    assert all(job["status"] == "await_final_validation_selection" for job in result["required_test_jobs"])
    assert snapshot(campaign["run"]) == before


def test_same_selection_requires_one_generation_with_both_labels(campaign):
    run = campaign["run"]
    ledger = rescore.read_json(run / "selection.json")
    for index in (2, 3):
        entry = ledger["history"][index]
        original_path = run / entry["summary_file"]
        summary = rescore.read_json(original_path)
        summary["macro_selection_accuracy"] = .6
        write_json(original_path, summary)
        entry["macro_selection_accuracy"] = .6
        entry["summary_sha256"] = rescore.file_sha(original_path)
    ledger.update(best_step=20, best_score=.6, best_writer_sha256=ledger["history"][2]["writer_sha256"])
    write_json(run / "selection.json", ledger)
    result = score(campaign)
    assert not result["selections_differ"]
    assert len(result["required_test_jobs"]) == 1
    assert result["required_test_jobs"][0]["selected_by"] == ["lenient_macro", "original_rule"]


@pytest.mark.parametrize("mutation,match", [
    ("raw", "raw generation bytes"), ("summary", "validation summary"),
    ("plan", "frozen digest"), ("config", "config differs"),
    ("old_best", "counterfactual"), ("test_plan", "held-out test"),
    ("declaration", "amendment"), ("timestamp", "ISO 8601")])
def test_evidence_tampering_and_test_leakage_fail_closed(campaign, mutation, match):
    run = campaign["run"]
    if mutation == "raw":
        path = run / "validation/step_000010/outputs.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "summary":
        path = run / "validation/step_000010/summary.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        path = campaign["plan"] if mutation in ("plan", "test_plan") else (
            campaign["declaration"] if mutation in ("declaration", "timestamp") else
            run / ("selection.json" if mutation == "old_best" else "config.json"))
        value = rescore.read_json(path)
        if mutation == "plan":
            value["items"][0]["id"] = "changed"
        elif mutation == "test_plan":
            value["split"] = "test"
        elif mutation == "config":
            value["seed"] = 999
        elif mutation == "old_best":
            value["best_step"] = 30
        elif mutation == "declaration":
            value["declared_after_validation_review"] = False
        elif mutation == "timestamp":
            value["declared_at"] = "2026-11-14T14:00:00"
        write_json(path, value)
    with pytest.raises(ValueError, match=match):
        score(campaign)


def test_finalization_requires_finished_frozen_history(campaign):
    summary_path = campaign["run"] / "summary.json"
    value = rescore.read_json(summary_path)
    value["status"] = "running"
    write_json(summary_path, value)
    with pytest.raises(ValueError, match="completed run"):
        score(campaign, final=True)
    value["status"] = "complete"
    value["validation_selection"]["best_score"] = .123
    write_json(summary_path, value)
    with pytest.raises(ValueError, match="immutable selection"):
        score(campaign, final=True)


def test_cli_output_is_immutable_and_outside_training_run(campaign):
    args = ["--run", str(campaign["run"]), "--plan", str(campaign["plan"]),
            "--declaration", str(campaign["declaration"]), "--out", str(campaign["out"])]
    before = snapshot(campaign["run"])
    rescore.main(args)
    rescore.main(args)
    with pytest.raises(ValueError, match="overwrite"):
        rescore.main([*args, "--final"])
    with pytest.raises(ValueError, match="outside"):
        rescore.main([*args[:-1], str(campaign["run"] / "posthoc")])
    assert snapshot(campaign["run"]) == before


def test_evaluator_recomputes_sidecar_before_reading_test_and_defaults_to_no_model(campaign, monkeypatch, capsys):
    selected = score(campaign, final=True)
    path = campaign["out"] / "selection.json"
    rescore.immutable_output(path, selected)
    def forbidden(*args, **kwargs):
        pytest.fail("default verification must not construct a model or execute test")
    monkeypatch.setattr(evaluation, "execute_tests", forbidden)
    monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: {"path": str(ROOT), "source_files_verified": 4})
    before = snapshot(campaign["run"])
    args = ["--run", str(campaign["run"]), "--selection", str(path),
            "--validation-plan", str(campaign["plan"]), "--declaration", str(campaign["declaration"]),
            "--frozen-source", str(ROOT),
            "--test-plan", str(path.parent / "does_not_exist_test_plan.json")]
    evaluation.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "verified_only" and not result["model_loaded"] and not result["test_generated"]
    assert [job["step"] for job in result["jobs"]] == [20, 10]
    assert snapshot(campaign["run"]) == before
    altered = copy.deepcopy(selected)
    altered["lenient_selected"]["step"] = 30
    write_json(path, altered)
    with pytest.raises(ValueError, match="independently rescored"):
        evaluation.main(args)
    altered["status"] = "interim"
    write_json(path, altered)
    with pytest.raises(ValueError, match="finalized"):
        evaluation.main(args)


@pytest.mark.parametrize("mutation", ["writer", "step", "contract", "history"])
def test_checkpoint_identity_rejects_wrong_writer_or_training_provenance(campaign, mutation):
    selected = score(campaign, final=True)
    job = selected["required_test_jobs"][0]
    path = campaign["run"] / job["checkpoint"]
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if mutation == "writer":
        saved["writer"]["weight"] += 1
    elif mutation == "step":
        saved["curriculum_cursor"] -= 1
    elif mutation == "contract":
        saved["method_contract"]["readout_arm"] = "X"
    else:
        saved["ledger"]["selection"]["history"].pop()
    torch.save(saved, path)
    with pytest.raises(ValueError, match="identity differs|validation history"):
        evaluation.verify_checkpoint(campaign["run"], job, selected)


def test_execution_scores_both_frozen_choices_and_keeps_training_immutable(campaign, monkeypatch):
    import eval_v7_campaign as frozen
    import train_v7_curriculum as training

    class Writer:
        def load_state_dict(self, state, *, strict):
            assert strict is True
            self.state = state
        def state_dict(self):
            return self.state
        def eval(self):
            return self
        def requires_grad_(self, enabled):
            assert enabled is False
            return self

    class Runner:
        writer = Writer()
        closed = False
        def close(self):
            self.closed = True

    runner, calls = Runner(), []
    selected = score(campaign, final=True)
    path = campaign["out"] / "selection.json"
    rescore.immutable_output(path, selected)
    verified = evaluation.verify_jobs(campaign["run"], selected)
    test_plan = rescore.read_json(campaign["plan"])
    test_plan.pop("plan_sha256")
    test_plan["split"] = "test"
    test_plan["plan_sha256"] = canonical(test_plan)
    test_path = path.parent / "test_plan.json"
    write_json(test_path, test_plan)
    monkeypatch.setattr(frozen, "read_frozen_plan", lambda *args: test_plan)
    monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: {"path": str(ROOT), "source_files_verified": 4})
    monkeypatch.setattr(evaluation, "assert_frozen_imports", lambda *args: None)
    monkeypatch.setattr(frozen, "reconstruct_selected", lambda *args, **kwargs: (runner, [], {
        "checkpoint": "best.pt", "checkpoint_sha256": "original-best-file", "checkpoint_step": 10}))
    monkeypatch.setattr(training, "pool_state_receipt", lambda *args: {})

    def generate(runner, worlds, runtime, plan, directory, *, kind):
        assert kind == "test" and plan["split"] == "test"
        step = runtime["checkpoint_step"]
        assert runtime["original_selected_step"] == 10
        assert runtime["selected_writer_sha256"] == tensor_hash(runner.writer.state_dict().items())
        assert runtime["selection_uses_test"] is False
        calls.append((step, runtime["selected_by"]))
        source = campaign["run"] / "validation" / f"step_{step:06d}" / "outputs.jsonl"
        directory.mkdir(parents=True)
        (directory / "outputs.jsonl").write_bytes(source.read_bytes())
        receipt = {"status": "complete", "outputs_file": "outputs.jsonl",
                   "outputs_sha256": rescore.file_sha(source)}
        write_json(directory / "summary.json", receipt)
        return receipt

    monkeypatch.setattr(frozen, "evaluate_cached", generate)
    before = snapshot(campaign["run"])
    result = evaluation.execute_tests(campaign["run"], path, selected, verified, test_path,
                                       campaign["out"] / "test", device="cpu", frozen_source=ROOT)
    assert calls == [(20, ["lenient_macro"]), (10, ["original_rule"])]
    assert result["status"] == "complete" and result["selection_uses_test"] is False
    assert [item["summary"]["lenient_macro"] for item in result["results"]] == [1., .5]
    assert [item["summary"]["strict_macro"] for item in result["results"]] == [0., .5]
    assert runner.closed and snapshot(campaign["run"]) == before


def test_destination_that_is_the_training_run_is_rejected_before_runtime_binding(tmp_path, monkeypatch):
    run = tmp_path / "step_000020"
    run.mkdir()
    monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: pytest.fail("unsafe output reached runtime binding"))
    with pytest.raises(ValueError, match="destination resolves inside"):
        evaluation.execute_tests(run, None, {"required_test_jobs": [{"step": 20}]}, [], None,
                                  tmp_path, device="cpu", frozen_source=ROOT)


@pytest.mark.parametrize("nested", [False, True])
def test_linked_step_or_nested_cache_is_rejected_before_runtime_binding(tmp_path, monkeypatch, nested):
    run, out = tmp_path / "run", tmp_path / "posthoc"
    run.mkdir()
    out.mkdir()
    step = out / "step_000020"
    link = step / "generations" if nested else step
    if nested:
        step.mkdir()
    # Windows junctions need no symlink privilege; testing a real reparse point
    # also catches the case that Path.is_symlink() alone would miss.
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(run)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(run, target_is_directory=True)
    try:
        monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: pytest.fail("unsafe output reached runtime binding"))
        with pytest.raises(ValueError, match="destination resolves inside|symlinks or junctions"):
            evaluation.execute_tests(run, None, {"required_test_jobs": [{"step": 20}]}, [], None,
                                      out, device="cpu", frozen_source=ROOT)
        assert run.is_dir()
    finally:
        if os.name == "nt":
            link.rmdir()  # Remove the junction itself; never recursively delete its target.
        else:
            link.unlink()


@pytest.mark.parametrize("relative", ["step_000020/summary.json", "posthoc_test_comparison.json"])
def test_file_reparse_points_are_rejected_and_regular_cache_files_remain_usable(tmp_path, monkeypatch, relative):
    run, out = tmp_path / "run", tmp_path / "posthoc"
    run.mkdir()
    path = out / relative
    write_json(path, {"status": "partial cache"})
    destination = out / "step_000020" if relative.startswith("step_") else path
    evaluation.check_output_destination(destination, run)
    original_lstat = Path.lstat
    class FileReparse:
        st_mode = original_lstat(path).st_mode
        st_file_attributes = 0x400
    def lstat(candidate, *args, **kwargs):
        return FileReparse() if candidate == path else original_lstat(candidate, *args, **kwargs)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: pytest.fail("unsafe output reached runtime binding"))
    with pytest.raises(ValueError, match="symlinks or junctions"):
        evaluation.execute_tests(run, None, {"required_test_jobs": [{"step": 20}]}, [], None,
                                  out, device="cpu", frozen_source=ROOT)


def test_hard_linked_cache_cannot_overwrite_training_evidence(tmp_path, monkeypatch):
    run, out = tmp_path / "run", tmp_path / "posthoc"
    original = run / "selection.json"
    write_json(original, {"immutable": "training selection"})
    linked = out / "step_000020" / "summary.json"
    linked.parent.mkdir(parents=True)
    os.link(original, linked)
    before = original.read_bytes()
    monkeypatch.setattr(evaluation, "bind_frozen_source", lambda *args: pytest.fail("unsafe output reached runtime binding"))
    with pytest.raises(ValueError, match="hard links"):
        evaluation.execute_tests(run, None, {"required_test_jobs": [{"step": 20}]}, [], None,
                                  out, device="cpu", frozen_source=ROOT)
    assert original.read_bytes() == before


def minimal_frozen_source(tmp_path):
    root, run = tmp_path / "frozen", tmp_path / "run"
    sources = {}
    for relative in ("scripts/eval_v7_campaign.py", "scripts/train_v4_e01.py",
                     "scripts/train_v7_curriculum.py", "src/looped_delta_ngram/__init__.py"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("MARKER = 'frozen_source'\n", encoding="utf-8")
        sources[relative] = rescore.file_sha(path)
    write_json(run / "method_contract.json", {"sources": sources})
    return root, run


def test_frozen_source_hash_gate_rejects_missing_and_changed_sources(tmp_path):
    root, run = minimal_frozen_source(tmp_path)
    (root / "scripts/eval_v7_campaign.py").write_text("MARKER = 'changed'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source hash differs"):
        evaluation.bind_frozen_source(run, root)
    (root / "scripts/eval_v7_campaign.py").unlink()
    with pytest.raises(ValueError, match="source hash differs"):
        evaluation.bind_frozen_source(run, root)


def test_frozen_source_binding_uses_original_modules_and_rejects_mixed_imports(tmp_path):
    root, run = minimal_frozen_source(tmp_path)
    # A separate interpreter exercises real sys.path and sys.modules behavior
    # without disturbing pytest's already-imported maintained-repo runtime.
    program = """
import json
from pathlib import Path
import sys
from types import ModuleType
sys.path.insert(0, sys.argv[1])
import eval_v75_posthoc as evaluator
source, run = Path(sys.argv[2]), Path(sys.argv[3])
if sys.argv[4] == 'mixed':
    wrong = ModuleType('eval_v7_campaign')
    wrong.__file__ = str(Path(sys.argv[1]) / 'eval_v7_campaign.py')
    sys.modules['eval_v7_campaign'] = wrong
receipt = evaluator.bind_frozen_source(run, source)
import eval_v7_campaign
import looped_delta_ngram
evaluator.assert_frozen_imports(source)
print(json.dumps({'source_files_verified': receipt['source_files_verified'],
                  'runtime_file': eval_v7_campaign.__file__, 'package_file': looped_delta_ngram.__file__,
                  'shared_scorer': str(evaluator.rescore.scoring().__file__)}))
"""
    command = [sys.executable, "-c", program, str(ROOT / "scripts"), str(root), str(run)]
    result = subprocess.run([*command, "clean"], capture_output=True, text=True, check=True)
    receipt = json.loads(result.stdout)
    assert receipt["source_files_verified"] == 4
    assert Path(receipt["runtime_file"]).resolve() == root / "scripts/eval_v7_campaign.py"
    assert Path(receipt["package_file"]).resolve() == root / "src/looped_delta_ngram/__init__.py"
    assert Path(receipt["shared_scorer"]).resolve() == ROOT / "src/looped_delta_ngram/memory_qa_scoring.py"
    assert not list(root.rglob("__pycache__"))
    failed = subprocess.run([*command, "mixed"], capture_output=True, text=True)
    assert failed.returncode != 0 and "outside --frozen-source; use a fresh process" in failed.stderr

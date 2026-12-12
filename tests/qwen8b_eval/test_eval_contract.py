"""Offline checks for the command surface, drift arithmetic and failure recovery."""
import math
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import __main__ as cli
from looped_delta_ngram.qwen8b.evaluation import chain, drift, runner
from looped_delta_ngram.qwen8b.evaluation.journal import Journal, guard, read


@pytest.mark.parametrize("command", cli.COMMANDS)
def test_help_is_available_without_external_files(command, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--help"])
    assert stop.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("args, missing", [
    (["--suite", "locomo"], "--locomo"),
    (["--suite", "math"], "--data"),
    (["--suite", "code", "--locomo-scores", "scores"], "--locomo-scores"),
])
def test_run_checks_arguments_before_loading_weights(args, missing, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--method", "mean_slot", "--chain-root", "source", "--out", "dest", *args])
    assert stop.value.code == 2
    assert missing in capsys.readouterr().err


def test_rms_kl_flip_and_loss_weighting():
    def sample(key, scale, n, loss, logits):
        return dict(id=key, prompt_tokens=3, target_tokens=n, nll=loss, nll_sum=loss*n,
                    head=torch.tensor([scale, 0.]), layers=torch.tensor([[scale, 0.], [0., 1.]]),
                    logits=torch.tensor(logits, dtype=torch.float64))

    ref = [sample("a", 1., 1, 4., [math.log(3), 0]), sample("b", 2., 3, 2., [0, 0])]
    now = [sample("a", 3., 1, 2., [0, math.log(2)]), sample("b", 2., 3, 4., [0, 0])]
    stats, rows = drift.drift(now, ref)
    assert stats["question_nll"] == stats["reference_question_nll"] == 3
    assert stats["delta_token_nll"] == 1
    assert stats["head_relative_rms"] == pytest.approx(math.sqrt(4/5))
    assert stats["decoder_relative_rms"] == pytest.approx([math.sqrt(4/5), 0])
    assert stats["top1_flip_rate"] == .5
    expected = .75 * math.log(.75 / (1/3)) + .25 * math.log(.25 / (2/3))
    assert rows[0]["kl_ref_to_current"] == pytest.approx(expected)
    assert stats["mean_kl_ref_to_current"] == pytest.approx(expected / 2)
    with pytest.raises(ValueError, match="drift IDs"):
        drift.drift(now, ref[::-1])
    with pytest.raises(ValueError, match="tokenization changed"):
        drift.drift([dict(now[0], target_tokens=2)], ref[:1])
    with pytest.raises(ValueError, match="undefined relative RMS"):
        drift.drift(now[:1], [dict(ref[0], head=torch.zeros(2))])


def test_native_loader_cleanup_on_identity_mismatch_or_failure():
    log = []
    paths = SimpleNamespace(install_bucket_delta=lambda: log.append("install") or {"active": True},
                            uninstall_bucket_delta=lambda: log.append("uninstall"))
    loader = SimpleNamespace(BucketDeltaChain=lambda x: x, fast_paths=paths,
                             load_bucket_delta=lambda *a, **kw: (SimpleNamespace(close=lambda: log.append("close")),
                                                                {"checkpoint": "sealed"}))
    run = dict(method="bucket_delta", checkpoint="sealed", prepared="p", fast_paths={})
    with runner.model_for(loader, run, "cpu"):
        assert log == []
    assert log == ["close"]
    log.clear()
    with pytest.raises(ValueError, match="endpoint differs"):
        with runner.model_for(loader, dict(run, checkpoint="other"), "cpu"):
            pytest.fail("unverified reader")
    assert log == ["close"]
    log.clear()
    with pytest.raises(ValueError, match="reader differs"):
        with runner.model_for(loader, dict(run, fast_paths={"other": True}), "cpu"):
            pytest.fail("unverified reader")
    assert log == ["install", "uninstall", "close"]


def test_failed_pilot_reuses_first_eight_and_never_generates_more(tmp_path):
    from looped_delta_ngram.qwen8b.evaluation.prompts import check_pilot
    journal = Journal(tmp_path, {"suite": "math"}, chain)
    questions = [dict(id=str(i)) for i in range(16)]
    calls = []

    def bad(q):
        calls.append(q["id"])
        return dict(task_id=q["id"], completion="unfinished", truncated=True)

    for _ in range(2):
        with pytest.raises(ValueError, match="pilot"):
            runner.batches(journal, "math", questions, bad, lambda: None, 8, check_pilot)
    assert calls == [str(i) for i in range(8)]
    assert not journal.done("math/parts/00008")


def test_no_publication_after_mutation_and_no_orphan_adoption(tmp_path):
    journal = Journal(tmp_path, {"suite": "sample"}, chain)
    adapter = SimpleNamespace(save=lambda state: state["value"])
    state = {"value": 0}

    def mutate(q):
        state.update(value=1)
        return q

    with pytest.raises(ValueError, match="changed memory"):
        runner.batches(journal, "code", [dict(id="a")], mutate, lambda: guard(adapter, state, 0), 1)
    assert not journal.done("code/parts/00000")
    journal.commit("ok", {"success": True})
    path = tmp_path / "ok/receipt.json"
    chain.publish_json(path, dict(read(path), key="wrong"))
    with pytest.raises(ValueError, match="receipt identity"):
        journal.get("ok")
    with pytest.raises(ValueError, match="orphaned"):
        Journal(tmp_path / "ok", {}, chain)


def test_journal_resumes_across_ignored_script_hash_changes(tmp_path):
    first = Journal(tmp_path, {"suite": "math", "scripts": {"chain.py": "aaa"}}, chain, ignore_keys=("scripts",))
    first.commit("unit", {"ok": True})
    resumed = Journal(tmp_path, {"suite": "math", "scripts": {"chain.py": "bbb"}}, chain, ignore_keys=("scripts",))
    assert resumed.job == first.job
    assert resumed.ignored_changes == ["scripts"]
    assert resumed.get("unit") == {"ok": True}
    with pytest.raises(ValueError, match="cannot resume"):
        Journal(tmp_path, {"suite": "code", "scripts": {"chain.py": "bbb"}}, chain, ignore_keys=("scripts",))


def test_verify_source_accepts_different_code_sha256(tmp_path, monkeypatch):
    from looped_delta_ngram.qwen8b.evaluation.chain_storage import ChainStore
    from looped_delta_ngram.qwen8b.evaluation.compat.chain_format import BUCKET_DELTA_SCHEMA
    from looped_delta_ngram.qwen8b.evaluation.prepare_inputs import file_sha256

    tasks = [{
        "task": name,
        "sources": [{"text": name}],
        "test": [{"id": f"{name}:test", "set": "test", "task": name, "references": [name], "question": name}],
        "seen": [{"id": f"{name}:seen", "set": "seen", "task": name, "references": [name], "question": name}],
    } for name in chain.TASKS]
    out = tmp_path / "bucket_delta_R"
    meta = dict(protocol=chain.CHAIN_PROTOCOL, method="bucket_delta", arm="R", step=chain.ENDPOINT_STEP,
                inputs_content_sha256=runner.INPUTS,
                checkpoint_sha256=chain.CHECKPOINT_SHA256["bucket_delta", "R"],
                code_sha256={"chain.py": "older_source_digest"}, max_new_tokens=4, fast_paths={})
    with ChainStore(out, meta, tasks, stage_probes=chain.stage_probes, score=chain.score,
                    summarize=chain.summarize, payload_sha256=chain.payload_sha256,
                    publish_json=chain.publish_json) as store:
        for stage in range(chain.STAGES):
            assert not store.prepare(stage)
            if stage:
                state_path = out / f"stage_{stage}" / "state.pt"
                payload = {"schema": BUCKET_DELTA_SCHEMA, "rows": [],
                           "matrix": torch.zeros(1), "counters": {"write_blocks": stage}}
                torch.save(payload, state_path)
                digest = chain.payload_sha256(payload)
                store.save_state(stage, {
                    "stage": stage, "task": tasks[stage - 1]["task"], "writes": 1, "source_chunks": 1,
                    "state_file_sha256": file_sha256(state_path), "state_content_sha256": digest,
                    "statistics": {"write_blocks": stage, "rows": 0, "pruned_rows": 0}})
            else:
                digest = "0" * 64
            rows = []
            for probe in chain.stage_probes(tasks, stage):
                row = {**probe, "stage": stage, "token_ids": [1], "generated_tokens": 1, "completed": True,
                       "text": probe["task"], "prompt_hits": 0, "prompt_tokens": 1, "generated_hits": 0}
                row.update(chain.score("R", row, row["references"]))
                rows.append(row)
            pred_path = out / f"stage_{stage}" / "predictions.jsonl"
            pred_path.write_bytes(b"".join(chain.canonical(r) + b"\n" for r in rows))
            store.commit(stage, {
                "stage": stage, "written_tasks": [t["task"] for t in tasks[:stage]],
                "state_before_sha256": digest, "state_after_sha256": digest,
                "scores": chain.summarize(rows), "predictions_sha256": file_sha256(pred_path)})
        chain.publish_json(out / "final_summary.json", chain.final_summary(out, store.verify()))

    run_record, seals = runner.verify_source(chain, tmp_path, "bucket_delta", {"content": {"tasks": tasks}})
    assert run_record["code_sha256"] == {"chain.py": "older_source_digest"}
    assert len(seals) == chain.STAGES
    monkeypatch.setitem(chain.CHECKPOINT_SHA256, ("bucket_delta", "R"), "wrong_checkpoint")
    with pytest.raises(ValueError, match="source chain identity mismatch"):
        runner.verify_source(chain, tmp_path, "bucket_delta", {"content": {"tasks": tasks}})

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

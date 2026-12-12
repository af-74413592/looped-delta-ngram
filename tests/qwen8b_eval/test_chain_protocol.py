"""Regressions for the historical endpoints, probe order and read/write counters."""
from collections import Counter
import hashlib
import json
from unittest.mock import patch

import pytest
import torch

import test_chain_cpu as tiny
from test_chain_cpu import inputs, single_thread, tokenizer
from looped_delta_ngram.qwen8b.evaluation import chain, fast_paths
from looped_delta_ngram.qwen8b.evaluation.compat.chain_format import BUCKET_PREPARATION_SCHEMAS


def test_source_identity_covers_installed_package_and_driver_files(tmp_path, monkeypatch):
    """Track changes in dependencies and driver files in a relocated package."""
    package = tmp_path / "looped_delta_ngram"
    driver = package / "qwen8b" / "evaluation"
    driver.mkdir(parents=True)
    names = ("chain.py", "fast_paths.py", "prepare_inputs.py", "chain_storage.py")
    for name in names:
        (driver / name).write_bytes(name.encode())
    monkeypatch.setattr(chain, "HERE", driver)
    before = chain.code_sha256()
    assert set(before) == {"looped_delta_ngram", *names}
    assert all(before[name] == hashlib.sha256(name.encode()).hexdigest() for name in names)
    dependency = package / "common.py"
    dependency.write_bytes(b"pass")
    after = chain.code_sha256()
    assert after["looped_delta_ngram"] != before["looped_delta_ngram"]
    assert all(after[name] == before[name] for name in names)
    unrelated = package / "qwen38" / "unrelated.py"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"x = 1\n")
    assert chain.code_sha256() == after
    (driver / "chain.py").write_bytes(b"changed")
    modified = chain.code_sha256()
    assert modified["chain.py"] != after["chain.py"]
    assert modified["looped_delta_ngram"] != after["looped_delta_ngram"]


def test_cli_rejects_different_population_before_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(chain, "load_inputs", lambda path: {"content_sha256": "different"})
    with pytest.raises(ValueError, match="pinned sha256"):
        chain.main(["--method", "mean_slot", "--device", "cpu", "--checkpoint", "unused",
                    "--run-dir", "unused", "--inputs", "unused", "--inputs-sha256", "expected",
                    "--out", str(tmp_path / "unstarted")])
    assert not (tmp_path / "unstarted").exists()


def test_trial_receipts_must_match(tmp_path):
    identity = {"arm": "R", "step": chain.ENDPOINT_STEP, "inputs_content_sha256": "fixture",
                "code_sha256": chain.code_sha256()}
    for method in ("mean_slot", "bucket_delta"):
        trial = {"method": method, "empty_tokens": [20, 42], "empty_completed": True,
                 "resumed_writes": 65, "identity": identity}
        path = tmp_path / f"{method}.ready.json"
        chain.publish_json(path, trial)
    chain.check_trial_pair(tmp_path)
    chain.publish_json(path, {**trial, "identity": {**identity, "code_sha256": "edited"}})
    chain.check_trial_pair(tmp_path)
    for key in ("arm", "inputs_content_sha256", "step"):
        chain.publish_json(path, {**trial, "identity": {**identity, key: "wrong"}})
        with pytest.raises(RuntimeError, match="worker identity differs: " + key):
            chain.check_trial_pair(tmp_path)
    chain.publish_json(path, {**trial, "empty_tokens": [20, 43]})
    with pytest.raises(RuntimeError, match="empty-memory trial differs"):
        chain.check_trial_pair(tmp_path)


def test_cli_receipts_match_the_launcher_contract(inputs, tokenizer, tmp_path, monkeypatch):
    """Use CPU models to exercise paired preflight and the CLI receipt writer."""
    docs = tiny.texts(inputs, 0, 200)
    starts = []
    monkeypatch.setattr(chain, "run_chain", lambda *args, **kwargs: starts.append(kwargs["metadata"]))
    # Stand in for the second worker until its real receipt is available.
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "go").touch()
    check = chain.check_trial_pair
    monkeypatch.setattr(chain, "check_trial_pair", lambda path: check(path) if starts else None)
    for method in ("mean_slot", "bucket_delta"):
        mean = method == "mean_slot"
        runner = (tiny.tiny_mean_slot if mean else tiny.tiny_bucket)(tokenizer, docs)
        # Share the empty-memory response only. The two tiny backbones use different seeds.
        trial = {"method": method, "empty_tokens": [20, 42], "empty_completed": True, "resumed_writes": 65}
        monkeypatch.setattr(chain, "hardware_trial", lambda *_: trial)
        identity = {"step": chain.ENDPOINT_STEP, "checkpoint_sha256": chain.CHECKPOINT_SHA256[method, "R"]}
        monkeypatch.setattr(chain, "load_" + method, lambda *a, **kw: (runner, identity))
        chain.main(["--method", method, "--device", "cpu", "--native", "--checkpoint", "unused",
                    "--run-dir" if mean else "--prepared", "unused", "--inputs", str(tiny.external_path("CHAIN_INPUTS")),
                    "--inputs-sha256", inputs["content_sha256"], "--out", str(tmp_path / method),
                    "--gate", str(gate)])
        assert json.loads((gate / f"{method}.ready.json").read_bytes())["identity"] == starts[-1]
    assert len(starts) == 2
    check(gate)


@pytest.mark.parametrize("arm", ["R", "X"])
def test_original_preparation_reaches_checked_endpoint(arm, tmp_path):
    archived = tiny.external_path("CHAIN_PREPARED_DIR") / f"prepared_formal_{arm}.json"
    record = json.loads(archived.read_bytes())
    assert record["schema"] in BUCKET_PREPARATION_SCHEMAS
    # Reach the genuine digest check without consulting any private weight files.
    wrong = tmp_path / "invalid.pt"
    wrong.write_bytes(b"incorrect checkpoint")
    with pytest.raises(ValueError, match="incorrect Bucket-Delta endpoint file"):
        chain.load_bucket_delta(archived, wrong, device="cpu", arm=arm)
    for change in ({"schema": "unknown"}, {"contract_sha256": "0" * 64},
                   {"contract": {**record["contract"], "different": True}}):
        invalid = tmp_path / "invalid.json"
        invalid.write_text(json.dumps({**record, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match="unexpected Bucket-Delta preparation"):
            chain.load_bucket_delta(invalid, wrong, device="cpu", arm=arm)
    with pytest.raises(ValueError, match="unexpected Bucket-Delta preparation"):
        chain.load_bucket_delta(archived, wrong, device="cpu", arm="X" if arm == "R" else "R")


def test_full_probe_schedule():
    # Keep the full population size even when the external release is unavailable.
    tasks = [{"task": name, **{
        group: [{"task": name, "id": f"{group}:{name}:{i}", "set": group} for i in range(64)]
        for group in ("test", "seen")
    }} for name in chain.TASKS]
    stages = [chain.stage_probes(tasks, i) for i in range(8)]
    assert sum(map(len, stages)) == 6208
    for stage, probes in enumerate(stages):
        assert Counter(p["set"] for p in probes) == Counter(
            test=448, seen=64 * (stage or 7), pre=64 if 0 < stage < 7 else 0)
        assert len({p["id"] for p in probes}) == len(probes)
    for index, task in enumerate(tasks):
        before = [p for p in stages[index] if p["task"] == task["task"]
                  and p["set"] == ("pre" if index else "seen")]
        after = [p for p in stages[index + 1] if p["task"] == task["task"] and p["set"] == "seen"]
        assert len(before) == 64
        assert [{**p, "set": "seen"} for p in before] == after == task["seen"]


def test_independent_score_columns():
    malformed = {"text": "Answer: bad\nAnswer: good\nextra", "completed": True}
    row = chain.score("R", malformed, ["good"])
    assert row["exact"] and not row["valid_exact"] and not row["raw_exact"]
    truncated = chain.score("R", {"text": "good", "completed": False}, ["good"])
    assert truncated["truncated"] and truncated["raw_exact"] and not truncated["exact"]


def test_cumulative_mean_pruning_across_resume(inputs, tokenizer, tmp_path):
    docs = tiny.texts(inputs, 0, 200)
    writes = 20  # The first ten writes fit the tiny writer's budget.
    small = tiny.mini_inputs(inputs, sources=writes, probes=1)
    counts = []
    for end in (1, 2):
        runner = tiny.tiny_mean_slot(tokenizer, docs)
        adapter = chain.MeanSlotChain(runner, max_new_tokens=1)
        fast = fast_paths.install_mean_slot(runner)
        write = adapter.write

        def observe(state, source):
            state = write(state, source)
            counts.append(state.last_budget["rows_before"] - state.last_budget["rows_after"])
            return state

        try:
            with patch.object(adapter, "write", new=observe):
                chain.run_chain(adapter, small, tmp_path, metadata={"fast_paths": fast},
                                stop_after_stage=end, echo=False)
        finally:
            fast_paths.uninstall_mean_slot(runner)
            runner.close()
        stats = json.loads((tmp_path / f"stage_{end}" / "state.json").read_bytes())["statistics"]
        assert len(counts) == writes * end
        assert stats["pruned_rows"] == sum(counts)
        assert stats["stage_pruned_rows"] == sum(counts[-writes:])
    assert sum(counts[:writes]) > 0


@pytest.mark.parametrize("terminate", [False, True])
def test_hits_only_count_tokens_consumed_by_the_model(inputs, tokenizer, terminate):
    docs = tiny.texts(inputs, 0, 200)
    runner = tiny.tiny_bucket(tokenizer, docs)
    adapter = chain.BucketDeltaChain(runner, max_new_tokens=2 if terminate else 1)
    state = adapter.write(adapter.empty(), docs[0])
    keys = {r: v.key for r, v in state.rows.items()}
    token = next(i for i in adapter.source_chunks(docs[0])[0]
                 if i != runner.backbone.eos and runner.memory.addressing.read_rows([i], keys)[0] is not None)
    predicted = iter([token, runner.backbone.eos])

    def logits(_hidden):
        current = next(predicted)
        z = torch.zeros(1, current + 1)
        z[0, current] = 1
        return z

    question = inputs["content"]["tasks"][0]["test"][0]["question"]
    sizes = []
    forward = runner._forward

    def record(state, current, **kwargs):
        # The prompt list grows in place as decoding continues.
        sizes.append(len(current))
        return forward(state, current, **kwargs)

    with patch.object(runner.backbone, "logits", new=logits), patch.object(runner, "_forward", new=record):
        row = adapter.generate(state, question)
    assert row["completed"] is terminate
    assert row["token_ids"] == [token]
    assert sum(sizes) == row["prompt_tokens"] + int(terminate)
    assert row["generated_hits"] == int(terminate)

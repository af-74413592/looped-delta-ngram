"""CPU integration with the actual chain stores and short slices of the real tasks."""
from __future__ import annotations

import json
import math

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import chain as c, drift, probe_data, prompts, runner as jobs
import test_chain_cpu as tiny
from test_chain_cpu import inputs, tokenizer, external_path


@pytest.fixture(scope="module", params=("mean_slot", "bucket_delta"))
def model(request, inputs, tokenizer):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    docs = tiny.texts(inputs, 0, 200)
    mean = request.param == "mean_slot"
    if mean:
        adapter = c.MeanSlotChain(tiny.tiny_mean_slot(tokenizer, docs), max_new_tokens=1)
        fast = c.fast_paths.install_mean_slot(adapter.runner)
    else:
        adapter = c.BucketDeltaChain(tiny.tiny_bucket(tokenizer, docs), max_new_tokens=1)
        fast = c.fast_paths.install_bucket_delta()
    try:
        yield adapter, jobs.FrozenForward(adapter), fast
    finally:
        if mean:
            c.fast_paths.uninstall_mean_slot(adapter.runner)
            adapter.runner.close()
        else:
            c.fast_paths.uninstall_bucket_delta()
        torch.set_num_threads(threads)


def _probes(all_probes):
    ids = {"test/algebra/1098.json", "test/intermediate_algebra/134.json", "HumanEval/45"}
    rows = [r for r in all_probes if r["id"] in ids]
    assert len(rows) == len(ids)
    return rows


def _shorten(forward, monkeypatch):
    original = forward.generate
    calls = []

    def generate(state, ids, **options):
        calls.append((ids, options.copy()))
        options["max_new_tokens"] = 2
        return original(state, ids, **options)

    monkeypatch.setattr(forward, "generate", generate)
    return calls


def _digests(folder):
    return {p.relative_to(folder).as_posix(): jobs.sha(p) for p in folder.rglob("*") if p.is_file()}


def test_source_drift_resume_and_answers(model, inputs, tmp_path, monkeypatch):
    adapter, forward, fast = model
    small = tiny.mini_inputs(inputs, sources=1, probes=1)
    source = tmp_path / "source"
    root = source / (adapter.method + "_R")
    monkeypatch.setattr(jobs, "INPUTS", small["content_sha256"])
    # Bind a synthetic identity only inside this temporary chain.
    monkeypatch.setitem(c.CHECKPOINT_SHA256, (adapter.method, "R"), "tiny")
    meta = dict(checkpoint="tiny.pt", checkpoint_sha256="tiny", code_sha256=c.code_sha256(),
                fast_paths=fast, step=c.ENDPOINT_STEP)
    c.run_chain(adapter, small, root, metadata=meta, echo=False)
    before = _digests(source)
    run, seals = jobs.verify_source(c, source, adapter.method, small)
    state_at = lambda i: jobs.load_state(adapter, root, i, seals)
    states = {i: state_at(i) for i in range(3)}
    frozen = {i: adapter.save(s) for i, s in states.items()}
    assert len(set(frozen.values())) == 3
    with pytest.raises(ValueError, match="wrong snapshot file"):
        jobs.load_state(adapter, root, 1, {1: seals[2]})
    tasks = small["content"]["tasks"][:2]
    all_probes = probe_data.load_probes(external_path("QWEN8B_DATA") / probe_data.PROBE_FOLDER)
    probes = _probes(all_probes)
    results = tmp_path / "results"
    identity = {"source_run": run, "seals": seals}
    journal = jobs.Journal(results, identity, c)
    original = drift.capture
    calls = []

    def interrupt(f, state, items):
        calls.append((adapter.save(state), items[0]["kind"]))
        if len(calls) == 6:
            raise InterruptedError("synthetic shutdown")
        return original(f, state, items)

    with monkeypatch.context() as patch:
        patch.setattr(drift, "capture", interrupt)
        with pytest.raises(InterruptedError):
            jobs.run_drift(adapter, forward, journal, tasks, probes, states.get, stages=range(3))
    assert journal.done("drift/F1/math") and not journal.done("drift/F1/code")
    partial = _digests(results)
    journal = jobs.Journal(results, identity, c)
    with monkeypatch.context() as patch:
        patch.setattr(drift, "capture", interrupt)
        stats = jobs.run_drift(adapter, forward, journal, tasks, probes, states.get, stages=range(3))
    assert len(calls) == 13 and calls[5] == calls[6] == (frozen[1], "code")
    assert len(stats) == 12
    assert all(jobs.sha(results / name) == sha for name, sha in partial.items())
    for row in stats:
        stage = row["stage"]
        learned = {"sme": 1, "nav": 2}.get(row["group"], 0)
        assert row["state_content_sha256"] == frozen[stage]
        assert row["reference_stage"] == (learned if stage >= learned else 0)
        m = row["metrics"]
        assert len(m["decoder_relative_rms"]) == 2
        assert m["token_nll"] > 0 and math.isfinite(m["question_nll"])
        if row["reference_stage"] == stage:
            assert m["mean_kl_ref_to_current"] == m["top1_flip_rate"] == 0
            assert m["delta_token_nll"] == m["head_relative_rms"] == 0
    ref = journal.get("drift/F1/math")
    expected = []
    for p in (p for p in probes if p["kind"] == "math"):
        ids = forward.tokenizer.encode(p["question"], add_special_tokens=True)
        gold = forward.tokenizer.encode(p["reference"], add_special_tokens=False)
        expected.append(forward.probe(states[1], ids, gold, positions=()))
    assert ref["metrics"]["token_nll"] == pytest.approx(
        sum(x["nll_sum"] for x in expected) / sum(x["target_tokens"] for x in expected))
    assert ref["metrics"]["question_nll"] == pytest.approx(sum(x["nll"] for x in expected) / 2)
    assert [row["target_tokens"] for row in ref["rows"]] == [r["target_tokens"] for r in expected]

    generations = _shorten(forward, monkeypatch)
    full = prompts.render_math(forward.tokenizer, prompts.math_items(all_probes))
    full += prompts.render_code(forward.tokenizer, all_probes)
    by_id = {q["id"]: q for q in full}
    rendered = {kind: [by_id[p["id"]] for p in probes if p["kind"] == kind] for kind in ("math", "code")}
    states[7] = state_at(7)
    frozen[7] = adapter.save(states[7])
    hashes = {f"F{s}": frozen[s] for s in (0, 7)}
    # This test uses two random math continuations, not the eight real pilot answers.
    monkeypatch.setattr(jobs, "check_pilot", lambda rows: None)
    answers = jobs.endpoints(adapter, forward, journal, rendered, states.get, run, hashes)
    assert len(answers) == 4 and len(generations) == 6
    for (ids, kw), probe in zip(generations, probes * 2, strict=True):
        assert ids == by_id[probe["id"]]["ids"]
        raw = forward.tokenizer.encode(probe["question"], add_special_tokens=True)
        assert (ids == raw) == (probe["kind"] == "code")
        assert kw["max_new_tokens"] == probe_data.MAX_NEW_TOKENS[probe["kind"]]
        assert tuple(kw["stop_strings"]) == probe_data.STOP_STRINGS[probe["kind"]]
        assert set(kw["stop_token_ids"]) == {151643, 151645}
    for answer in answers:
        path = results / f"answers/F{answer['stage']}/{answer['suite']}/trace.jsonl"
        assert answer["trace_sha256"] == jobs.sha(path)
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert [r["task_id"] for r in records] == [p["id"] for p in probes if p["kind"] == answer["suite"]]
        assert all("reference" not in r and "test" not in r for r in records)
    assert jobs.endpoints(adapter, forward, journal, rendered, states.get, run, hashes) == answers
    assert len(generations) == 6 and _digests(source) == before
    assert frozen == {i: adapter.save(s) for i, s in states.items()}
    with pytest.raises(ValueError, match="cannot resume"):
        jobs.Journal(results, {"different": True}, c)
    (results / "drift/F0/math/reference.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="corrupt artifact"):
        journal.done("drift/F0/math")

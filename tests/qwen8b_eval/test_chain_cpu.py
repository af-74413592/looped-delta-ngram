"""CPU checks for the seven-task chain driver. Tiny random Qwen3 + the real Qwen3 tokenizer.

Never a scientific result: the tiny writers are random. The checks bind the
driver to the native code paths (continuation, fast paths, snapshots, resume).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import chain as chain_module, fast_paths
from looped_delta_ngram.qwen8b.evaluation.address_and_timing import texts, tiny_bucket, tiny_mean_slot
from looped_delta_ngram.qwen8b.evaluation.prepare_inputs import canonical, load_inputs


def external_path(name):
    path = os.environ.get(name)
    if not path:
        pytest.skip(f"set {name} to run this offline integration check")
    return Path(path)


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def inputs():
    return load_inputs(external_path("CHAIN_INPUTS"))


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(external_path("CHAIN_TOKENIZER"), local_files_only=True)


# --------------------------------------------------------------------------- state equality

def tensor_bytes(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def mean_state_digest(state):
    digest = hashlib.sha256()
    rows = sorted(state.delta)
    for name in ("counts", "row_keys", "row_caps", "scores", "masks"):
        assert sorted(getattr(state, name)) == rows, name
    for row in rows:
        digest.update(repr((row, state.row_keys[row], state.counts[row], state.row_caps[row])).encode())
        for name in ("delta", "scores", "masks"):
            value = getattr(state, name)[row]
            digest.update(repr((name, str(value.dtype), tuple(value.shape))).encode() + tensor_bytes(value))
    digest.update(repr((sorted(state.commits.items()), sorted(state.events.items()), state.collision_replacements,
                        state.collision_dropped_events, sorted(state.last_budget.items()))).encode())
    return digest.hexdigest()


def bucket_state_digest(state):
    digest = hashlib.sha256()
    for row in sorted(state.rows):
        item = state.rows[row]
        digest.update(repr((row, item.key, item.blocks, item.cap, item.frequency)).encode())
        for name in ("matrix", "score", "mask", "occupancy", "mean", "event_counts"):
            value = getattr(item, name)
            digest.update(repr((name, str(value.dtype), tuple(value.shape))).encode() + tensor_bytes(value))
    digest.update(repr((state.write_blocks, state.events, state.collision_dropped, state.collision_replacements,
                        state.pruned_rows)).encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------- tests

def test_inputs_one_block_per_row(inputs, tokenizer):
    from looped_delta_ngram.common.text import tokenize_source_blocks
    content = inputs["content"]
    assert [t["task"] for t in content["tasks"]] == list(chain_module.TASKS)
    lengths = []
    for task in content["tasks"]:
        assert len(task["sources"]) == 5000 and len(task["test"]) == 64 and len(task["seen"]) == 64
        texts_ = {s["text"] for s in task["sources"]}
        for probe in task["test"] + task["seen"]:
            assert "Answer:" not in probe["question"] and probe["references"]
        for probe in task["seen"]:
            assert probe["question"] + "\nAnswer: " + probe["target"] in texts_
        for probe in task["test"]:
            assert probe["question"] + "\nAnswer: " + probe["target"] not in texts_
        for source in task["sources"]:
            chunks = tokenize_source_blocks(tokenizer, [source["text"]])
            assert len(chunks) == 1
            lengths.append(len(chunks[0]))
    print("source tokens: min", min(lengths), "max", max(lengths), "mean", sum(lengths) / len(lengths))
    assert max(lengths) <= 128


def test_mean_slot_continuation_equals_native(inputs, tokenizer):
    docs = texts(inputs, 0, 200)
    runner = tiny_mean_slot(tokenizer, docs)
    chain = chain_module.MeanSlotChain(runner, max_new_tokens=4)
    first, second = texts(inputs, 0, 25), texts(inputs, 1, 25)
    with torch.no_grad():
        native = runner.write_blocks([ids for text in first + second for ids in chain.source_chunks(text)])
    state = chain.empty()
    for text in first:
        state = chain.write(state, text)
    for text in second:
        state = chain.write(state, text)
    assert mean_state_digest(state) == mean_state_digest(native)
    runner.close()


def test_mean_slot_fast_paths_are_exact(inputs, tokenizer):
    docs = texts(inputs, 0, 200)
    sources = texts(inputs, 0, 70) + texts(inputs, 1, 50)
    questions = [p["question"] for p in inputs["content"]["tasks"][0]["seen"][:2]] + \
                [inputs["content"]["tasks"][1]["test"][0]["question"]]
    native_runner, fast_runner = tiny_mean_slot(tokenizer, docs), tiny_mean_slot(tokenizer, docs)
    native, fast = chain_module.MeanSlotChain(native_runner, max_new_tokens=6), \
        chain_module.MeanSlotChain(fast_runner, max_new_tokens=6)
    state, bound, pruned = native.empty(), 0, 0
    digests = []
    for text in sources:
        state = native.write(state, text)
        bound += bool(state.last_budget.get("bound"))
        pruned += state.last_budget["rows_before"] - state.last_budget["rows_after"]
        digests.append(mean_state_digest(state))
    native_out = [native.generate(state, q) for q in questions]
    assert bound > 0 and pruned > 0, "the budget must bind so the prune path is exercised"
    fast_paths.install_mean_slot(fast_runner)
    try:
        other = fast.empty()
        for text, expected in zip(sources, digests):
            other = fast.write(other, text)
            assert mean_state_digest(other) == expected
        fast_out = [fast.generate(other, q) for q in questions]
    finally:
        fast_paths.uninstall_mean_slot(fast_runner)
    assert fast_out == native_out
    native_runner.close()
    fast_runner.close()


def test_bucket_continuation_and_fast_replace_equal_native(inputs, tokenizer):
    docs = texts(inputs, 0, 200)
    first, second = texts(inputs, 0, 40), texts(inputs, 1, 30)
    questions = [inputs["content"]["tasks"][0]["seen"][0]["question"], inputs["content"]["tasks"][1]["test"][0]["question"]]
    runner = tiny_bucket(tokenizer, docs)
    chain = chain_module.BucketDeltaChain(runner, max_new_tokens=6)
    with torch.no_grad():
        native = runner.write_sources(first + second)
    native_out = [chain.generate(native, q) for q in questions]
    assert native.pruned_rows > 0, "the budget must bind so the prune path is exercised"
    for install in (False, True):
        if install:
            fast_paths.install_bucket_delta()
        try:
            state = chain.empty()
            for text in first + second:
                state = chain.write(state, text)
            assert bucket_state_digest(state) == bucket_state_digest(native)
            assert [chain.generate(state, q) for q in questions] == native_out
        finally:
            fast_paths.uninstall_bucket_delta()


@pytest.mark.parametrize("method", ["mean_slot", "bucket_delta"])
def test_snapshot_round_trip(inputs, tokenizer, tmp_path, method):
    docs = texts(inputs, 0, 200)
    first, second = texts(inputs, 0, 30), texts(inputs, 2, 20)
    question = inputs["content"]["tasks"][2]["test"][0]["question"]
    if method == "mean_slot":
        runner = tiny_mean_slot(tokenizer, docs)
        chain, digest = chain_module.MeanSlotChain(runner, max_new_tokens=6), mean_state_digest
    else:
        runner = tiny_bucket(tokenizer, docs)
        chain, digest = chain_module.BucketDeltaChain(runner, max_new_tokens=6), bucket_state_digest
    state = chain.empty()
    for text in first:
        state = chain.write(state, text)
    chain.save(state, tmp_path / "state.pt")
    loaded = chain.load(tmp_path / "state.pt")
    if method == "mean_slot":
        # Diagnostics lists are not part of the snapshot; they never enter the arithmetic.
        state.cap_observations, state.beta_values = [], {"D1": [], "D2": [], "D3": []}
    assert digest(loaded) == digest(state)
    assert chain.generate(loaded, question) == chain.generate(state, question)
    for text in second:
        state, loaded = chain.write(state, text), chain.write(loaded, text)
    assert digest(loaded) == digest(state)
    assert chain.generate(loaded, question) == chain.generate(state, question)


def mini_inputs(inputs, sources=6, probes=2):
    content = copy.deepcopy(inputs["content"])
    for task in content["tasks"]:
        task["sources"] = task["sources"][:sources]
        task["test"] = task["test"][:probes]
        task["seen"] = task["seen"][:probes]
    return {"content": content, "content_sha256": hashlib.sha256(canonical(content)).hexdigest()}


def read_outputs(out):
    result = {}
    for stage in range(chain_module.STAGES):
        rows = [json.loads(line) for line in (out / f"stage_{stage}" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        result[stage] = [{k: v for k, v in row.items() if k != "seconds"} for row in rows]
        summary = json.loads((out / f"stage_{stage}" / "summary.json").read_text(encoding="utf-8"))
        result[f"scores_{stage}"] = summary["scores"]
        if stage:
            state = json.loads((out / f"stage_{stage}" / "state.json").read_text(encoding="utf-8"))
            result[f"state_{stage}"] = state["state_content_sha256"]
    return result


@pytest.mark.parametrize("method", ["mean_slot", "bucket_delta"])
def test_end_to_end_resume_matches_uninterrupted(inputs, tokenizer, tmp_path, method):
    small = mini_inputs(inputs)
    docs = texts(inputs, 0, 200)

    def build():
        if method == "mean_slot":
            runner = tiny_mean_slot(tokenizer, docs)
            fast = fast_paths.install_mean_slot(runner)
            return chain_module.MeanSlotChain(runner, max_new_tokens=3), fast
        runner = tiny_bucket(tokenizer, docs)
        return chain_module.BucketDeltaChain(runner, max_new_tokens=3), fast_paths.install_bucket_delta()

    try:
        chain, fast = build()
        meta = {"checkpoint_sha256": "tiny", "fast_paths": fast, "code_sha256": "tiny"}
        whole = chain_module.run_chain(chain, small, tmp_path / "whole", metadata=meta, echo=False)
        chain, _ = build()
        assert chain_module.run_chain(chain, small, tmp_path / "split", metadata=meta, echo=False,
                                      stop_after_stage=3) is None
        (tmp_path / "split" / "stage_4").mkdir()  # a crashed, half-made stage is set aside
        chain, _ = build()
        resumed = chain_module.run_chain(chain, small, tmp_path / "split", metadata=meta, echo=False)
    finally:
        if method == "mean_slot":
            fast_paths.uninstall_mean_slot(chain.runner)
        else:
            fast_paths.uninstall_bucket_delta()
    assert read_outputs(tmp_path / "whole") == read_outputs(tmp_path / "split")
    assert whole["triangle"] == resumed["triangle"]
    assert list((tmp_path / "split").glob("stage_4.incomplete.*"))
    first = json.loads((tmp_path / "whole" / "stage_1" / "summary.json").read_text(encoding="utf-8"))
    assert first["scores"]["test"]["total"]["n"] == 14 and first["scores"]["seen"]["total"]["n"] == 2
    zero = json.loads((tmp_path / "whole" / "stage_0" / "summary.json").read_text(encoding="utf-8"))
    assert zero["scores"]["seen"]["total"]["n"] == 14


def test_scoring_rules():
    gen = {"text": "Recall:\n Lemma: x\nAnswer: Čavgadin", "completed": True}
    assert chain_module.score("R", gen, ["Čavgadin"])["exact"] is True
    assert chain_module.score("R", gen, ["čavgadin"])["exact"] is False
    assert chain_module.score("R", gen, ["čavgadin"])["normalized_em"] is True
    assert chain_module.score("R", {**gen, "completed": False}, ["Čavgadin"])["exact"] is False
    decomposed = {"text": "Answer: C\u030cavgadin", "completed": True}
    assert chain_module.score("R", decomposed, ["\u010cavgadin"])["exact"] is True
    bare = {"text": "boadnji", "completed": True}
    assert chain_module.score("R", bare, ["boadnji"])["exact"] is True

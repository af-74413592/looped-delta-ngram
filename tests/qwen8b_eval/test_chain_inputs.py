"""CPU-only tests for release validation, address lifetimes and synthetic prefill."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import address_and_timing as replay
from looped_delta_ngram.qwen8b.evaluation import prepare_inputs as prep
from test_chain_cpu import external_path

EXPECTED = "77e9cef61dedb9d2b6f2cd8e98fd7df0fdfd338378f8e27c71dbb9d2bb7bbe14"


@pytest.fixture(scope="module")
def frozen():
    return prep.load_inputs(external_path("CHAIN_INPUTS"))


def test_frozen_content_is_unchanged(frozen):
    assert frozen["content_sha256"] == EXPECTED
    assert hashlib.sha256(prep.canonical(frozen["content"])).hexdigest() == EXPECTED


@pytest.fixture(scope="module")
def release():
    return external_path("CHAIN_DATASET"), external_path("CHAIN_SEEN")


def test_rebuild_is_identical(release, frozen, tmp_path):
    dataset, seen = release
    output = tmp_path / "inputs" / "chain_inputs.json"
    args = ["--dataset", str(dataset), "--seen", str(seen), "--output", str(output)]
    prep.main(args)
    assert prep.load_inputs(output) == frozen
    assert output.read_bytes() == external_path("CHAIN_INPUTS").read_bytes()
    with pytest.raises(FileExistsError):
        prep.main(args)


@pytest.mark.parametrize("change", ["wrong_target", "duplicate", "wrong_order", "negative_index",
                                    "wrong_source_id", "wrong_protocol", "wrong_origin"])
def test_reject_reselected_or_relabelled_support(release, change):
    dataset, seen_path = release
    manifest = json.loads(seen_path.read_bytes())
    rows = manifest["records"]
    if change == "wrong_target":
        rows[0]["answers"] = ["incorrect"]
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "wrong_order":
        rows[1], rows[0] = rows[0], rows[1]
    elif change == "negative_index":
        rows[0]["source_row_index"] -= prep.TRAIN_PER_TASK
    elif change == "wrong_source_id":
        rows[0]["source_row_id"] = "sme:export-row:9999"
    elif change == "wrong_protocol":
        manifest["protocol"] = "other"
    elif change == "wrong_origin":
        manifest["sources"]["sme"]["raw_sha256"] = "0" * 64
    body = json.dumps(manifest).encode()
    fake_path = SimpleNamespace(read_text=lambda encoding: body.decode(encoding), open=lambda mode: io.BytesIO(body))
    with pytest.raises(ValueError, match="seen64"):
        prep.build(dataset, fake_path)


@pytest.mark.parametrize("change", ["heldout_lemma", "extra_answer", "wrong_source_index", "duplicate_id"])
def test_rehashed_content_must_still_obey_protocol(frozen, change, monkeypatch):
    payload = copy.deepcopy(frozen)
    task = payload["content"]["tasks"][0]
    if change == "heldout_lemma":
        probe = task["test"][0]
        old, new = prep._lemma(probe["question"]), prep._lemma(task["sources"][0]["text"])
        probe["question"] = probe["question"].replace("\nLemma: " + old, "\nLemma: " + new)
    elif change == "extra_answer":
        task["seen"][0]["references"].append("wrong")
    elif change == "wrong_source_index":
        task["seen"][0]["source_index"] -= prep.TRAIN_PER_TASK
    elif change == "duplicate_id":
        task["seen"][1]["id"] = task["seen"][0]["id"]
    payload["content_sha256"] = hashlib.sha256(prep.canonical(payload["content"])).hexdigest()
    encoded = json.dumps(payload, ensure_ascii=False)
    monkeypatch.setattr(prep, "Path", lambda _: SimpleNamespace(read_text=lambda encoding: encoded))
    with pytest.raises(ValueError, match="held-out lemma|seen64|duplicate"):
        prep.load_inputs("mutated-input.json")


def test_replacement_and_rebirth_within_one_task(monkeypatch):
    from looped_delta_ngram.common.addressing import ExactAddressing
    # a/b collide, c/d collide, and an uninterrupted same-key rewrite of e survives.
    buckets = dict(a=1, b=1, c=2, d=2, e=3)
    monkeypatch.setattr(ExactAddressing, "hash_key", lambda self, key: buckets[key[0]])
    tokenizer = SimpleNamespace(encode=lambda s, **kwargs: [ord(s.strip())],
                                convert_ids_to_tokens=chr, apply_chat_template=lambda *a, **kw: "e")

    def task(name, letters):
        return {"task": name, "sources": [{"text": c} for c in letters],
                "test": [{"question": "e"}], "seen": [{"question": "e"}]}

    inputs = {"content": {"tasks": [task("one", "abce"), task("two", "adce")]}}
    stages, _ = replay.simulate(inputs, tokenizer)
    assert stages[0]["task_pair_lifetimes"]["one"]["continuous_rate"] == 1.
    assert stages[1]["survival_of_task_pairs"]["one"] == .75
    assert stages[1]["task_pair_lifetimes"]["one"] == {
        "written_pairs": 4, "alive_at_task_end": 3, "present_now": 3,
        "continuous_since_task_end": 1, "continuous_rate": .3333,
        "reappeared_after_replacement": 1, "absent_at_task_end_now_present": 1}
    assert stages[1]["task_pair_lifetimes"]["two"]["continuous_since_task_end"] == 3


def test_timing_prefill_owns_compact_payloads():
    from looped_delta_ngram.qwen8b.bucket_delta.memory import MemoryState, RowState
    source = torch.arange(400.).view(100, 4)[0]
    row = RowState(("x",), source, 1, 1., .1, source[0], source[1], source, source, source)
    template = MemoryState(rows={(0, 1): row})
    memory = SimpleNamespace(config=SimpleNamespace(cap_max=1., cap_frequency_scale=.1), _frequency=lambda key: .1)
    chain = SimpleNamespace(runner=SimpleNamespace(memory=memory))
    state = replay.fill_bucket(chain, template, {(0, 2): ("y",), (0, 3): ("z",)})
    assert replay.fast_paths.bucket_storage_stats(state)["storage_ratio"] == 1.
    for field in ("matrix", "occupancy", "mean", "event_counts", "score", "mask"):
        a, b = (getattr(r, field) for r in state.rows.values())
        assert a.data_ptr() != b.data_ptr() and a.data_ptr() != getattr(row, field).data_ptr()
        assert torch.equal(a, b) and torch.equal(a, getattr(row, field))


def test_timing_reuses_the_same_initial_size():
    observations = []

    def write(state, text):
        observations.append(state)
        return state - 1

    replay.time_writes(SimpleNamespace(write=write), 5, ["a", "b", "c"])
    assert observations == [5, 5, 5]

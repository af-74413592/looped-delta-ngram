"""CPU-only storage fault injection. All files live in pytest's temporary tree."""
import json
import shutil

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import chain
from looped_delta_ngram.qwen8b.evaluation.chain_storage import ChainStore
from looped_delta_ngram.qwen8b.evaluation.compat.chain_format import BUCKET_DELTA_SCHEMA
from looped_delta_ngram.qwen8b.evaluation.prepare_inputs import file_sha256


def _task(name):
    def probe(kind):
        return {"id": f"{name}:{kind}", "set": kind, "task": name, "references": [name], "question": name}
    return {"task": name, "sources": [{"text": name}], "test": [probe("test")], "seen": [probe("seen")]}


TASKS = [_task("sme"), _task("nav")]


def _store(path, **fields):
    metadata = dict(method="bucket_delta", arm="R", checkpoint_sha256="local",
                    inputs_content_sha256="inputs", code_sha256={"chain": "fixture"},
                    torch="fixture", max_new_tokens=4, fast_paths={})
    metadata.update(fields)
    return ChainStore(path, metadata, TASKS, stage_probes=chain.stage_probes,
                      score=chain.score, summarize=chain.summarize,
                      payload_sha256=chain.payload_sha256, publish_json=chain.publish_json)


def _read(path):
    return json.loads(path.read_bytes())


def _save(store, stage, count=None):
    count = stage if count is None else count
    path = store.out / f"stage_{stage}" / "state.pt"
    payload = {"schema": BUCKET_DELTA_SCHEMA, "rows": [],
               "matrix": torch.arange(6, dtype=torch.float32), "counters": {"write_blocks": count}}
    torch.save(payload, path)
    digest = chain.payload_sha256(payload)
    store.save_state(stage, {"stage": stage, "task": TASKS[stage-1]["task"], "writes": 1, "source_chunks": 1,
                             "state_file_sha256": file_sha256(path), "state_content_sha256": digest,
                             "statistics": {"write_blocks": count, "rows": 0, "pruned_rows": 0}})
    return digest


def _summary(store, stage, digest, change=None):
    path = store.out / f"stage_{stage}" / "predictions.jsonl"
    rows = []
    for probe in chain.stage_probes(TASKS, stage):
        row = {**probe, "stage": stage, "token_ids": [1], "generated_tokens": 1, "completed": True,
               "text": probe["task"], "prompt_hits": 0, "prompt_tokens": 1, "generated_hits": 0}
        row.update(chain.score("R", row, row["references"]))
        rows.append(row)
    if change:
        change(rows)
    path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    return {"stage": stage, "written_tasks": [t["task"] for t in TASKS[:stage]],
            "state_before_sha256": digest, "state_after_sha256": digest, "scores": chain.summarize(rows),
            "predictions_sha256": file_sha256(path)}


def _complete(path, count=3):
    with _store(path) as store:
        for stage in range(count):
            assert not store.prepare(stage)
            digest = _save(store, stage) if stage else "0" * 64
            store.commit(stage, _summary(store, stage, digest))


def test_lock_and_exact_runtime_identity(tmp_path):
    with _store(tmp_path) as store:
        assert store.last == -1
        with pytest.raises(RuntimeError, match="lock"):
            with _store(tmp_path):
                pytest.fail("second writer acquired lock")
    for key in ("checkpoint_sha256", "torch", "arm", "max_new_tokens"):
        with pytest.raises(ValueError, match=key):
            with _store(tmp_path, **{key: "different"}):
                pytest.fail("changed metadata accepted")
    with _store(tmp_path, code_sha256={"chain": "edited"}) as store:
        assert store.last == -1 and store.code_sha256_changed is True
    with _store(tmp_path) as store:
        assert store.last == -1 and store.code_sha256_changed is False


def test_refuse_orphan_data_and_legacy_run(tmp_path):
    _complete(tmp_path, 1)
    record = tmp_path / "run.json"
    original = _read(record)
    record.rename(tmp_path / "previous.json")
    with pytest.raises(ValueError, match="missing run.json"):
        with _store(tmp_path):
            pytest.fail("adopted an orphan directory")
    assert not record.exists()
    del original["chain_run_id"]
    chain.publish_json(record, original)
    with pytest.raises(ValueError, match="identity"):
        with _store(tmp_path):
            pytest.fail("adopted an unbound run")


def test_stage_zero_restart_and_partial_evaluation(tmp_path):
    _complete(tmp_path, 1)
    with _store(tmp_path) as store:
        assert store.last == 0 and not store.prepare(1)
        digest = _save(store, 1)
        (tmp_path / "stage_1/predictions.jsonl").write_bytes(b"partial")
        (tmp_path / "stage_1/summary.json").write_bytes(b"earlier")
    with _store(tmp_path) as store:
        assert store.last == 0 and store.prepare(1)
        [archive] = list(tmp_path.glob("stage_1.incomplete.*"))
        assert (archive / "predictions.jsonl").read_bytes() == b"partial"
        assert (archive / "summary.json").read_bytes() == b"earlier"
        assert not (tmp_path / "stage_1/predictions.jsonl").exists()
        store.commit(1, _summary(store, 1, digest))
        assert not store.prepare(2)
        (tmp_path / "stage_2/state.pt").write_bytes(b"incomplete")
    with _store(tmp_path) as store:
        assert store.last == 1 and not store.prepare(2)
        [archive] = list(tmp_path.glob("stage_2.incomplete.*"))
        assert (archive / "state.pt").read_bytes() == b"incomplete"
        digest = _save(store, 2)
        store.commit(2, _summary(store, 2, digest))
        assert len(store.verify()) == 3
    with _store(tmp_path) as store:
        assert store.last == 2
        assert _read(tmp_path/"stage_2/done.json")["previous_done_sha256"] == file_sha256(tmp_path/"stage_1/done.json")


@pytest.mark.parametrize("damage", ["swap_pt", "receipt", "wrong_summary", "bad_done", "empty_predictions",
                                    "gap", "interrupted_state", "different_run", "broken_parent"])
def test_reject_corrupt_prefix(tmp_path, damage):
    _complete(tmp_path)
    tail = tmp_path / "stage_2"
    if damage in ("swap_pt", "interrupted_state"):
        if damage == "interrupted_state":
            (tail / "done.json").rename(tail / "interrupted")
        shutil.copyfile(tmp_path/"stage_1/state.pt", tail/"state.pt")
    if damage == "receipt":
        receipt = _read(tail / "state.json")
        receipt["statistics"]["pruned_rows"] = 42
        chain.publish_json(tail / "state.json", receipt)
    if damage == "wrong_summary":
        summary = _read(tail / "summary.json")
        summary["scores"]["test"]["total"]["exact"] = 777
        chain.publish_json(tail / "summary.json", summary)
    if damage == "bad_done":
        chain.publish_json(tail / "done.json", {})
    if damage == "empty_predictions":
        (tail / "predictions.jsonl").write_bytes(b"")
    if damage == "gap":
        (tmp_path / "stage_1").rename(tmp_path / "detached")
    if damage == "different_run":
        run = _read(tmp_path / "run.json")
        run["chain_run_id"] = "another"
        chain.publish_json(tmp_path / "run.json", run)
    if damage == "broken_parent":
        (tmp_path/"stage_1/done.json").rename(tmp_path/"stage_1/pending")
    with pytest.raises(ValueError):
        with _store(tmp_path):
            pytest.fail("corrupt prefix admitted")


@pytest.mark.parametrize("field,value", [("id", "alien"), ("task", "bogus"), ("references", ["bad"]),
                                         ("set", "bogus"), ("exact", False), ("generated_tokens", 3)])
def test_reject_wrong_probe_or_score_even_when_hash_and_summary_match(tmp_path, field, value):
    with _store(tmp_path) as store:
        store.prepare(0)
        summary = _summary(store, 0, "0"*64, lambda rows: rows[0].update({field: value}))
        with pytest.raises(ValueError, match=field):
            store.commit(0, summary)
    assert not (tmp_path / "stage_0/done.json").exists()


def test_reject_wrong_write_count_and_evaluation_mutation(tmp_path):
    _complete(tmp_path, 1)
    with _store(tmp_path) as store:
        store.prepare(1)
        with pytest.raises(ValueError, match="write_blocks"):
            _save(store, 1, count=0)
        assert not (tmp_path/"stage_1/state.json").exists()
        digest = _save(store, 1)
        summary = _summary(store, 1, digest)
        summary["state_after_sha256"] = "a" * 64
        with pytest.raises(ValueError, match="changed memory"):
            store.commit(1, summary)
        summary["state_before_sha256"] = summary["state_after_sha256"]
        with pytest.raises(ValueError, match="state_before_sha256"):
            store.commit(1, summary)
    assert not (tmp_path/"stage_1/done.json").exists()

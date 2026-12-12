"""Native question, journal, world isolation and offline LoCoMo grading checks."""
import gzip
import json

import pytest
import torch

from looped_delta_ngram.common.text import question_prompt, tokenize_source_blocks
from looped_delta_ngram.qwen8b.evaluation import chain, locomo as lm
from looped_delta_ngram.qwen8b.evaluation.forward import FrozenForward
from looped_delta_ngram.qwen8b.evaluation.journal import Journal, read, sha
from looped_delta_ngram.qwen8b.evaluation.locomo_data import render_conversation
from test_chain_cpu import external_path, inputs, single_thread, tokenizer, texts, tiny_bucket, tiny_mean_slot


def test_source_isolation_and_checksum(tmp_path):
    raw = {"session_1_date_time": "Monday", "session_1": [
        dict(speaker="Alice", text="yesterday", blip_caption="green trees", summary="LEAK")],
        "qa": "LEAK", "session_summary": "LEAK"}
    assert render_conversation(raw) == "Session 1 | Date: Monday\nAlice: yesterday [Image caption: green trees]\n\n"
    with pytest.raises(ValueError, match="nonconsecutive"):
        render_conversation({"session_2": []})
    path = tmp_path / "changed.json"
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="checksum"):
        lm.load_locomo(path)


def test_reject_unsupported_conditions(tmp_path):
    for tags in ((), ("self", "self"), ("unregistered",)):
        with pytest.raises(ValueError, match="distinct R"):
            lm._check_job(tmp_path, [], tags)


def test_question_isolation(tokenizer):
    data = lm.load_locomo(external_path("LOCOMO_DATA"))
    prompts = lm.prompt_set(tokenizer, data)
    assert lm.CONDITIONS == ("self", "empty", "donor") and len(prompts) == 1986
    q = data[0]["questions"][0]
    text = tokenizer.decode(prompts[q["id"]]["ids"], skip_special_tokens=False)
    assert text == question_prompt(tokenizer, q["question"], arm="R")
    assert q["question"] + "<|im_end|>" in text
    data[0]["rendered"] = "other conversation"
    q.update(category=5, refs=["never injected"], foil="never injected")
    assert lm.prompt_set(tokenizer, data) == prompts
    with pytest.raises(ValueError, match="changed LoCoMo population"):
        lm._check_job(None, data, lm.CONDITIONS)


class Memory:
    """Persist only source digests. All QA takes place after ten separate writes."""

    method = "mean_slot"
    arm = "R"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.written = []

    def source_chunks(self, text):
        return tokenize_source_blocks(self.tokenizer, [text])

    def empty(self):
        return lm.sha_text("empty")

    def write(self, state, text):
        assert state == self.empty()
        self.written.append(text)
        self.blocks = len(self.source_chunks(text))
        return lm.sha_text(text)

    def save(self, state, path=None):
        if path:
            path.write_bytes(state.encode())
        return state

    def load(self, path):
        return path.read_bytes().decode()

    def statistics(self, state):
        return {"commits": {"D1": self.blocks}}


class Answers:
    """Use the real tokenizer and deterministic mock completions with unit losses."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []
        self.probes = 0
        self.text = "Recall:\nUnknown.\nAnswer: unknown"
        self.ids = tokenizer.encode(self.text, add_special_tokens=False)

    def answer(self, state, p, *, budget):
        assert budget == 256 and set(p) == {
            "id", "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "ids"}
        self.calls.append((p["id"], state))
        return dict(task_id=p["id"], completion=self.text, prompt_sha256=p["prompt_sha256"],
                    rendered_prompt_sha256=p["rendered_prompt_sha256"], input_ids_sha256=p["input_ids_sha256"],
                    token_ids=self.ids, prompt_tokens=len(p["ids"]), generated_tokens=len(self.ids),
                    completed=True, stopped_on_eos=True, truncated=False, stop_token_id=151645, stop_string=None)

    def probe(self, state, prompt_ids, ids, *, positions):
        assert not positions and ids[-1] != self.tokenizer.eos_token_id
        assert self.tokenizer.decode(ids).startswith("Answer: ")
        self.probes += 1
        return dict(token_nll=[1.] * len(ids), nll=1., nll_sum=float(len(ids)))


def test_complete_journal_and_export(tokenizer, tmp_path):
    pytest.importorskip("nltk")
    pytest.importorskip("regex")
    data = lm.load_locomo(external_path("LOCOMO_DATA"))
    model, f = Memory(tokenizer), Answers(tokenizer)
    src = dict(method=model.method, chain_run_id="fixture", arm=model.arm)
    meta = dict(source_run=src, locomo=lm.DATA_SHA256, donor=lm.DONOR_SHA256, prompts_sha256=lm.PIN,
                locomo_protocol=lm.PROTOCOL, state_content_sha256={"F0": model.empty()})
    root = tmp_path / "job"
    journal = Journal(root, meta, chain)
    records = lm.run_locomo(model, f, journal, data)
    assert len(records) == 30
    worlds = {c["id"]: lm.sha_text(c["rendered"]) for c in data}
    worlds[None] = model.empty()
    assert model.written == [c["rendered"] for c in data]
    assert f.calls == [(q["id"], worlds[src]) for tag in lm.CONDITIONS for c in data
                       for src in [{"self": c["id"], "donor": c["donor_id"]}.get(tag)] for q in c["questions"]]
    assert len(f.calls) == 5958 and f.probes == 4620
    assert lm.run_locomo(model, f, journal, data) == records
    assert len(f.calls) == 5958 and len(model.written) == 10 and f.probes == 4620

    folder = tmp_path / "grades"
    verification = lm.export_or_verify(root, folder, data, tokenizer)
    before = {path.name: path.stat().st_mtime_ns for path in folder.iterdir()}
    assert lm.export_or_verify(root, folder, data, tokenizer) == verification
    assert before == {path.name: path.stat().st_mtime_ns for path in folder.iterdir()}
    assert read(folder / "verification.json") == verification
    assert verification["n"] == 5958 and verification["eos"] == {"151645": 5958}
    for key, name in (("summary", "summary.json"), ("pairs", "paired.json"), ("questions", "questions.jsonl.gz")):
        assert verification[key] == sha(folder / name)
    native = read(folder / "summary.json")["native_R"]
    assert native["answer_nll_pairs"]["self-donor"]["ties"] == 1540
    assert native["nll_pairs"]["self-empty"]["ties"] == 1540
    assert native["metrics"]["adversarial"]["conditions"]["self"]["score_percent"] == 100
    pairs = read(folder / "paired.json")
    with gzip.open(folder / "questions.jsonl.gz", "rb") as stream:
        for pair, line in zip(pairs, stream, strict=True):
            entry = json.loads(line)
            assert all(entry[k] == v for k, v in pair.items())
            assert (entry["direct_nll"] is None) == (entry["category"] == 5)
    with pytest.raises(FileExistsError):
        lm.export_locomo(root, folder, data, tokenizer)
    # A locally recomputed checksum cannot turn edited text into a genuine prediction.
    questions = folder / "questions.jsonl.gz"
    with gzip.open(questions, "rb") as stream:
        lines = list(stream)
    lines[0] = (json.dumps(dict(json.loads(lines[0]), text="changed")) + "\n").encode()
    with gzip.open(questions, "wb") as stream:
        stream.writelines(lines)
    with pytest.raises(ValueError, match="export digest"):
        lm.export_or_verify(root, folder, data, tokenizer)
    chain.publish_json(folder / "verification.json", dict(verification, questions=sha(questions)))
    with pytest.raises(ValueError, match="question differs from the journal"):
        lm.export_or_verify(root, folder, data, tokenizer)
    chain.publish_json(folder / "verification.json", dict(verification, method="bucket_delta"))
    with pytest.raises(ValueError, match="wrong LoCoMo export identity"):
        lm.export_or_verify(root, folder, data, tokenizer)
    (root / "worlds" / data[0]["id"] / "state.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt artifact"):
        lm.grade_locomo(root, data, tokenizer)


@pytest.mark.parametrize("method", ["mean_slot", "bucket_delta"])
def test_snapshot_and_resume_tiny_qwen(inputs, tokenizer, method, monkeypatch, tmp_path):
    docs = texts(inputs, 0, 200)
    if method == "mean_slot":
        adapter = chain.MeanSlotChain(tiny_mean_slot(tokenizer, docs))
    else:
        adapter = chain.BucketDeltaChain(tiny_bucket(tokenizer, docs))
    try:
        f = FrozenForward(adapter)
        journal = Journal(tmp_path / "tiny", {"method": method}, chain)
        states = {None: adapter.save(adapter.empty())}
        for cid, text in zip(("a", "b"), docs[:2], strict=True):
            state, count = lm.write_world(adapter, text)
            path = journal.root / "worlds" / cid / "state.pt"
            path.parent.mkdir(parents=True)
            states[cid] = adapter.save(state, path)
            assert count == len(adapter.source_chunks(text))
        conv = dict(id="a", donor_id="b", questions=[
            dict(id="x", question="Where?", conversation_id="a", category=4, refs=["Paris"]),
            dict(id="y", question="Who?", conversation_id="a", category=5, refs=[])])
        prompts = {q["id"]: lm.render(tokenizer, q["id"], q["question"]) for q in conv["questions"]}
        script, calls = [], []
        original, native = f._logits, f.answer

        def logits(hidden):
            if not script:
                return original(hidden)
            output = torch.zeros(151936)
            output[script.pop(0)] = 1
            return output

        def answer(state, p, *, budget):
            assert budget == 256 and not script and "refs" not in p
            script.extend(f.ids("Recall:\n Stored detail\nAnswer: unknown") + [151643])
            calls.append(p["id"])
            return native(state, p, budget=budget)

        monkeypatch.setattr(f, "_logits", logits)
        monkeypatch.setattr(f, "answer", answer)
        for tag in lm.CONDITIONS:
            for _ in range(2):
                result = lm.collect(adapter, f, journal, states, conv, tag, prompts)
            entry = journal.get(result["key"])
            one, two = entry["rows"]
            assert one["completed"] and one["stop_token_id"] == 151643 and one["answer_nll"] > 0
            assert "nll" not in two
        assert calls == ["x", "y"] * 3
        with pytest.raises(ValueError, match="wrong world"):
            lm.collect(adapter, f, journal, dict(states, a="bad"), conv, "self", prompts)
    finally:
        if hasattr(adapter.runner, "close"):
            adapter.runner.close()


def test_partial_resume_and_stop_validation(tokenizer, monkeypatch, tmp_path):
    journal = Journal(tmp_path / "partial", {"fixture": True}, chain)
    model, f = Memory(tokenizer), Answers(tokenizer)
    questions = [dict(id=str(i), conversation_id="a", category=5, question="Who?", refs=[]) for i in range(17)]
    conv = dict(id="a", donor_id="b", questions=questions)
    prompts = {q["id"]: lm.render(tokenizer, q["id"], q["question"]) for q in questions}
    normal = f.answer

    def interrupted(state, p, *, budget):
        if p["id"] == "16":
            raise RuntimeError("interrupted")
        return normal(state, p, budget=budget)

    args = model, f, journal, {None: model.empty()}, conv, "empty", prompts
    with monkeypatch.context() as patch:
        patch.setattr(f, "answer", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            lm.collect(*args)
    assert len(f.calls) == 16
    record = lm.collect(*args)
    assert len(f.calls) == 17 and f.probes == 0
    row = journal.get(record["key"])["rows"][0]
    for changed in (dict(stop_token_id=1), dict(completed=False), dict(text="other"),
                    dict(answer_tokens=1), dict(prompt_sha256="wrong")):
        with pytest.raises(ValueError):
            lm.validate_row(dict(row, **changed), questions[0], "empty", prompts["0"], tokenizer)

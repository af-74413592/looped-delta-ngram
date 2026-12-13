"""CPU checks for both readers' endpoint prompts and paired score publication."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from looped_delta_ngram.evaluation import endpoints as ep, grading
from looped_delta_ngram.qwen8b.evaluation import probe_data as pd, prompts
from looped_delta_ngram.qwen8b.evaluation.journal import hash_value, read, sha


class Tokenizer:
    """Give the test tokenizer two EOS markers unrelated to either real model."""
    eos_token_id = 800
    symbols = {"<|im_end|>": 800, "<|endoftext|>": 900}

    def convert_tokens_to_ids(self, text):
        return self.symbols[text]

    def encode(self, text, *, add_special_tokens):
        if text in self.symbols:
            return [self.symbols[text]]
        return [len(text)] if add_special_tokens else [len(text), self.eos_token_id, 27]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n" + ep.END


STOPS = [800, 900]
JOB = "a"*64


@pytest.fixture()
def probes(monkeypatch):
    records, grading_keys = [], {"math": {}, "code": {}}
    for kind, n in pd.COUNTS.items():
        for i in range(n):
            uid = f"{kind}/{i}"
            question = pd.MATH_PROMPT.format(problem=f"Question {i}") if kind == "math" else f"def f{i}():\n"
            records.append(dict(id=uid, question=question, prompt_sha256=ep.sha_text(question), kind=kind,
                                reference="hidden answer"))
            grading_keys[kind][uid] = dict(answer=str(i), prompt=question)
    monkeypatch.setattr(pd, "load_probes", lambda path: records)
    monkeypatch.setattr(pd, "load_grading", lambda kind, path: grading_keys[kind])
    return records


def test_protocol_uses_selected_tokenizer_and_never_renders_gold(probes):
    tokenizer = Tokenizer()
    for kind in ("code", "math"):
        settings = ep.protocol(kind, STOPS)
        assert settings["stop_token_ids"] == STOPS
        assert settings["max_new_tokens"] == pd.MAX_NEW_TOKENS[kind]
        assert settings["stop_strings"] == list(pd.STOP_STRINGS[kind])
        items = ep.render(tokenizer, probes, kind, STOPS)
        assert len(items) == pd.COUNTS[kind]
        for i, item in enumerate(items):
            assert set(item) == {"id", "ids", "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256"}
            text = ep.math_text(f"Question {i}") if kind == "math" else f"def f{i}():\n"
            assert item["rendered_prompt_sha256"] == ep.sha_text(text)
            assert item["ids"] == tokenizer.encode(text, add_special_tokens=kind == "code")
            assert item["input_ids_sha256"] == hash_value(item["ids"])
    assert prompts.MATH_PROTOCOL["template"] == "Qwen3.apply_chat_template"
    assert prompts.MATH_PROTOCOL["stop_token_ids"] == [151643, 151645]
    assert ep.protocol("math", STOPS)["enable_thinking"] is False


@pytest.mark.parametrize("stops", [[800], [800, True], [800, 800], [151643, 151645]])
def test_invalid_or_cross_model_stops_rejected(probes, stops):
    with pytest.raises(ValueError, match="stop ID"):
        ep.render(Tokenizer(), probes, "math", stops)


def test_template_and_population_verified(probes, monkeypatch):
    tok = Tokenizer()
    monkeypatch.setattr(tok, "apply_chat_template", lambda *a, **kw: "<think>")
    with pytest.raises(ValueError, match="thinking"):
        ep.render(tok, probes, "math", STOPS)
    probes[0]["question"] += " "
    with pytest.raises(ValueError, match="changed MATH"):
        ep.render(tok, probes, "math", STOPS)
    probes[-1] = probes[-2]
    with pytest.raises(ValueError, match="duplicate question"):
        ep.render(tok, probes, "code", STOPS)


@pytest.fixture()
def traces(probes):
    items = ep.render(Tokenizer(), probes, "math", STOPS)
    return {s: [dict(task_id=p["id"], prompt_tokens=len(p["ids"]), token_ids=[12], generated_tokens=1,
                     completion="Answer: " + (str(i) if not s or i else "wrong"), stopped_on_eos=True,
                     stop_token_id=STOPS[s % 2], stop_string=None, completed=True, truncated=False,
                     **{k: p[k] for k in ("prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256")})
                for i, p in enumerate(items)] for s in (0, 7)}


@pytest.mark.parametrize("change", [{"task_id": "other"}, {"input_ids_sha256": "0"*64},
                                     {"rendered_prompt_sha256": "0"*64}, {"stop_token_id": 151645},
                                     {"prompt_tokens": 101}, {"truncated": True}])
def test_endpoint_drift_rejected_before_loading_scorers(traces, tmp_path, change):
    traces[7][0].update(change)
    with pytest.raises(ValueError):
        ep.score(traces, tmp_path, "math", tmp_path / "grades", stop_ids=STOPS, job_sha256=JOB)
    assert not (tmp_path / "grades").exists()


def test_paired_grade_binds_rows_and_limits_retries(traces, tmp_path, monkeypatch):
    def evaluate(gold, text):
        answer, extraction = grading._math.extract_final_answer(text)
        return dict(status="ok", correct=answer == gold, extraction=extraction)

    monkeypatch.setattr(grading.importlib.metadata, "version", lambda _: grading._math.MATH_VERIFY_VERSION)
    monkeypatch.setattr(grading._math, "MathScorer", lambda: SimpleNamespace(score=evaluate, close=lambda: None))
    dest = tmp_path / "grades"
    report = ep.score(traces, tmp_path, "math", dest, stop_ids=STOPS, job_sha256=JOB)
    assert read(dest / "paired.json") == report
    assert report["results"]["math"]["transitions"]["lost_ids"] == ["math/0"]
    assert all(p["passed"] and p["missing_boxed_count"] == 8 for p in report["math_pilot"].values())
    for stage in (0, 7):
        path = dest / "math" / f"F{stage}" / "summary.json"
        assert report["endpoints"]["math"][f"F{stage}"] == sha(path)
        assert read(path)["source_rows_sha256"] == hash_value(traces[stage])
        assert read(path)["job_sha256"] == JOB
    with pytest.raises(FileExistsError):
        ep.score(traces, tmp_path, "math", dest, stop_ids=STOPS, job_sha256=JOB)
    for row in traces[7][:3]:
        row.update(completion="No final answer.", truncated=True, completed=False, stopped_on_eos=False,
                   token_ids=[12]*1024, generated_tokens=1024, stop_token_id=None)
    traces[7][3]["completion"] = r"\boxed{3}"
    failed = ep.score(traces, tmp_path, "math", tmp_path / "bad", stop_ids=STOPS, job_sha256=JOB)
    assert failed == read(tmp_path / "bad/paired.json")
    assert failed["math_pilot"]["F0"]["passed"]
    assert failed["math_pilot"]["F7"] == dict(n=8, terminal_count=5, bad_count=3, truncated_count=3,
                                               missing_boxed_count=7, min_terminal=6, max_truncated=2, passed=False)
    assert failed["results"]["math"]["F7"]["n"] == 128
    assert failed["results"]["math"]["F7"]["truncated_count"] == 3
    assert failed["results"]["math"]["transitions"]["lost_ids"] == ["math/0", "math/1", "math/2"]
    assert read(tmp_path / "bad/math/F7/summary.json")["source_rows_sha256"] == hash_value(traces[7])
    # Older jobs can contain an already committed poor F0 pilot. Grading must still publish it.
    legacy = ep.score({0: traces[7], 7: traces[0]}, tmp_path, "math", tmp_path / "legacy",
                      stop_ids=STOPS, job_sha256=JOB)
    assert not legacy["math_pilot"]["F0"]["passed"] and legacy["math_pilot"]["F7"]["passed"]


def test_format_diagnostics_keep_separate_thresholds_and_strict_8b_check():
    good = dict(completion=r"\boxed{1}", truncated=False)
    unfinished = dict(completion="No answer.", truncated=True)
    assert ep.pilot_diagnostics([good]*6 + [unfinished]*2)["passed"]
    for bad in (dict(good, truncated=True), dict(unfinished, truncated=False)):
        rows = [good]*5 + [bad]*3
        assert not ep.pilot_diagnostics(rows)["passed"]
        with pytest.raises(ValueError, match="pilot"):
            prompts.check_pilot(rows)


def test_frozen_tokenizer_and_question_set():
    if not os.environ.get("QWEN38_TOKENIZER") or not os.environ.get("QWEN8B_DATA"):
        pytest.skip("set QWEN38_TOKENIZER and QWEN8B_DATA for the offline tokenizer check")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(os.environ["QWEN38_TOKENIZER"], local_files_only=True)
    records = pd.load_probes(Path(os.environ["QWEN8B_DATA"]) / pd.PROBE_FOLDER)
    stops = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    expected = {"math": "1018560c3b05d8908e61bfad095dc9dfc43a6271b80f0e2a1240b25f94a5381b",
                "code": "621f54eaa1c5bc32675f2dd01369e00f5b93e5153220ab7de82851e30d73ce6b"}
    for kind, digest in expected.items():
        assert hash_value(ep.render(tokenizer, records, kind, stops)) == digest

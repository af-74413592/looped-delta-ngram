"""Use actual tiny Qwen3 caches, both memory readers, both EOS IDs and the locked questions."""
import copy

import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import prompts as mc, probe_data
from looped_delta_ngram.qwen8b.evaluation.forward import FrozenForward
from looped_delta_ngram.qwen8b.evaluation.journal import hash_value
from test_eval_forward import model, inputs, tokenizer
from test_chain_cpu import external_path


def math_questions():
    probes = probe_data.load_probes(external_path("QWEN8B_DATA") / probe_data.PROBE_FOLDER)
    return mc.math_items(probes)


@pytest.fixture(scope="module")
def questions(tokenizer):
    return mc.render_math(tokenizer, math_questions())


def test_prompts(tokenizer, questions):
    items = math_questions()
    assert all(set(x) == {"id", "problem", "prompt_sha256"} for x in items)
    assert len(set(q["id"] for q in questions)) == 128
    assert hash_value(questions) == mc.MATH_PROMPTS_SHA256
    for item, q in zip(items, questions):
        s = tokenizer.decode(q["ids"], skip_special_tokens=False)
        assert s.endswith(mc.END)
        assert s == "<|im_start|>user\n" + mc.PROMPT + item["problem"] + "<|im_end|>\n" + mc.END
        assert mc.sha_text(s) == q["rendered_prompt_sha256"]
        assert q["prompt_sha256"] != q["rendered_prompt_sha256"]


@pytest.mark.parametrize("tok", [151643, 151645])
@pytest.mark.parametrize("prefix", [[], [34, 42]])
def test_stops_before_append_or_cache(model, questions, monkeypatch, tok, prefix):
    adapter, state, _ = model
    f = FrozenForward(adapter)
    before = adapter.save(state)
    q = copy.deepcopy(questions[0])
    script = list(prefix) + [tok, 150]
    original = f._step
    lengths = []

    def step(state, cursor, ids, start, stop):
        lengths.append(stop - start)
        return original(state, cursor, ids, start, stop)

    def logits(_):
        out = torch.zeros(151936)
        out[script.pop(0)] = 1
        return out

    monkeypatch.setattr(f, "_step", step)
    monkeypatch.setattr(f, "_logits", logits)
    row = f.answer(state, q, budget=3)
    assert row["token_ids"] == prefix and row["stop_token_id"] == tok
    assert row["stopped_on_eos"] and not row["truncated"]
    assert script == [150] and lengths == [len(q["ids"])] + [1]*len(prefix)
    assert q == questions[0] and before == adapter.save(state)


def test_no_stop_matches_original(model, questions):
    adapter, state, _ = model
    f = FrozenForward(adapter)
    q = questions[5]
    row = f.answer(state, q, budget=5)
    expected = f.generate(state, q["ids"], max_new_tokens=5)
    assert row["token_ids"] == expected["token_ids"] and row["completion"] == expected["text"]
    assert row["truncated"] and len(row["token_ids"]) == 5 and row["stop_token_id"] is None


def test_pilot_no_accuracy_filtering():
    good = dict(completion=r"\boxed{not_a_number}", generated_tokens=8, truncated=False, stop_token_id=151645)
    bad = dict(completion=r"\boxed{1} Okay, let me check", generated_tokens=1024, truncated=True, stop_token_id=None)
    mc.check_pilot([good]*6 + [bad]*2)
    with pytest.raises(ValueError, match="pilot"):
        mc.check_pilot([good]*5 + [bad]*3)

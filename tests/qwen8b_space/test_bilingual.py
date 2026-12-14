"""Exercise the bilingual Gradio bindings on both CPU adapters without a server."""
from collections import Counter
from html import unescape
import re

import pytest
import torch

gr = pytest.importorskip("gradio")

from looped_delta_ngram.qwen8b.webui import interface, stream
from looped_delta_ngram.qwen8b.webui.messages import localized
from looped_delta_ngram.qwen8b.webui.service import MemoryService


@pytest.fixture(scope="module")
def bindings(chain, tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("GRADIO_ANALYTICS_ENABLED", "False")
        env.setenv("GRADIO_TEMP_DIR", str(tmp_path_factory.mktemp("bilingual")))
        demo = interface.build_demo(MemoryService({chain.method: chain}))
    callbacks = [event for event in demo.fns.values() if event.fn is not None]
    translate, = [event for event in callbacks if event.fn.__name__ == "translate"]
    language = translate.inputs[-1]
    assert {value for _, value in language.choices} == {"zh", "en"}
    for event in callbacks:
        if event.fn.__name__ in ("feed", "reply", "run", "load", "save", "switch", "reset", "clear"):
            assert language in event.inputs
    return callbacks


def _handler(bindings, name):
    event, = [binding for binding in bindings if binding.fn.__name__ == name]
    return event.fn


def _switch_language(bindings, sessions, method, lang):
    translate, = [event for event in bindings if event.fn.__name__ == "translate"]
    updates = translate.fn(sessions, method, lang)
    panels = []
    for component, update in zip(translate.outputs, updates, strict=True):
        assert not isinstance(component, gr.State)
        if component.elem_id == "memory-panel":
            panels.append(update)
        if isinstance(component, (gr.Chatbot, gr.Textbox, gr.Radio, gr.Dropdown)):
            # Re-labeling inputs must not replace the thread, drafts or selections.
            assert "value" not in update
            if "choices" in update:
                assert {v for _, v in update["choices"]} == {v for _, v in component.choices}
    panel, = panels
    return unescape(panel)


def _numbers(panel):
    visible = re.sub(r"<[^>]*>", " ", panel)
    return Counter(int(value.replace(",", "")) for value in re.findall(r"\d[\d,]*", visible))


def test_initial_controls_match_english_after_language_switch(bindings, chain):
    translate, = [event for event in bindings if event.fn.__name__ == "translate"]
    assert translate.inputs[-1].value == "en"
    zh = translate.fn({}, chain.method, "zh")
    en = translate.fn({}, chain.method, "en")
    for component, chinese, english in zip(translate.outputs, zh, en, strict=True):
        assert re.search(r"[\u4e00-\u9fff]", str(chinese))
        assert not re.search(r"[\u4e00-\u9fff]", str(english))
        fields = english if isinstance(english, dict) else {"value": english}
        for key, value in fields.items():
            if key != "__type__":
                assert getattr(component, key) == value


def test_language_switch_preserves_session_and_readout(bindings, chain, monkeypatch):
    method = chain.method
    text = "Kira lives in Paris."
    sessions, *_ = _handler(bindings, "feed")({}, method, text, "zh")
    monkeypatch.setattr(stream, "_sample", lambda *_: ord("K"))
    turns = list(_handler(bindings, "reply")(sessions, method, text, "off", "free_chat", 0, .9, 2, "en"))
    assert localized("正在读取记忆…", "en") in turns[0][2]
    sessions, chat, stats, *_ = turns[-1]
    session = sessions[method]
    assert session.prompt_hits and session.generated_hits and session.fragments
    before = chain.save(session.memory)
    zh = _switch_language(bindings, sessions, method, "zh")
    en = _switch_language(bindings, sessions, method, "en")
    assert "提示命中" in zh and "已达到生成上限" in zh
    assert "Prompt hits" in en and localized("已达到生成上限", "en") in en
    assert en == unescape(stats)
    values = len(session.rows), session.blocks, *session.orders, session.prompt_hits, session.generated_hits
    assert Counter(values) <= _numbers(zh) == _numbers(en)
    assert all(piece in zh and piece in en for piece in session.fragments)
    assert list(sessions[method].history) == chat
    assert chain.save(sessions[method].memory) == before


@pytest.mark.parametrize("lang", [None, "en", "zh"])
def test_examples_write_show_banner_and_prefill(bindings, chain, lang):
    method = chain.method
    args = () if lang is None else (lang,)
    previous, *_ = list(_handler(bindings, "reply")({}, method, "Hi", "off", "free_chat", 0, .9, 1, *args))[-1]
    assert previous[method].history
    actual = set()
    for event in bindings:
        if event.fn.__name__ != "run":
            continue
        sessions, chat, stats, banner, prompt, _ = event.fn(previous, method, *args)
        session = sessions[method]
        fact = session.example
        assert not chat and not session.history and session.blocks == 1
        assert fact and prompt and session.written == (fact,)
        assert banner["visible"] and fact in unescape(banner["value"])
        assert bool(re.search(r"[\u4e00-\u9fff]", banner["value"])) == (lang == "zh")
        assert chain.save(session.memory) == chain.save(chain.write(chain.empty(), fact))
        assert fact in unescape(stats)
        other = _switch_language(bindings, sessions, method, "en" if lang == "zh" else "zh")
        assert fact in other  # The saved fact retains its original text.
        actual.add((fact, prompt))
    assert actual == set(interface.EXAMPLES.values())
    runs = [event.fn for event in bindings if event.fn.__name__ == "run"]
    s1, _, _, b1, p1, _ = runs[0]({}, method, *args)
    s2, _, _, b2, p2, _ = runs[1](s1, method, *args)
    assert s2[method].blocks == 2 and p1 == p2
    assert len(s2[method].written) == 2 and all(item in unescape(b2["value"]) for item in s2[method].written)
    assert b1["visible"] and b2["visible"]


def test_english_errors(bindings, chain, monkeypatch, tmp_path):
    method = chain.method
    with pytest.raises(gr.Error, match="not loaded"):
        _handler(bindings, "save")({}, "missing")
    with pytest.raises(gr.Error, match="not loaded"):
        _handler(bindings, "switch")({}, "missing", "en")
    with pytest.raises(gr.Error, match="message"):
        list(_handler(bindings, "reply")({}, method, " ", "off", "qa_r", 0, .9, 1, "en"))
    bad_file = tmp_path / "invalid.mem.pt"
    bad_file.write_bytes(b"invalid")
    for path in (None, str(bad_file)):
        with pytest.raises(gr.Error, match="memory file") as error:
            _handler(bindings, "load")({}, method, path, "en")
        assert not re.search(r"[\u4e00-\u9fff]", str(error.value))

    def out_of_memory(*_):
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(chain, "write", out_of_memory)
    with pytest.raises(gr.Error, match="GPU"):
        _handler(bindings, "feed")({}, method, "Hello", "en")

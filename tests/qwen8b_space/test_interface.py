"""Gradio event wiring on CPU, without a network listener or model downloads."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from looped_delta_ngram.qwen8b.webui.interface import build_demo, launch_options, panel
from looped_delta_ngram.qwen8b.webui.service import MemoryService


def test_controls_and_safe_display(chain, monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    service = MemoryService({chain.method: chain})
    demo = build_demo(service)
    opts = launch_options(service)
    assert not opts["share"] and opts["max_file_size"] == 128 * 1024**2
    states = [c for c in demo.blocks.values() if isinstance(c, gr.State)]
    assert len(states) == 1 and states[0].time_to_live == 1800
    handlers = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    assert all(f.concurrency_id == "backbone" and f.concurrency_limit == 1
               for f in demo.fns.values() if f.fn is not None)

    a, _, _, _ = handlers["feed"]({}, chain.method, "A red book.")
    b, _, _, _, _ = handlers["switch"]({}, chain.method)
    assert a[chain.method].blocks == 1 and b[chain.method].blocks == 0
    result = list(handlers["reply"](a, chain.method, "Where?", "user_only", "qa_r", 0, .9, 3))
    sessions, messages, stats, prompt, _ = result[-1]
    assert len(messages) == 2 and "累计写入块" in stats and prompt == ""
    assert sessions[chain.method].blocks == 2 and a[chain.method].blocks == 1
    cleared, chat, *_ = handlers["clear"](sessions, chain.method)
    assert not chat and cleared[chain.method].blocks == 2
    saved = Path(handlers["save"](cleared, chain.method)["value"])
    assert saved.is_file() and saved.name.endswith(".mem.pt")
    reset, *_ = handlers["reset"](cleared, chain.method)
    assert not reset[chain.method].rows
    restored, chat, *_ = handlers["load"](reset, chain.method, str(saved))
    assert not chat and chain.save(restored[chain.method].memory) == chain.save(cleared[chain.method].memory)
    assert not b[chain.method].rows
    bad = tmp_path / "bad.mem.pt"
    bad.write_bytes(b"invalid")
    with pytest.raises(gr.Error):
        handlers["load"](restored, chain.method, str(bad))
    assert restored[chain.method].blocks == 2
    tag = "<img src=x>"
    html = panel(replace(restored[chain.method], fragments=(tag,), notice=tag))
    assert tag not in html and html.count("&lt;img") == 2


def test_optional_gpu_decorators(chain, monkeypatch):
    registered = []

    def gpu(duration):
        def wrapped(fn):
            registered.append((fn.__name__, duration))
            return fn
        return wrapped

    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=gpu))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    build_demo(MemoryService({chain.method: chain}), zero_gpu=True)
    assert registered == [("write", 120), ("decode", 120)]

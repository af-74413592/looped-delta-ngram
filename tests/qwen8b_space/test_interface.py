"""Gradio event wiring on CPU, without a network listener or model downloads."""
from dataclasses import replace
import importlib
import inspect
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from looped_delta_ngram.qwen8b.webui.interface import build_demo, launch_options, memory_banner, panel
from looped_delta_ngram.qwen8b.webui.service import MemoryService


def test_controls_and_safe_display(chain, monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    service = MemoryService({chain.method: chain})
    demo = build_demo(service)
    assert demo.title == "Sparse Memory Lab"
    opts = launch_options(service)
    assert not opts["share"] and opts["max_file_size"] == 128 * 1024**2
    states = [c for c in demo.blocks.values() if isinstance(c, gr.State)]
    assert len(states) == 1 and states[0].time_to_live == 1800
    handlers = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    assert all(f.concurrency_id == "backbone" and f.concurrency_limit == 1
               for f in demo.fns.values() if f.fn is not None)

    a, written, fed_banner, _, _ = handlers["feed"]({}, chain.method, "A red book.")
    assert "empty" not in fed_banner and "A red book." in fed_banner
    b, _, empty, empty_banner, _, _ = handlers["switch"]({}, chain.method)
    assert "memory-banner empty" in empty_banner
    assert a[chain.method].blocks == 1 and b[chain.method].blocks == 0
    result = list(handlers["reply"](a, chain.method, "Where?", "user_only", "qa_r", 0, .9, 3.0))
    sessions, messages, stats, reply_banner, prompt, _ = result[-1]
    assert len(messages) == 2 and prompt == ""
    assert "empty" not in reply_banner and "A red book." in reply_banner
    assert sessions[chain.method].blocks == 2 and a[chain.method].blocks == 1
    for invalid in (True, "3", 3.5, float("nan"), float("inf"), 0.0, 1025.0):
        with pytest.raises(gr.Error, match="whole number.*1024"):
            list(handlers["reply"](a, chain.method, "Where?", "off", "qa_r", 0, .9, invalid, "en"))
    cleared, chat, cleared_panel, cleared_banner, *_ = handlers["clear"](sessions, chain.method)
    assert not chat and cleared[chain.method].blocks == 2
    assert "empty" not in cleared_banner and "A red book." in cleared_banner
    saved = Path(handlers["save"](cleared, chain.method)["value"])
    assert saved.is_file() and saved.name.endswith(".mem.pt")
    reset, _, reset_panel, reset_banner, *_ = handlers["reset"](cleared, chain.method)
    assert not reset[chain.method].rows and "memory-banner empty" in reset_banner
    restored, chat, restored_panel, restored_banner, *_ = handlers["load"](reset, chain.method, str(saved))
    assert not chat and "memory-banner empty" in restored_banner
    assert chain.save(restored[chain.method].memory) == chain.save(cleared[chain.method].memory)
    assert not b[chain.method].rows
    bad = tmp_path / "bad.mem.pt"
    bad.write_bytes(b"invalid")
    with pytest.raises(gr.Error):
        handlers["load"](restored, chain.method, str(bad))
    assert restored[chain.method].blocks == 2
    tag = "<img src=x>"
    html = panel(replace(restored[chain.method], fragments=(tag,), notice=tag))
    banner_html = memory_banner(replace(restored[chain.method], written=(tag,)))
    for readout in (written, empty, stats, cleared_panel, reset_panel, restored_panel, html):
        assert "Blocks written" in readout
    assert tag not in html and html.count("&lt;img") == 2
    assert tag not in banner_html and "&lt;img" in banner_html


@pytest.fixture
def worker(monkeypatch):
    registered = []

    def gpu(duration):
        def wrapped(fn):
            registered.append((fn, duration))
            return fn
        return wrapped

    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=gpu))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    parent = importlib.import_module("looped_delta_ngram.qwen8b.webui")
    name = parent.__name__ + ".zero_gpu"
    monkeypatch.delattr(parent, "zero_gpu", raising=False)
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    try:
        assert registered == [(module.write, 120), (module.decode, 120)]
        assert inspect.isgeneratorfunction(module.decode)
        for fn, _ in registered:
            assert fn.__closure__ is None and pickle.loads(pickle.dumps(fn)) is fn
        yield module
    finally:
        sys.modules.pop(name, None)
        del parent.zero_gpu


def test_worker_transport_and_streaming(chain, worker, monkeypatch, tmp_path):
    def transfer(value):
        return pickle.loads(ForkingPickler.dumps(value))

    write, decode = worker.write, worker.decode

    def send(*args):
        return transfer(write(*transfer(args)))

    def stream(*args):
        result = decode(*transfer(args))
        try:
            for event, packet in result:
                assert (packet is not None) == event.finished
                yield transfer((event, packet))
        finally:
            result.close()

    monkeypatch.setattr(worker, "write", send)
    monkeypatch.setattr(worker, "decode", stream)
    service = MemoryService({chain.method: chain})
    demo = build_demo(service, zero_gpu=True)
    handlers = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    m = chain.method
    a, *_ = handlers["feed"]({}, m, "The bird is red.")
    expected = service.feed(service.new(m), "The bird is red.")
    assert chain.save(a[m].memory) == chain.save(expected.memory)
    path = service.export(a[m], tmp_path / "import.mem.pt")
    restored = service.restore(m, path)
    packet = worker._pack(restored)
    assert all(array.flags.c_contiguous for array in packet[2].values())
    assert chain.save(worker._unpack(transfer(packet)).memory) == chain.save(restored.memory)
    args = ({m: restored}, m, "Which bird?", "user_only", "qa_r", 0, .9, 3.0)
    cancelled = handlers["reply"](*args)
    next(cancelled)
    cancelled.close()
    updated, chat, *_ = list(handlers["reply"](*args))[-1]
    event, direct = list(service.turn(expected, "Which bird?", max_new_tokens=3))[-1]
    assert chat[-1]["content"] == event.text
    assert chain.save(updated[m].memory) == chain.save(direct.memory)
    assert updated[m].blocks == 2 and restored.blocks == 1
    assert not handlers["switch"]({}, m)[0][m].rows


def test_worker_errors_preserve_localization(chain, worker, monkeypatch):
    import torch
    demo = build_demo(MemoryService({chain.method: chain}), zero_gpu=True)
    handlers = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    error = RuntimeError("remote traceback")

    def fail(*args):
        raise error

    monkeypatch.setattr(worker, "write", fail)
    monkeypatch.setattr(worker, "decode", fail)
    error.exception = ValueError("当前服务未加载此方法。")
    with pytest.raises(gr.Error, match="not loaded"):
        handlers["feed"]({}, chain.method, "x", "en")
    error.exception = torch.cuda.OutOfMemoryError("private diagnostics")
    with pytest.raises(gr.Error, match="显存不足"):
        list(handlers["reply"]({}, chain.method, "x", "off", "qa_r", 0, .9, 3, "zh"))
    del error.exception
    with pytest.raises(RuntimeError, match="remote traceback"):
        handlers["feed"]({}, chain.method, "x", "en")

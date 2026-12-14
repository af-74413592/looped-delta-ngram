"""Offline checks of Space metadata and the argument/launch boundary."""
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from packaging.requirements import Requirement
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
KEYS = ("QWEN8B_MODEL", "QWEN8B_BUNDLE", "QWEN8B_METHOD", "QWEN8B_DEVICE",
        "QWEN8B_MAX_ROWS", "QWEN8B_MAX_FILE_MB", "QWEN8B_ZERO_GPU",
        "GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT", "SPACE_ID")


def test_space_and_local_installation():
    header = (ROOT / "README.md").read_text(encoding="utf-8").split("---", 2)[1]
    meta = yaml.safe_load(header)
    assert meta["sdk"] == "gradio" and meta["sdk_version"] == "6.9.0"
    assert meta["app_file"] == "app.py" and (ROOT / meta["app_file"]).is_file()

    def lines(filename):
        return [line for line in map(str.strip, (ROOT / filename).read_text(encoding="utf-8").splitlines())
                if line and not line.startswith("#")]

    shared = {Requirement(line).name.lower().replace("_", "-") for line in lines("requirements.txt")}
    assert {"torch", "transformers", "safetensors", "huggingface-hub", "accelerate"} <= shared
    assert not shared.intersection({"gradio", "gradio-client", "spaces"})
    assert lines("requirements-space.txt") == ["-r requirements.txt", "gradio==" + meta["sdk_version"]]


@pytest.fixture
def entry(monkeypatch):
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    fake = SimpleNamespace(load_bundle=Mock(), MemoryService=Mock(), build_demo=Mock(),
                           launch_options=Mock(return_value={}))
    for module in ("bundle_runtime", "service", "interface"):
        monkeypatch.setitem(sys.modules, "looped_delta_ngram.qwen8b.webui." + module, fake)
    fake.main = runpy.run_path(str(ROOT / "app.py"))["main"]
    return fake


@pytest.mark.parametrize("blank", ["", "  \t"])
def test_blank_settings_use_defaults(entry, monkeypatch, blank):
    for name in KEYS:
        monkeypatch.setenv(name, blank)
    entry.main(["--bundle", "org/adapter"])
    entry.load_bundle.assert_called_once_with("Qwen/Qwen3-8B", "org/adapter", method="both", device="cuda",
                                               zero_gpu=False)
    limits = entry.MemoryService.call_args.kwargs
    assert limits["max_rows"] == 50000 and limits["max_file_mb"] == 128
    assert entry.build_demo.call_args.kwargs["zero_gpu"] is False
    launch = entry.build_demo.return_value.launch.call_args.kwargs
    assert launch["server_name"] == "127.0.0.1" and launch["server_port"] == 7860
    # Gradio also parses the original environment when its HTTP module is imported.
    assert int(os.getenv("GRADIO_SERVER_PORT", "7860")) == 7860


def test_zero_gpu_reaches_model_and_ui(entry, monkeypatch):
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace())
    monkeypatch.setenv("QWEN8B_ZERO_GPU", "1")
    entry.main(["--bundle", "org/adapter"])
    assert entry.load_bundle.call_args.kwargs["zero_gpu"] is True
    assert entry.build_demo.call_args.kwargs["zero_gpu"] is True
    with pytest.raises(SystemExit):
        entry.main(["--bundle", "org/adapter", "--device", "cpu"])
    entry.load_bundle.assert_called_once()


def test_space_host_and_cli_priority(entry, monkeypatch):
    monkeypatch.setenv("SPACE_ID", "org/demo")
    monkeypatch.setenv("GRADIO_SERVER_NAME", "  ")
    monkeypatch.setenv("QWEN8B_BUNDLE", " org/adapter ")
    monkeypatch.setenv("QWEN8B_METHOD", "mean_slot")
    monkeypatch.setenv("QWEN8B_MAX_ROWS", "42")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7861")
    entry.main(["--method", "bucket_delta", "--port", "7862"])
    assert entry.load_bundle.call_args.args[1] == "org/adapter"
    assert entry.load_bundle.call_args.kwargs["method"] == "bucket_delta"
    assert entry.MemoryService.call_args.kwargs["max_rows"] == 42
    launch = entry.build_demo.return_value.launch.call_args.kwargs
    assert launch["server_name"] == "0.0.0.0" and launch["server_port"] == 7862


@pytest.mark.parametrize("name,value", [
    ("QWEN8B_BUNDLE", "   "), ("QWEN8B_MAX_ROWS", "eight"),
    ("QWEN8B_MAX_FILE_MB", "1.5"), ("GRADIO_SERVER_PORT", "oops"),
])
def test_required_bundle_and_invalid_values(entry, monkeypatch, name, value):
    monkeypatch.setenv("QWEN8B_BUNDLE", "org/adapter")
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as exc:
        entry.main([])
    assert exc.value.code == 2
    entry.load_bundle.assert_not_called()

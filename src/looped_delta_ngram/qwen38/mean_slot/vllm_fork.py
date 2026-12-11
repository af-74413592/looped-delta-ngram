"""Create and verify an isolated local vLLM 0.30.0 fork for Mean-Slot Qwen3.8.

Only two Python files in the copied package are touched, guarded by the
LOOPED_DELTA_NGRAM_VLLM_BINDING environment variable so upstream behavior
remains intact when unset:
  1. models/qwen4_exp/nvidia/ple_layer.py (FP32 short-conv state + split_ple_forward)
  2. models/qwen4_exp/nvidia/model.py (FP32 PLE Mamba state dtype)

Attention probability capture for live writing wraps Qwen4ExpQSAAttention._run_qsa
dynamically inside MeanSlotVLLMWorkerExtension without editing qsa.py on disk.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import shutil
from typing import Any

UPSTREAM_RELEASE = "0.30.0"
PATCH_SHA256 = {
    "models/qwen4_exp/nvidia/ple_layer.py": "b81f9372eca168157c7f3cf5646d61eb0f139b64c9420588d8288672f18a3fd2",
    "models/qwen4_exp/nvidia/model.py": "2d9d98054dfa4e2c2c434526ef6fbdceede06b35c38a8ea6dccb42161a666dfb",
}

_MODULE_GUARD = '''

# looped-delta-ngram: Mean-Slot two-bank PLE inference branch; upstream path stays available.
import os as _ldn_vllm_os

_LDN_BINDING_AT_IMPORT = (
    _ldn_vllm_os.environ.get("LOOPED_DELTA_NGRAM_VLLM_BINDING"),
    _ldn_vllm_os.environ.get("LOOPED_DELTA_NGRAM_VLLM_BINDING_SHA256"),
)


def _ldn_mean_slot_split_enabled():
    current = (
        _ldn_vllm_os.environ.get("LOOPED_DELTA_NGRAM_VLLM_BINDING"),
        _ldn_vllm_os.environ.get("LOOPED_DELTA_NGRAM_VLLM_BINDING_SHA256"),
    )
    if current != _LDN_BINDING_AT_IMPORT:
        raise RuntimeError("Mean-Slot vLLM binding changed after vLLM import; start a new process")
    if current == (None, None):
        return False
    from looped_delta_ngram.qwen38.mean_slot.vllm_ple import split_enabled
    return split_enabled()
'''


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError("audited vLLM patch anchor is missing or ambiguous")
    return text.replace(before, after, 1)


def patch_vllm_source(relative: str, raw: bytes) -> bytes:
    """Apply reviewed Mean-Slot edits against the pinned upstream 0.30.0 SHA256."""
    expected = PATCH_SHA256.get(relative)
    if expected is None or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"upstream vLLM source SHA256 mismatch: {relative}")
    text = raw.decode("utf-8")
    if relative.endswith("/ple_layer.py"):
        before = "        compilation_config.static_forward_context[prefix] = self\n"
        after = (
            before
            + "        if _ldn_mean_slot_split_enabled():\n"
            + "            self.requires_grad_(False)\n"
        )
        text = _replace_once(text, before, after)
        before = (
            "    def get_state_dtype(self) -> tuple[torch.dtype, ...]:\n"
            "        return MambaStateDtypeCalculator.short_conv_state_dtype("
        )
        after = (
            "    def get_state_dtype(self) -> tuple[torch.dtype, ...]:\n"
            "        if _ldn_mean_slot_split_enabled():\n"
            "            return (torch.float32,)\n"
            "        return MambaStateDtypeCalculator.short_conv_state_dtype("
        )
        text = _replace_once(text, before, after)
        before = (
            "    ) -> torch.Tensor:\n"
            "        input_ids = input_ids.reshape(-1)\n"
            "        if input_ids.shape[0] != hidden_states.shape[0]:"
        )
        after = (
            "    ) -> torch.Tensor:\n"
            "        if _ldn_mean_slot_split_enabled():\n"
            "            from looped_delta_ngram.qwen38.mean_slot.vllm_ple import split_ple_forward\n"
            "            return split_ple_forward(\n"
            "                self, hidden_states, input_ids, query_start_loc, ngram_context\n"
            "            )\n"
            "        input_ids = input_ids.reshape(-1)\n"
            "        if input_ids.shape[0] != hidden_states.shape[0]:"
        )
        text = _replace_once(text, before, after)
    else:
        before = (
            "    def get_ple_mamba_state_dtype_from_config(\n"
            "        cls,\n"
            "        vllm_config: VllmConfig,\n"
            "    ) -> tuple[torch.dtype, ...]:\n"
            "        return MambaStateDtypeCalculator.short_conv_state_dtype("
        )
        after = (
            "    def get_ple_mamba_state_dtype_from_config(\n"
            "        cls,\n"
            "        vllm_config: VllmConfig,\n"
            "    ) -> tuple[torch.dtype, ...]:\n"
            "        if _ldn_mean_slot_split_enabled():\n"
            "            return (torch.float32,)\n"
            "        return MambaStateDtypeCalculator.short_conv_state_dtype("
        )
        text = _replace_once(text, before, after)
    result = text.rstrip() + "\n" + _MODULE_GUARD
    ast.parse(result, filename=relative)
    return result.encode("utf-8")


def _source_inventory(source: Path, *, require_compiled: bool = True) -> dict[str, int]:
    files = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError(f"source package contains a symlink: {relative}")
        if path.is_file():
            files[relative.as_posix()] = path.stat().st_size
        elif not path.is_dir():
            raise ValueError(f"unsupported source package entry: {relative}")
    if not files:
        raise ValueError("source vLLM package directory is empty")
    if require_compiled and not any(name.endswith((".so", ".pyd")) for name in files):
        raise ValueError("source must be a complete installed vLLM package with compiled extensions")
    return files


def _verify_optional_manifest(source: Path, manifest_path: Path) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("source manifest has no files dictionary")
    checked = {}
    for name, item in files.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise ValueError("unsafe path in source manifest")
        if not rel.parts or rel.parts[0] != "vllm":
            continue
        local_rel = PurePosixPath(*rel.parts[1:])
        path = source.joinpath(*local_rel.parts)
        if not path.is_file() or path.stat().st_size != item["bytes"] or _sha256_file(path) != item["sha256"]:
            raise ValueError(f"installed source differs from manifest: {name}")
        checked[local_rel.as_posix()] = item["sha256"]
    for name, expected in PATCH_SHA256.items():
        if checked.get(name) != expected:
            raise ValueError(f"source manifest does not match pinned upstream SHA256: {name}")
    return checked


def prepare_vllm_fork(
    source_package: str | Path,
    output: str | Path,
    *,
    source_manifest: str | Path | None = None,
    require_compiled: bool = True,
) -> dict[str, Any]:
    """Copy an installed vLLM 0.30.0 package into an isolated patched directory."""
    source_input = Path(source_package).expanduser()
    if source_input.is_symlink():
        raise ValueError("source_package must not be a symlink")
    source = source_input.resolve(strict=True)
    destination = Path(output).expanduser().resolve()
    if source.name != "vllm" or not source.is_dir():
        raise ValueError("source_package must point to the vllm package directory")
    if (destination.exists() or destination == source
            or destination in source.parents or source in destination.parents):
        raise ValueError("output must be a non-existent directory outside source_package")
    files_before = _source_inventory(source, require_compiled=require_compiled)
    checked = None
    manifest_record = None
    if source_manifest is not None:
        mpath = Path(source_manifest).expanduser().resolve(strict=True)
        checked = _verify_optional_manifest(source, mpath)
        manifest_record = {"path": str(mpath), "sha256": _sha256_file(mpath)}
    metadata = source.parent / f"vllm-{UPSTREAM_RELEASE}.dist-info" / "METADATA"
    if not metadata.is_file() or f"\nVersion: {UPSTREAM_RELEASE}\n" not in metadata.read_text(encoding="utf-8"):
        raise ValueError(f"source is not an installed vLLM {UPSTREAM_RELEASE} distribution")
    pkg_dir = Path(__file__).resolve().parent
    src_root = pkg_dir.parents[2]
    helpers = {
        "ple_helper": pkg_dir / "vllm_ple.py",
        "snapshot_helper": pkg_dir / "vllm_snapshot.py",
    }
    for label, helper_path in helpers.items():
        if not helper_path.is_file():
            raise ValueError(f"missing {label}: {helper_path}")
    patched = {name: patch_vllm_source(name, (source / name).read_bytes()) for name in PATCH_SHA256}
    if shutil.disk_usage(destination.parent if destination.parent.exists() else Path.cwd()).free < sum(files_before.values()) + 16 * 1024 * 1024:
        raise ValueError("insufficient disk space for isolated vLLM fork")
    destination.mkdir(parents=True, exist_ok=False)
    package_root = destination / "vllm"
    shutil.copytree(source, package_root, symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for relative, content in patched.items():
        (package_root / relative).write_bytes(content)
    inventory = {}
    for relative, size_before in files_before.items():
        copied = package_root / relative
        if copied.is_symlink() or not copied.is_file():
            raise ValueError(f"copied file is missing or a symlink: {relative}")
        digest = _sha256_file(copied)
        if relative not in patched and (copied.stat().st_size != size_before or digest != _sha256_file(source / relative)):
            raise ValueError(f"unpatched file changed during copy: {relative}")
        inventory[relative] = {"bytes": copied.stat().st_size, "sha256": digest}
    result = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_release": UPSTREAM_RELEASE,
        "package_root": str(package_root),
        "source_package": str(source),
        "source_manifest": manifest_record,
        "verified_exported_sources": checked,
        "files": inventory,
        "patched_files": sorted(patched),
        "ple_helper": {"path": str(helpers["ple_helper"]), "sha256": _sha256_file(helpers["ple_helper"])},
        "snapshot_helper": {"path": str(helpers["snapshot_helper"]), "sha256": _sha256_file(helpers["snapshot_helper"])},
        "fork_builder_sha256": _sha256_file(Path(__file__).resolve()),
        "source_modified": False,
        "pythonpath": [str(destination), str(src_root)],
        "required_runtime": {
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "mamba_cache_mode": "none",
            "data_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "speculative_config": None,
        },
    }
    (destination / "fork_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def verify_vllm_fork(manifest_path: str | Path, imported_vllm_file: str | Path) -> dict[str, Any]:
    """Verify that the active vLLM import comes from an unmodified prepared fork."""
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    root = Path(manifest["package_root"]).resolve()
    if Path(imported_vllm_file).resolve().parent != root:
        raise ValueError("imported vLLM package is not the registered Mean-Slot fork")
    if manifest.get("upstream_release") != UPSTREAM_RELEASE:
        raise ValueError(f"fork upstream_release must equal {UPSTREAM_RELEASE}")
    patched = manifest.get("patched_files", [])
    if sorted(patched) != sorted(PATCH_SHA256):
        raise ValueError("fork manifest patched_files list differs from audited targets")
    for relative in patched:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or _sha256_file(path) != manifest["files"][relative]["sha256"]:
            raise ValueError(f"fork patched file changed on disk: {relative}")
    helpers = {}
    for key, mod_name in (
        ("ple_helper", "looped_delta_ngram.qwen38.mean_slot.vllm_ple"),
        ("snapshot_helper", "looped_delta_ngram.qwen38.mean_slot.vllm_snapshot"),
    ):
        imported = Path(importlib.import_module(mod_name).__file__).resolve()
        expected = manifest[key]
        if imported != Path(expected["path"]).resolve() or _sha256_file(imported) != expected["sha256"]:
            raise ValueError(f"imported {key} differs from fork_manifest.json")
        helpers[key] = expected["sha256"]
    return {
        "manifest_sha256": _sha256_file(mpath),
        "package_root": str(root),
        "upstream_release": manifest["upstream_release"],
        "patched_files": {rel: manifest["files"][rel]["sha256"] for rel in patched},
        "helpers": helpers,
    }

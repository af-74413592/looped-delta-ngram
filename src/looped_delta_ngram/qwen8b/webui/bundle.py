"""Export frozen Mean-Slot and Bucket-Delta R writers without a backbone."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from ...common.addressing import TokenNormalizer
from ...common.text import ENCODING_PREFIX
from ...compat.bucket_checkpoint import adapt_run_config, is_dictionary_frequency
from ...compat.mean_slot_checkpoint import (
    _content_sha256, checkpoint_runtime_contract, load_calibration, tensor_hash,
)
from ...compat.mean_slot_inputs import normalize_architecture
from ..bucket_delta.artifacts import canonical_hash, file_hash, load_validated_pool
from ..bucket_delta.checkpoint import load_checkpoint
from ..bucket_delta.config import MemoryConfig
from ..evaluation.compat.chain_format import BUCKET_PREPARATION_SCHEMAS
from ..mean_slot.checkpoint import validate_calibration_contract
from ..mean_slot.factory import calibration_contract
from ..mean_slot.memory import MeanSlotConfig
from .bundle_runtime import MANIFEST, METHODS, load_bundle, load_frequencies, make_memory, methods_for

__all__ = ["export_bundle", "load_bundle", "main"]


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _asset(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": file_hash(path)}


def _select(data, names):
    return {name: data[name] for name in names}


def _export_frequencies(root, path):
    """Copy one set of mmap tables, dropping pool, tokenizer and run paths."""
    data = json.loads(path.read_bytes())
    if is_dictionary_frequency(data["schema"]):
        clean = _select(data, ("schema", "documents", "entries", "vocabulary_sha256"))
        files = []
    else:
        clean = _select(data, ("schema", "normalization", "smoothing", "segment_length", "complete_orders",
                               "encoding", "df_definition", "documents", "radix",
                               "vocabulary_sha256", "total_keys"))
        clean["tracked_keys"] = data.get("tracked_keys")
        clean["pool"] = _select(data["pool"], ("documents", "shape", "segment_length", "dtype",
                                               "sha256", "manifest_sha256"))
        clean["tokenizer"] = _select(data["tokenizer"], ("sha256", "vocabulary_sha256"))
        files = []

        def array(entry):
            files.append(entry["file"])
            return {k: entry[k] for k in ("file", "bytes", "sha256", "count", "content_sha256", "dtype")
                    if k in entry}

        clean["normalized_pieces"] = array(data["normalized_pieces"])
        clean["token_id_to_piece_id"] = array(data["token_id_to_piece_id"])
        clean["orders"] = {n: {"entries": r["entries"], "keys": array(r["keys"]), "df": array(r["df"])}
                           for n, r in data["orders"].items()}
        clean["content_sha256"] = canonical_hash(clean)
    folder = root / "frequencies" / canonical_hash(clean)
    if not folder.exists():
        folder.mkdir(parents=True)
        for name in files:  # The native loader already checked local filenames, bytes and SHA-256.
            shutil.copyfile(path.parent / name, folder / name)
        _write_json(folder / "manifest.json", clean)
    return _asset(root, folder / "manifest.json")


def _inputs(config, directory):
    config = dict(config)
    for key in ("frequencies", "pool_calibration", "pool_receipt", "cap_calibration",
                "model_manifest", "tokenizer_verification"):
        if config.get(key):
            config[key] = (directory / config[key]).resolve()
    if config.get("readout_arm", config.get("arm")) != "R":
        raise ValueError("The demo requires R-arm inputs")
    if config.get("write_block_tokens", 128) != 128:
        raise ValueError("The demo requires 128-token write blocks")
    return config


def _read_mean_checkpoint(checkpoint):
    # The native archive reader allows pickle globals. Keep its schema checks
    # while using the restricted tensor loader for all training archives.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    schema = saved.get("schema") if isinstance(saved, dict) else None
    try:
        # The compatibility registry also accepts two config-only aliases.
        # Neither identifies a serialized training checkpoint.
        if not isinstance(schema, str) or schema == "mean_slot":
            raise ValueError
        normalize_architecture(schema)
    except ValueError as exc:
        raise ValueError("Unsupported Mean-Slot checkpoint schema") from exc
    digest = saved.pop("content_sha256", None)
    if digest is not None and digest != _content_sha256(saved):
        raise ValueError("Mean-Slot checkpoint content differs")
    if saved["readout_arm"] != "R" or tensor_hash(saved["writer"].items()) != saved["writer_sha256"]:
        raise ValueError("Mean-Slot writer digest or readout arm differs")
    return saved


def _mean_inputs(run_dir, checkpoint):
    config = _inputs(json.loads((run_dir / "config.json").read_bytes()), run_dir)
    saved = _read_mean_checkpoint(checkpoint)
    pool, caps = load_calibration(config["pool_calibration"], config["cap_calibration"])
    # Reuse the native numerical contract. Hash files with the chunked
    # cross-version helper as hashlib.file_digest only exists on Python 3.11+.
    actual = calibration_contract({"seed": config.get("seed", 17)}, calibration=pool, caps=caps)
    for key in ("pool_calibration", "cap_calibration", "frequencies", "model_manifest", "tokenizer_verification"):
        if config.get(key):
            field = "frequency_manifest" if key == "frequencies" else key
            actual[field + "_sha256"] = file_hash(config[key])
    # Current small CPU checkpoints explicitly record their memory geometry.
    # Archived Qwen3-8B writers use the native factory defaults.
    runtime = checkpoint_runtime_contract(saved)
    if runtime.get("hidden_size", 4096) != 4096:
        for name in ("hidden_size", "row_dim", "buckets", "writer_width", "head_dim", "right_window", "idf_enabled"):
            actual[name] = runtime[name]
    validate_calibration_contract(saved, actual)
    memory = {field.name: actual[field.name] for field in dataclasses.fields(MeanSlotConfig) if field.init}
    return config, pool, memory, saved["writer"]


def _bucket_inputs(prepared):
    data = json.loads(prepared.read_bytes())
    contract = data["contract"]
    if data["schema"] not in BUCKET_PREPARATION_SCHEMAS or canonical_hash(contract) != data["contract_sha256"]:
        raise ValueError("Invalid Bucket-Delta preparation")
    config = _inputs(adapt_run_config(contract["config"]), prepared.parent)
    for key in ("frequencies", "pool_calibration", "cap_calibration"):
        if config.get(key) and file_hash(config[key]) != contract["artifacts"][key]["sha256"]:
            raise ValueError(f"Bucket-Delta artifact digest differs: {key}")
    memory = MemoryConfig.from_dict(config["memory"])
    if config.get("cap_calibration") or config.get("require_8b", True):
        caps = json.loads(config["cap_calibration"].read_bytes())
        if caps["c_max"] != memory.cap_max or caps["epsilon"] != memory.cap_frequency_scale:
            raise ValueError("Bucket-Delta cap differs from configuration")
    return config, load_validated_pool(config), memory.to_dict(), None


def _export_adapter(root, method, source, checkpoint, tables):
    if method == "mean_slot":
        config, pool, memory_config, writer = _mean_inputs(source, checkpoint)
    else:
        config, pool, memory_config, writer = _bucket_inputs(source)
    path = config["frequencies"]
    if path not in tables:
        frequencies = load_frequencies(path)
        tables[path] = frequencies, _export_frequencies(root, path)
    frequencies, record = tables[path]
    prefix = ENCODING_PREFIX if method == "mean_slot" else config.get("source_prefix", ENCODING_PREFIX)
    spec = dict(arm="R", memory=memory_config, frequencies=record, source_prefix=prefix,
                **_select(pool, ("prefix_ids", "kappa_forward_init", "kappa_backward_init")))
    # The pool baseline is already a persistent buffer of each writer. Export
    # it once with the trained shrinkage parameters, including Bucket's reader
    # and frozen h1 center. Never publish optimizer, RNG or episode state.
    memory = make_memory(method, spec, TokenNormalizer(pieces={}), frequencies, pool["baseline"])
    if method == "mean_slot":
        memory.W1.load_state_dict(writer, strict=True)
        weights = memory.W1.state_dict()
        if tensor_hash(weights.items()) != tensor_hash(writer.items()):
            raise ValueError("Mean-Slot writer tensor types differ")
        baseline = weights["excess_pool.baseline"]
        spec["checkpoint_sha256"] = file_hash(checkpoint)
    else:
        receipt = load_checkpoint(checkpoint, memory, restore_rng=False, expected_readout_arm="R")
        for key in ("frequencies", "pool_calibration", "cap_calibration"):
            info = receipt["contract"].get("artifacts", {}).get(key)
            if info and info["sha256"] != file_hash(config[key]):
                raise ValueError(f"Bucket-Delta checkpoint calibration differs: {key}")
        weights = memory.state_dict()
        baseline = weights["source_features.baseline"]
        spec["checkpoint_sha256"] = receipt["sha256"]
    if not torch.equal(baseline, pool["baseline"]):
        raise ValueError("Checkpoint pool baseline differs from calibration")
    if not all(torch.isfinite(tensor).all() for tensor in weights.values()):
        raise ValueError("Invalid nonfinite writer weights")
    output = root / f"{method}.safetensors"
    save_file(weights, str(output))
    spec["weights"] = _asset(root, output)
    return spec


def export_bundle(out, *, method="both", mean_run_dir=None, mean_checkpoint=None,
                  bucket_prepared=None, bucket_checkpoint=None):
    """Package local training inputs into an empty or new destination directory."""
    inputs = {"mean_slot": (mean_run_dir, mean_checkpoint), "bucket_delta": (bucket_prepared, bucket_checkpoint)}
    methods = methods_for(method)
    for name in methods:
        if not all(inputs[name]):
            raise ValueError(f"Missing source or checkpoint for {name}")
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Bundle destination must be a new or empty directory")
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        tables = {}
        manifest = {"format_version": 1, "methods": {}}
        for name in methods:
            source, checkpoint = inputs[name]
            manifest["methods"][name] = _export_adapter(
                root, name, Path(source).expanduser(), Path(checkpoint).expanduser(), tables)
        manifest["content_sha256"] = canonical_hash(manifest)
        _write_json(root / MANIFEST, manifest)
        if out.exists():
            out.rmdir()
        root.rename(out)
    return out / MANIFEST


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty bundle directory")
    parser.add_argument("--method", choices=(*METHODS, "both"), default="both")
    parser.add_argument("--mean-run-dir", type=Path, help="Mean-Slot run containing config.json")
    parser.add_argument("--mean-checkpoint", type=Path)
    parser.add_argument("--bucket-prepared", type=Path, help="Bucket-Delta preparation JSON")
    parser.add_argument("--bucket-checkpoint", type=Path)
    args = parser.parse_args(argv)
    try:
        print(export_bundle(**vars(args)))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

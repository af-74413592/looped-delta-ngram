"""Pin original Qwen3-8B metadata and compare tokenizers, without weights.

Only the allowlisted JSON/tokenizer files are fetched. Model weights require a
separate explicit download step after the user's confirmation in the protocol.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = "Qwen/Qwen3-8B"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
METADATA_FILES = TOKENIZER_FILES + ("config.json", "generation_config.json", "model.safetensors.index.json")
GEOMETRY = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, *, max_bytes=32 * 1024 * 1024):
    request = urllib.request.Request(url, headers={"User-Agent": "v6-metadata-preflight/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("metadata response exceeds the explicit small-file limit")
    return data


def immutable_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("existing immutable artifact differs: " + str(path))
    else:
        with path.open("xb") as handle:
            handle.write(data)


def check_geometry(config):
    if any(config.get(key) != value for key, value in GEOMETRY.items()):
        raise ValueError("model is not the protocol's original dense Qwen3-8B geometry")
    if config.get("architectures") != ["Qwen3ForCausalLM"] or config.get("use_sliding_window"):
        raise ValueError("unsupported Qwen3 architecture or attention window")
    if config.get("quantization_config"):
        raise ValueError("V6 requires unquantized BF16 backbone weights")


def compare_tokenizers(reference, candidate):
    reference, candidate = Path(reference), Path(candidate)
    records = {}
    for name in TOKENIZER_FILES:
        if not (reference / name).is_file() or not (candidate / name).is_file():
            raise ValueError("tokenizer comparison requires " + name + " in both models")
        records[name] = {"reference_sha256": file_sha(reference / name),
                         "candidate_sha256": file_sha(candidate / name)}
        records[name]["equal"] = records[name]["reference_sha256"] == records[name]["candidate_sha256"]
    passed = all(row["equal"] for row in records.values())
    return {"schema": "v6_tokenizer_byte_identity_v1", "status": "passed" if passed else "mismatch",
            "reference": str(reference.resolve()), "candidate": str(candidate.resolve()),
            "all_files_identical": passed, "files": records,
            "reuse_scope": "source token IDs, normalized keys, natural-pool DF, R targets only",
            "X_target_lengths": "must be recomputed; the readout target changed"}


def prepare(reference, out):
    out = Path(out)
    info_raw = fetch("https://huggingface.co/api/models/" + REPO + "?blobs=true", max_bytes=4*1024*1024)
    info = json.loads(info_raw)
    if info.get("id") != REPO or len(info.get("sha", "")) != 40:
        raise ValueError("official model repository did not return a pinned revision")
    revision = info["sha"]
    files = {row["rfilename"]: row for row in info["siblings"]}
    metadata = out / "metadata" / revision
    records = {}
    for name in METADATA_FILES:
        if name not in files:
            raise ValueError("official model is missing required metadata " + name)
        url = "https://huggingface.co/" + REPO + "/resolve/" + revision + "/" + name
        data = fetch(url)
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        expected = files[name].get("blobId")
        if expected and not files[name].get("lfs") and blob != expected:
            raise ValueError("metadata Git blob identity mismatch: " + name)
        lfs = files[name].get("lfs")
        if lfs and hashlib.sha256(data).hexdigest() != lfs["sha256"]:
            raise ValueError("metadata LFS identity mismatch: " + name)
        immutable_bytes(metadata / name, data)
        records[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                         "git_blob_sha1": blob, "url": url}
    config = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    check_geometry(config)
    index = json.loads((metadata / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = {}
    for name in sorted(set(index["weight_map"].values())):
        row = files.get(name, {})
        lfs = row.get("lfs", {})
        if not name.endswith(".safetensors") or len(lfs.get("sha256", "")) != 64:
            raise ValueError("model weight file lacks a pinned SHA256: " + name)
        weights[name] = {"sha256": lfs["sha256"], "bytes": lfs["size"]}
    comparison = compare_tokenizers(reference, metadata)
    manifest = {"schema": "v6_original_model_manifest_v1", "repo_id": REPO, "revision": revision,
                "metadata_directory": str(metadata.resolve()), "metadata": records,
                "weights": weights, "weight_bytes": sum(row["bytes"] for row in weights.values()),
                "geometry": GEOMETRY, "weights_downloaded": False,
                "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "tokenizer_status": comparison["status"]}
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("model_manifest.json", manifest), ("tokenizer_verification.json", comparison)):
        path = out / name
        if path.exists():
            raise FileExistsError("use a new preparation directory; receipt already exists: " + str(path))
        immutable_bytes(path, (json.dumps(value, indent=2) + "\n").encode())
    print(json.dumps({"manifest": str((out/"model_manifest.json").resolve()),
                      "revision": revision, "weight_bytes": manifest["weight_bytes"],
                      "tokenizer": comparison, "weights_downloaded": False}, indent=2))
    if not comparison["all_files_identical"]:
        raise ValueError("STOP: tokenizer bytes differ; protocol requires reporting before proceeding")
    return manifest, comparison


def verify_model_files(model, manifest):
    """Verify an already downloaded directory; never fetch or infer identities."""
    model = Path(model)
    if manifest.get("schema") != "v6_original_model_manifest_v1" or manifest.get("repo_id") != REPO:
        raise ValueError("original official Qwen3-8B manifest required")
    for name, row in {**manifest["metadata"], **manifest["weights"]}.items():
        path = model / name
        if not path.is_file() or path.stat().st_size != row["bytes"] or file_sha(path) != row["sha256"]:
            raise ValueError("local original model file mismatch: " + name)
    check_geometry(json.loads((model/"config.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.reference_tokenizer, args.out)

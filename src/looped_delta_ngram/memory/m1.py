"""Strict, read-only M1 release-bundle loading without a module namespace layer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


class M1LoaderMixin:
    def load_m1(self, bundle: str | Path) -> dict:
        """Strictly load the released FP32 W1 into three independent writers.

        Only read the bundle. No module is imported from an old checkout and
        no files or bytecode are written there. Existing runtime provenance is
        verified through the release manifest before reading the safe tensors.
        """
        from safetensors.torch import load_file
        root = Path(bundle).resolve()
        manifest = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "delta_ngram_m1_inference_bundle_v1":
            raise ValueError("unsupported M1 release bundle")
        required = {"writer.safetensors", "writer_config.json", "runtime_m1_d0dec9f.zip"}
        if not required.issubset(manifest["files"]):
            raise ValueError("M1 bundle manifest omits required files")
        for relative, entry in manifest["files"].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError("bundle member escapes its root")
            if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"bundle checksum mismatch: {relative}")
        spec = json.loads((root / "writer_config.json").read_text(encoding="utf-8"))
        c = self.config
        expected = (spec["writer"]["width"], len(spec["reader"]["orders"]),
                    spec["writer"]["width"], spec["reader"]["buckets"],
                    spec["writer"]["hidden_dim"], min(32, spec["writer"]["hidden_dim"]),
                    spec["writer"]["right_window"])
        actual = (c.hidden_size, c.num_heads, c.row_dim, c.buckets,
                  c.writer_width, c.head_dim, c.right_window)
        if actual != expected or spec["reader"]["orders"] != [2, 3]:
            raise ValueError(f"M1 configuration mismatch: {actual} != {expected}")
        if spec["model"] != {"name_or_path": "Qwen/Qwen3-0.6B",
                            "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "smoke": False}:
            raise ValueError("unexpected M1 model identity")
        if spec["method"]["operator"] != "D1" or spec["method"]["frozen_rows"]:
            raise ValueError("only the released standard D1 writer is supported")
        tensors = load_file(str(root / "writer.safetensors"), device="cpu")
        reference = self.W1.state_dict()
        if set(tensors) != set(reference):
            raise ValueError("writer tensor names differ from M1")
        digest = hashlib.sha256()
        for name in sorted(tensors):
            value = tensors[name].contiguous()
            if value.dtype != torch.float32 or value.shape != reference[name].shape or not bool(torch.isfinite(value).all()):
                raise ValueError(f"writer tensor shape/dtype/content mismatch: {name}")
            metadata = {"name": name, "dtype": str(value.dtype), "shape": list(value.shape)}
            digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
            digest.update(b"\0")
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
            digest.update(b"\0")
        if digest.hexdigest() != spec["weights"]["writer_tensor_sha256"]:
            raise ValueError("writer tensor identity mismatch")
        for writer in (self.W1, self.W2, self.W3):
            writer.load_state_dict(tensors, strict=True)
        receipt = {
            "bundle": str(root), "writer_tensor_sha256": digest.hexdigest(),
            "checkpoint": spec["checkpoint"], "model": spec["model"],
            "reader": spec["reader"], "parameters_per_writer": sum(p.numel() for p in self.W1.parameters()),
            "independent_writer_copies": True, "base_table": "implicit_zero",
            "write_update": c.update_mode,
            "count_update": "once_per_touched_row_per_block" if c.update_mode == "legacy_mean" else "per_event",
            "delta_cap": c.delta_cap,
            "D1_D3_features": "detached_H_rightmean4_trainable_attention_pool_head_embedding",
            "D2_features": "detached_H2_projected_recall_H2_head_embedding",
        }
        self.initialization_receipt = receipt
        return receipt

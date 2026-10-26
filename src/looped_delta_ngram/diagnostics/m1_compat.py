"""CPU parity against the unchanged, checksum-pinned published M1 runtime.

This does not load a backbone or initialize CUDA. It reads the legacy bundle,
and writes only the requested new-project report. The historical runtime is
imported directly from its verified ZIP, without extracting into an old folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load_file

from looped_delta_ngram.memory import LoopedMemory


def validate(bundle: str | Path) -> dict:
    torch.set_num_threads(4)
    bundle = Path(bundle).resolve()
    memory = LoopedMemory()
    receipt = memory.load_m1(bundle)  # Validates archive and tensor identities.
    archive = bundle / "runtime_m1_d0dec9f.zip"
    runtime_prefix = str(archive).replace("\\", "/") + "/src/"
    for name, module in list(sys.modules.items()):
        if name == "delta_ngram" or name.startswith("delta_ngram."):
            if not str(getattr(module, "__file__", "")).replace("\\", "/").startswith(runtime_prefix):
                raise RuntimeError("A different legacy runtime is already imported")
    sys.path.insert(0, str(archive) + "/src")
    from delta_ngram.writer import ForwardWriter
    from delta_ngram.ngram_lookup import ngram_rows
    from delta_ngram.state import SparseMemoryState

    original = ForwardWriter(1024, hidden_dim=128, orders=(2, 3), right_window=4)
    original.load_state_dict(load_file(str(bundle / "writer.safetensors")), strict=True)
    original.eval()
    memory.eval()
    tokens = [5, 18, 4, 5, 18, 4, 5, 18, 4, 151645, 0, 151643, 5, 18, 4]
    token_tensor = torch.tensor([tokens])
    mask = torch.ones_like(token_tensor)
    old_rows = ngram_rows(token_tensor, mask, 16384, (2, 3))
    new_rows = torch.zeros_like(old_rows)
    for position, head, row in memory.events_for(tokens):
        new_rows[0, position, head] = 1 + head * 16384 + row
    if not torch.equal(old_rows, new_rows):
        raise AssertionError("legacy hash mismatch")

    old_state = SparseMemoryState.empty(1024)
    new_state = memory.empty("parity-owner")
    generator = torch.Generator().manual_seed(171)
    checks = []
    with torch.no_grad():
        for iteration in range(3):
            hidden = torch.randn(len(tokens), 1024, generator=generator)
            observed = torch.randn(len(tokens), 1024, generator=generator)
            old_state = original(hidden[None], old_rows, mask, old_state)
            new_state = memory.write(new_state, "D1", tokens, hidden, observed)
            candidates, new_values = memory.total_rows(new_state)
            physical_ids = torch.tensor([1 + head * 16384 + row for head, row in candidates])
            new_counts = torch.tensor([new_state.counts[row] for row in candidates], dtype=torch.float32)
            new_read = memory.native(new_state, tokens).reshape(len(tokens), 2, 1024).sum(1) / (2 ** 0.5)
            old_read = old_state.lookup(old_rows)[0].sum(-2)[0] / (2 ** 0.5)
            check = {
                "iteration": iteration,
                "physical_rows_exact": torch.equal(physical_ids, old_state.rows),
                "row_values_exact": torch.equal(new_values, old_state.values),
                "row_values_max_abs_error": float((new_values - old_state.values).abs().max()),
                "counts_exact": torch.equal(new_counts, old_state.counts),
                "read_residual_exact": torch.equal(new_read, old_read),
            }
            checks.append(check)
            if not all(check[key] for key in ("physical_rows_exact", "row_values_exact", "counts_exact", "read_residual_exact")):
                raise AssertionError(f"M1 state/readout parity failed: {check}")

    independent = all(
        p.data_ptr() != q.data_ptr()
        for p, q in zip(memory.W1.parameters(), memory.W2.parameters())
    ) and all(
        p.data_ptr() != q.data_ptr()
        for p, q in zip(memory.W1.parameters(), memory.W3.parameters())
    )
    equal_initial = all(
        torch.equal(p, q) and torch.equal(p, r)
        for p, q, r in zip(memory.W1.parameters(), memory.W2.parameters(), memory.W3.parameters())
    )
    if not independent or not equal_initial:
        raise AssertionError("writer copies are unequal or share storage")
    return {
        "passed": True, "hash_version": "released_external_v1",
        "initialization": receipt, "checks": checks,
        "W1_W2_W3_equal_initial_values": equal_initial,
        "W1_W2_W3_independent_storage": independent,
        "zero_base_storage_bytes": memory._zero_row.untyped_storage().nbytes(),
        "zero_base_virtual_elements": memory.base_table.numel(),
        "cuda_initialized": torch.cuda.is_initialized(),
        "runtime_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "scope": "CPU exact hash, repeated-row block updates, counts, and original sum/sqrt(2) readout; no backbone loaded",
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = validate(args.bundle)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": True, "report": str(path), "checks": result["checks"]}))


if __name__ == "__main__":
    main()

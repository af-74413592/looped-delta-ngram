"""Hash-bound V8.5 terminal evaluation using the unchanged V8 evaluators."""
from __future__ import annotations

from pathlib import Path

import eval_v8_selector as legacy
import v85_fork_training as fork
from v85_write import input_only_writes


def compatibility_metadata(metadata):
    contract = fork.validate_contract(metadata.get("fork_contract"))
    digest = fork.v8.v7.canonical(contract)
    if metadata.get("fork_contract_sha256") != digest:
        raise ValueError("terminal V8.5 contract hash differs")
    # The reused training bytecode emits its internal reader mode; standalone
    # callers can use the actual arm. Both must map to this exact contract.
    if metadata.get("fork_mode") not in (contract["fork_mode"], contract["reader_mode"]):
        raise ValueError("terminal V8.5 arm differs from the prepared contract")
    view = {**metadata, "fork_mode": contract["reader_mode"],
        "fork_contract": contract["legacy_v8_contract"],
        "fork_contract_sha256": contract["legacy_v8_contract_sha256"],
        "v85_fork_mode": contract["fork_mode"], "v85_fork_contract": contract,
        "v85_fork_contract_sha256": digest,
        "v85_writer_identity": contract["writer_identity"],
        "v85_writer_identity_sha256": contract["writer_identity_sha256"],
        "compatibility_view": "V8 reader/update validation only; effective writes are V8.5 E-only"}
    legacy.verify_terminal_update_contract(view)
    return contract, view


def evaluate_fork_terminal(runner, worlds, val_plan, out, metadata):
    contract, view = compatibility_metadata(metadata)
    # Keep the old path's single-attempt directory check. Its summary and
    # manifests retain the full actual V8.5 contract in explicit metadata.
    with input_only_writes():
        fork.assert_runner_identity(runner, contract)
        result = legacy.evaluate_fork_terminal(runner, worlds, val_plan, out, view)
        from eval_v85_first_place import evaluate_terminal_oracle_first_place
        was_training = runner.writer.training
        runner.writer.eval()
        before = legacy.parameter_snapshot(runner)
        try:
            extra = evaluate_terminal_oracle_first_place(
                runner, worlds, val_plan, Path(out) / "oracle_first_place", {
                    **metadata, "fork_mode": contract["fork_mode"],
                    "writer_identity": contract["writer_identity"],
                    "writer_identity_sha256": contract["writer_identity_sha256"]})
            if legacy.parameter_snapshot(runner) != before:
                raise RuntimeError("V8.5 first-place evaluation changed parameters or gradients")
        finally:
            runner.writer.train(was_training)
        receipt = {"schema": "v85_terminal_evaluation_v1", "status": "complete",
            "fork_mode": contract["fork_mode"], "reader_mode": contract["reader_mode"],
            "fork_contract_sha256": fork.v8.v7.canonical(contract),
            "writer_identity": contract["writer_identity"],
            "writer_identity_sha256": contract["writer_identity_sha256"],
            "legacy_evaluation": result, "oracle_first_place": extra,
            "validation_calls": 1, "terminal_checkpoint_only": True, "test_access": False}
        fork.v8.publish(Path(out) / "v85_summary.json", receipt)
        return receipt

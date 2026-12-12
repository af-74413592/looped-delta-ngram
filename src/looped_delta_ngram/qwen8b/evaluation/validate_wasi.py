"""Offline validation of the pinned WASI interpreter against all 164 HumanEval tasks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _wasi
from .journal import require, sha


# Guest-only checks use the same limits as grading. Access to host services is never enabled.
CAPABILITY_CHECKS = {
    "no_environment": "import os; assert dict(os.environ) == {}",
    "no_host_files": """import os
try: os.listdir('/')
except OSError: pass
else: raise AssertionError('host directory visible')""",
    "no_host_writes": """try: open('/guest_must_not_create.txt', 'x')
except OSError: pass
else: raise AssertionError('host write allowed')""",
    "no_process": """import subprocess
try: subprocess.run(['must-not-run'])
except (OSError, NotImplementedError): pass
else: raise AssertionError('spawn allowed')""",
    "no_network": """try:
    import socket
    socket.socket()
except (ImportError, OSError, NotImplementedError, AttributeError): pass
else: raise AssertionError('socket capability available')""",
}


def _canonical(path):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == _wasi.DATASET_SHA256, "wrong HumanEval archive")
    rows = [json.loads(line) for line in gzip.decompress(payload).splitlines() if line.strip()]
    require(len(rows) == 164 and {r["task_id"] for r in rows} == {f"HumanEval/{i}" for i in range(164)},
            "wrong HumanEval population")
    return rows


def _write(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def validate(runtime, human_eval, output):
    if output.exists():
        raise FileExistsError(output)
    require(sha(runtime) == _wasi.WASM_SHA256, "wrong WASI runtime")
    rows = _canonical(human_eval)
    with _wasi.Worker(_wasi.WORKER, runtime) as worker:
        checks = [worker.check(name, code) for name, code in CAPABILITY_CHECKS.items()]
        require(all(r["passed"] is True for r in checks), f"WASI capability check failed: {checks}")
        wrong = worker.check("known_wrong", "assert 1 == 2")
        runaway = worker.check("runaway_loop", "while True: pass")
        require(wrong["passed"] is False and wrong["result"] == "AssertionError"
                and runaway["passed"] is False and runaway["result"] in ("fuel_exhausted", "wall_timeout"),
                "WASI negative control failed")
        results = []
        for row in rows:
            result = worker.check(row["task_id"], _wasi.build_program(row, row["canonical_solution"]))
            require(result["passed"] is True, f"canonical solution failed: {result}")
            results.append(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        folder = Path(scratch) / "validation"
        folder.mkdir()
        _write(folder / "canonical_results.json", results)
        proto = _wasi.protocol()
        summary = dict(status="validated", runtime_protocol=proto, runtime_protocol_sha256=_wasi.protocol_hash(proto),
                       canonical_tasks=len(rows), canonical_passed=len(results), dataset_source_sha256=_wasi.DATASET_SHA256,
                       canonical_results_sha256=sha(folder / "canonical_results.json"), capability_checks=checks,
                       negative_control=wrong, runaway_control=runaway, validator_sha256=sha(Path(__file__)),
                       validated_utc=datetime.now(timezone.utc).isoformat())
        _write(folder / "summary.json", summary)
        _wasi.validate(_wasi.WORKER, runtime, folder)
        folder.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="CPython WASM binary")
    parser.add_argument("--human-eval", type=Path, required=True, help="original HumanEval.jsonl.gz")
    parser.add_argument("--output", type=Path, required=True, help="fresh validation directory")
    args = parser.parse_args(argv)
    summary = validate(args.runtime, args.human_eval, args.output)
    print(json.dumps({k: summary[k] for k in ("status", "canonical_passed", "runtime_protocol_sha256")}))


if __name__ == "__main__":
    main()

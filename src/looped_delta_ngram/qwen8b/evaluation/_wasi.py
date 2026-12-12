"""Controller for the pinned, externally validated CPython WASI guest.

Only the trusted worker is started on the host. Requests carry candidate text
over a private pipe. No guest code is imported, compiled or run by this process.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

from .compat.retention import WASI_PROTOCOL
from .journal import read, require, sha

WORKER = Path(__file__).with_name("wasi_worker.py")
WASM_SHA256 = "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763"
WORKER_SHA256 = "3b2d3fd47439edc6d2b11886154698c44398a122af585860b907b14126dde5c8"
PROTOCOL_SHA256 = "9745c444d4ca6e8fb1075bf5a69271e4a4c3314ad8786caf5c7691c8fe266ea0"
DATASET_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
WASMTIME_VERSION = "48.0.0"
TASK_WALL_SECONDS = 10.0
STARTUP_SECONDS = 90.0


def protocol():
    """The packaged controller keeps the validated guest and resource policy."""
    return dict(version=WASI_PROTOCOL, harness_revision="6d43fb980f9fee3c892a914eda09951f772ad10d",
                python="3.12.0-wasi", wasmtime=WASMTIME_VERSION, wasm_sha256=WASM_SHA256,
                fuel_per_task=10_000_000_000, memory_bytes=512*1024*1024,
                output_bytes_per_stream=64*1024, task_wall_seconds=TASK_WALL_SECONDS,
                workers=1, preopened_directories=[], inherited_environment=False,
                inherited_stdin=False, network_capabilities=False,
                worker_sha256=WORKER_SHA256, controller_sha256=sha(Path(__file__)))


def protocol_hash(proto):
    return hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()


def validate(worker, runtime, validation):
    """Check the exact historical protocol, all capability tests and 164 official solutions."""
    require(worker and runtime and validation, "code requires --runtime and --validation")
    require(sha(worker) == WORKER_SHA256 and sha(runtime) == WASM_SHA256, "wrong WASI worker or runtime")
    summary = read(validation / "summary.json")
    proto = summary["runtime_protocol"]
    digest = protocol_hash(proto)
    packaged = digest == protocol_hash(protocol()) and summary.get("validator_sha256") == sha(
        Path(__file__).with_name("validate_wasi.py"))
    require(digest == summary["runtime_protocol_sha256"] and (digest == PROTOCOL_SHA256 or packaged)
            and summary["dataset_source_sha256"] == DATASET_SHA256 and summary["status"] == "validated",
            "unexpected WASI validation protocol or source")
    checks = summary["capability_checks"]
    require(len(checks) == 5 and {r["task_id"] for r in checks} ==
            {"no_environment", "no_host_files", "no_host_writes", "no_process", "no_network"}
            and all(r["passed"] is True and r["status"] == "completed" for r in checks)
            and summary["negative_control"]["passed"] is False and summary["runaway_control"]["passed"] is False,
            "WASI capability or negative controls not passed")
    path = validation / "canonical_results.json"
    require(sha(path) == summary["canonical_results_sha256"], "changed WASI controls")
    rows = read(path)
    require(len(rows) == summary["canonical_tasks"] == summary["canonical_passed"] == 164
            and {r["task_id"] for r in rows} == {f"HumanEval/{i}" for i in range(164)}
            and all(r["passed"] is True and r["status"] == "completed" for r in rows),
            "incomplete canonical solution validation")
    return dict(runtime_protocol=proto, validation_sha256=sha(validation / "summary.json"))


class Worker:
    """A replaceable trusted host process; guest blocking calls cannot hang us."""
    def __init__(self, worker, runtime):
        self.worker = worker.resolve()
        self.runtime = runtime.resolve()
        self.process = None
        self.lines = None

    def start(self):
        self.close()
        # No credential environment is passed even to the trusted WASM host.
        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP",
                          "PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432", "PROCESSOR_IDENTIFIER"}}
        require(sha(self.worker) == WORKER_SHA256, "wrong WASI worker")
        process = subprocess.Popen([sys.executable, "-I", "-B", "-u", str(self.worker),
                                    "--runtime", str(self.runtime)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   encoding="utf-8", env=env, bufsize=1)
        self.process = process
        self.lines = queue.Queue()
        output_queue = self.lines

        def read_lines():
            try:
                for line in process.stdout:
                    output_queue.put(line)
            except ValueError:
                pass  # close() may close a terminated process's pipe.
            finally:
                output_queue.put(None)

        threading.Thread(target=read_lines, daemon=True).start()
        try:
            ready = self.receive(STARTUP_SECONDS)
        except Exception:
            self.close()
            raise
        if ready != {"ready": True, "wasmtime": WASMTIME_VERSION, "wasm_sha256": WASM_SHA256}:
            self.close()
            raise RuntimeError("WASI worker did not complete its startup handshake")

    def receive(self, timeout):
        line = self.lines.get(timeout=timeout)
        if line is None:
            self.process.wait(timeout=1)
            diagnostic = self.process.stderr.read(4096)
            raise RuntimeError("WASI worker exited without a result: " + diagnostic)
        return json.loads(line)

    def check(self, task_id, program):
        if self.process is None or self.process.poll() is not None:
            self.start()
        started = time.perf_counter()
        request = {"task_id": task_id, "program": program, "nonce": uuid.uuid4().hex + ":"}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        try:
            result = self.receive(TASK_WALL_SECONDS)
        except queue.Empty:
            self.close()
            return {"task_id": task_id, "status": "completed", "passed": False,
                    "result": "wall_timeout", "elapsed_seconds": time.perf_counter()-started}
        if result.get("task_id") != task_id:
            raise ValueError("worker returned the wrong task ID")
        return result

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=15)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    stream.close()
            self.process = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()


def build_program(problem, completion):
    # Same prompt + completion + tests + check(entry_point) as official HumanEval.
    return problem["prompt"] + completion + "\n" + problem["test"] + "\ncheck(" + problem["entry_point"] + ")"


def wilson_interval(passed, total=164, z=1.959963984540054):
    p = passed / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return [max(0.0, center-half), min(1.0, center+half)]

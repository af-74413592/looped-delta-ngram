"""Durable, exclusively owned output directory for a seven-task chain.

run.json pins the experiment. Each done.json commits a validated state receipt,
prediction stream and summary, linking them to the preceding commit. Only a
single uncommitted tail may be recovered. No model or GPU is required to audit.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from .compat.chain_format import BUCKET_DELTA_SCHEMA, MEAN_SLOT_SCHEMA
from .prepare_inputs import canonical, file_sha256


def _require(ok, reason):
    if not ok:
        raise ValueError("chain storage: " + reason)


def _object(path):
    _require(path.is_file() and not path.is_symlink(), f"missing or invalid {path}")
    value = json.loads(path.read_bytes())
    _require(isinstance(value, dict), f"invalid object at {path}")
    return value


def _match(record, expected, source):
    for key, value in expected.items():
        _require(key in record and canonical(record[key]) == canonical(value), f"{source}: different {key}")


def _digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _lock(path):
    # Leave the file in place after close. Unlinking a live lock would allow
    # another process to acquire a lock on a different inode at the same path.
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return stream
    except OSError as exc:
        stream.close()
        raise RuntimeError(f"cannot lock {path.parent}; another chain may be running") from exc


def _sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


_NON_BLOCKING_METADATA = frozenset({"code_sha256"})


class ChainStore:
    def __init__(self, out, metadata, tasks, *, stage_probes, score, summarize, payload_sha256, publish_json):
        self.out = Path(out)
        self.metadata = json.loads(canonical(metadata))
        self.tasks = tasks
        self.stage_probes = stage_probes
        self.score = score
        self.summarize = summarize
        self.payload_sha256 = payload_sha256
        self.publish = publish_json
        self._stream = None
        self._active = None
        self.summaries = []
        self.code_sha256_changed = False

    @property
    def last(self):
        return len(self.summaries) - 1

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        _require(self._stream is None, "store is already open")
        self._stream = _lock(self.out / ".chain.lock")
        try:
            record = self.out / "run.json"
            if not record.exists():
                _require(all(p.name == ".chain.lock" for p in self.out.iterdir()),
                         "missing run.json in nonempty output directory; refusing to adopt orphaned data")
                self.publish(record, dict(self.metadata, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                          chain_run_id=uuid.uuid4().hex))
            run = _object(record)
            _require(run.pop("chain_run_id", None) and run.pop("started", None), "missing run identity")
            keys = sorted((set(run) | set(self.metadata)) - _NON_BLOCKING_METADATA)
            changed = [k for k in keys
                       if k not in run or k not in self.metadata or canonical(run[k]) != canonical(self.metadata[k])]
            _require(not changed, "cannot resume a run with different " + ", ".join(changed))
            self.code_sha256_changed = canonical(run.get("code_sha256")) != canonical(self.metadata.get("code_sha256"))
            self.run_sha256 = file_sha256(record)
            self.verify()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._active = None

    def _dir(self, stage):
        return self.out / f"stage_{stage}"

    def _binding(self, stage):
        return {"stage": stage, "run_sha256": self.run_sha256,
                "previous_done_sha256": self._previous_done,
                "previous_summary_sha256": self._previous_summary,
                "cumulative_writes": sum(len(t["sources"]) for t in self.tasks[:stage])}

    def _validate_state(self, stage, receipt):
        import torch
        path = self._dir(stage) / "state.pt"
        _require(path.is_file() and not path.is_symlink(), f"missing snapshot {path}")
        task = self.tasks[stage - 1]
        expected = self._binding(stage)
        _match(receipt, dict(expected, task=task["task"], writes=len(task["sources"]),
                             source_chunks=len(task["sources"]), state_file_sha256=file_sha256(path)), path)
        # Read back the actual snapshot, not just counters supplied by the writer.
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _match(receipt, {"state_content_sha256": self.payload_sha256(payload)}, path)
        stats = receipt["statistics"]
        _match(stats, {"rows": len(payload["rows"])}, path)
        n = expected["cumulative_writes"]
        if self.metadata["method"] == "mean_slot":
            _match(payload, {"schema": MEAN_SLOT_SCHEMA}, path)
            _match(payload["commits"], {"D1": n}, path)
            _match(stats, {"commits": payload["commits"]}, path)
        else:
            _match(payload, {"schema": BUCKET_DELTA_SCHEMA}, path)
            _match(payload["counters"], {"write_blocks": n}, path)
            _match(stats, {"write_blocks": n}, path)

    def _snapshot(self, stage):
        root = self._dir(stage)
        if stage == 0:
            _require(not (root / "state.pt").exists() and not (root / "state.json").exists(),
                     "stage 0 must have empty memory")
            return {}
        receipt = _object(root / "state.json")
        seal = receipt.pop("receipt_sha256", None)
        _require(seal == _digest(receipt), f"stage {stage} state.json checksum differs")
        self._validate_state(stage, receipt)
        return {"state_json_sha256": file_sha256(root / "state.json"),
                "state_file_sha256": receipt["state_file_sha256"],
                "state_content_sha256": receipt["state_content_sha256"]}

    def _check_predictions(self, stage, summary):
        path = self._dir(stage) / "predictions.jsonl"
        _require(path.is_file() and not path.is_symlink(), f"missing predictions {path}")
        probes = self.stage_probes(self.tasks, stage)
        rows = []
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for i, probe in enumerate(probes, 1):
                line = stream.readline()
                where = f"stage {stage} prediction {i}"
                _require(line.endswith(b"\n"), f"{where} missing or truncated")
                digest.update(line)
                row = json.loads(line)
                _match(row, {**{k: probe[k] for k in ("id", "set", "task", "references")},
                             "stage": stage}, where)
                _require(type(row.get("completed")) is bool and isinstance(row.get("text"), str),
                         f"{where} invalid generation")
                tokens = row.get("token_ids")
                _require(isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens)
                         and len(tokens) <= self.metadata["max_new_tokens"], f"{where} invalid token IDs")
                _match(row, {"generated_tokens": len(tokens)}, where)
                _match(row, self.score(self.metadata["arm"], row, probe["references"]), where)
                rows.append(row)
            _require(not stream.read(1), f"stage {stage} contains extra predictions")
        _match(summary, {"stage": stage, "written_tasks": [t["task"] for t in self.tasks[:stage]],
                         "predictions_sha256": digest.hexdigest(), "scores": self.summarize(rows)}, path)
        before = summary.get("state_before_sha256")
        _require(isinstance(before, str) and re.fullmatch("[0-9a-f]{64}", before)
                 and before == summary.get("state_after_sha256"),
                 f"stage {stage} evaluation changed memory or state digest missing")
        return digest.hexdigest()

    def _finish(self, stage, *, publish):
        root = self._dir(stage)
        summary = _object(root / "summary.json")
        predictions = self._check_predictions(stage, summary)
        snapshot = self._snapshot(stage)
        if stage:
            _match(summary, {"state_before_sha256": snapshot["state_content_sha256"]}, root)
        committed = {**self._binding(stage), **snapshot,
                     "predictions_sha256": predictions, "summary_sha256": file_sha256(root / "summary.json")}
        done = root / "done.json"
        if publish:
            _require(not done.exists(), f"stage {stage} already committed")
            self.publish(done, committed)
        else:
            _require(canonical(_object(done)) == canonical(committed), f"stage {stage} done.json mismatch")
        self._previous_done = file_sha256(done)
        self._previous_summary = committed["summary_sha256"]
        self.summaries.append(summary)

    def verify(self):
        """Validate the entire durable prefix before allowing any further writes."""
        _require(self._stream is not None and self._active is None, "verify outside an idle locked session")
        _require(file_sha256(self.out / "run.json") == self.run_sha256, "run.json changed during the run")
        self.summaries = []
        self._previous_summary = self._previous_done = None
        roots = []
        for root in self.out.glob("stage_*"):
            if re.fullmatch(r"stage_[0-9]+\.incomplete\..+", root.name):
                continue
            _require(re.fullmatch(r"stage_[0-9]+", root.name) and root.is_dir() and not root.is_symlink(),
                     f"invalid stage directory {root}")
            roots.append(int(root.name[6:]))
        _require(sorted(roots) == list(range(len(roots))) and len(roots) <= len(self.tasks) + 1,
                 "stage gap or unexpected stage")
        for stage in sorted(roots):
            root = self._dir(stage)
            _require(root.is_dir(), f"noncanonical stage path {root}")
            if (root / "done.json").exists():
                self._finish(stage, publish=False)
            else:
                _require(stage == len(roots) - 1, f"stage gap after unfinished stage {stage}")
                if (root / "state.json").exists():
                    self._snapshot(stage)
        _require(not (self.out / "final_summary.json").exists() or self.last == len(self.tasks),
                 "final summary exists without a complete chain")
        return self.summaries

    def prepare(self, stage):
        """Archive a partial attempt, retaining only a verified state pair in place."""
        _require(self._stream is not None and self._active is None and stage == self.last + 1
                 and stage <= len(self.tasks), f"unexpected next stage {stage}")
        root = self._dir(stage)
        _require(not (root / "done.json").exists(), f"stage {stage} already committed")
        reuse = (root / "state.json").exists()
        if root.exists():
            archive = root.with_name(root.name + ".incomplete." + uuid.uuid4().hex)
            if reuse:
                self._snapshot(stage)
                leftovers = [p for p in root.iterdir() if p.name not in ("state.json", "state.pt")]
                if leftovers:
                    archive.mkdir()
                    for path in leftovers:
                        path.rename(archive / path.name)
                    _sync_dir(archive)
                    _sync_dir(root)
            else:
                root.rename(archive)
        root.mkdir(exist_ok=True)
        _sync_dir(self.out)
        self._active = stage
        return reuse

    def save_state(self, stage, state_dict):
        _require(self._active == stage and stage > 0, "no active write stage")
        path = self._dir(stage) / "state.json"
        _require(not path.exists(), "cannot overwrite a recovered state receipt")
        receipt = {**self._binding(stage), **state_dict}
        self._validate_state(stage, receipt)
        self.publish(path, dict(receipt, receipt_sha256=_digest(receipt)))

    def commit(self, stage, summary):
        _require(self._active == stage, f"stage {stage} not prepared")
        self.publish(self._dir(stage) / "summary.json", summary)
        self._finish(stage, publish=True)
        self._active = None

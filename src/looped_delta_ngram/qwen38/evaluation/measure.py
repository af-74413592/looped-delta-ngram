"""Synchronous native measurements with per-group receipts and disk-backed references."""
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from ...evaluation.drift import drift, reference_stage
from ...evaluation.journal import hash_value, read, require, sha
from ..mean_slot import evaluation as ev


def _probe(session, item, layers):
    ids, targets = item["ids"], item["targets"]
    out = session.probe(ids, targets, layers=layers)
    n = len(targets)
    require(n > 0 and n == out["target_tokens"] and len(ids) == out.get("prompt_tokens", len(ids))
            and math.isfinite(out["nll"]) and out["nll"] >= 0
            and math.isclose(out["nll"] * n, out["nll_sum"]), "invalid teacher-forced loss")
    row = dict(id=item["id"], target_tokens=n, nll_sum=out["nll_sum"], nll=out["nll"])
    if layers:
        row["prompt_tokens"] = len(ids)
        for name, dimensions in (("head", 2), ("layers", 3), ("logits", 2)):
            x = out[name]
            require(x.ndim == dimensions and x.shape[0] == 1 and x.numel()
                    and x.dtype.is_floating_point and torch.isfinite(x).all(), "invalid observation " + name)
            row[name] = x[0].detach().cpu().contiguous()
    else:
        start = item["start"]
        losses = out["token_nll"]
        require(type(start) is int and 0 < start < n and len(losses) == n
                and all(math.isfinite(v) and v >= 0 for v in losses)
                and math.isclose(sum(losses), row["nll_sum"]), "invalid answer span or token losses")
        answer_sum = sum(losses[start:])
        row.update(answer_tokens=n-start, answer_nll_sum=answer_sum, answer_nll=answer_sum/(n-start))
    return row


def _collect(session, items, memory_sha, scratch):
    """Interleave real requests. The last wave duplicates one real seat for idle ranks."""
    rank, size = session.rank, session.size
    local = []
    for first in range(0, len(items), size):
        index = first + rank
        real = index < len(items)

        def run_wave():
            row = _probe(session, items[index if real else first], scratch is not None)
            if real:
                local.append(row)

        # A malformed local result must not leave peers entering the next forward.
        ev.collective_preflight(session.runtime, run_wave)

    def finish():
        require(session.memory_sha256() == memory_sha, "native measurement changed memory")
        if scratch is not None:
            torch.save(local, scratch / f"{rank}.pt")

    ev.collective_preflight(session.runtime, finish)
    # Never pickle raw logits or hidden layers into distributed object collectives.
    return ev.gather_objects(session.runtime, local) if scratch is None else None


def _ordered(shards, items):
    by_id = {}
    for shard in shards:
        for row in shard:
            require(row["id"] not in by_id, "duplicate measurement")
            by_id[row["id"]] = row
    require(set(by_id) == {item["id"] for item in items}, "wrong native measurement population")
    return [by_id[item["id"]] for item in items]


def _check_result(journal, key, binding, ids):
    # get() verifies every artifact digest, including the reference tensors.
    result = journal.get(key)
    require(all(result[k] == v for k, v in binding.items())
            and [row["id"] for row in result["rows"]] == ids, "changed measurement binding " + key)
    if "stage" in binding and binding["stage"] == binding["reference_stage"]:
        files = read(journal.root / key / "receipt.json")["files"]
        require("reference.pt" in files, "missing drift reference digest")


def _drift_result(journal, key, binding, items, scratch, size):
    stage, ref_stage, group = binding["stage"], binding["reference_stage"], binding["group"]
    shards = (torch.load(scratch / f"{rank}.pt", map_location="cpu", weights_only=True)
              for rank in range(size))
    now = _ordered(shards, items)
    files = []
    if stage == ref_stage:
        baseline = now
        destination = journal.root / key / "reference.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = scratch / "reference.pt"
        with temp.open("wb") as stream:
            torch.save(now, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, destination)
        files.append("reference.pt")
    else:
        ref = f"drift/F{ref_stage}/{group}"
        _check_result(journal, ref, dict(stage=ref_stage, reference_stage=ref_stage, group=group),
                      [item["id"] for item in items])
        baseline = torch.load(journal.root / ref / "reference.pt", map_location="cpu", weights_only=True)
    metrics, rows = drift(now, baseline)
    journal.commit(key, dict(**binding, metrics=metrics, rows=rows), files=files)


def _group(session, journal, key, items, binding):
    is_drift = "stage" in binding
    ids = [p["id"] for p in items]
    require(items and len(ids) == len(set(ids)), "empty or duplicate native probes")

    def resume():
        if not (journal.root / key / "receipt.json").is_file():
            return False
        _check_result(journal, key, binding, ids)
        return True

    if ev.root_result(session.runtime, resume):
        return
    with ExitStack() as stack:
        scratch = None
        if is_drift:
            def make_scratch():
                return stack.enter_context(TemporaryDirectory(dir=journal.root, prefix=".measure-"))

            scratch = Path(ev.root_result(session.runtime, make_scratch))
        shards = _collect(session, items, binding["state_content_sha256"], scratch)

        def publish():
            if is_drift:
                _drift_result(journal, key, binding, items, scratch, session.size)
            else:
                journal.commit(key, dict(**binding, rows=_ordered(shards, items)))

        ev.root_result(session.runtime, publish)


def measure(session, spec, state, memory_sha, journal):
    """Enter on every EP rank with the same state. Only rank zero owns the journal."""
    groups = spec["drift"] if state.startswith("F") else {}
    losses = spec["nll"].get(state, {})
    if not groups and not losses:
        return

    def admission():
        require(session.memory_sha256() == memory_sha, "wrong native memory for measurement")
        return state, memory_sha, hash_value([groups, losses])

    ev.collective_preflight(session.runtime, admission)
    for name in sorted(groups):
        require(re.fullmatch(r"F[0-7]", state) and re.fullmatch(r"[a-z0-9_]+", name), "invalid drift group")
        stage = int(state[1:])
        group = groups[name]
        binding = dict(stage=stage, group=name, reference_stage=reference_stage(stage, group["learned"]),
                       state_content_sha256=memory_sha)
        _group(session, journal, f"drift/{state}/{name}", group["items"], binding)
    for name in sorted(losses):
        require(re.fullmatch(r"locomo/(self|empty|donor)/conv-[0-9]+", name), "invalid LoCoMo group")
        _group(session, journal, "nll/" + name, losses[name],
               dict(state=state, state_content_sha256=memory_sha))

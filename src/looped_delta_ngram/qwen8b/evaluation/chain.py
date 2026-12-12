"""Seven-task 35,000-write chain on the frozen 8B Mean-Slot / Bucket-Delta endpoints.

One memory state for the whole chain: never cleared, never partitioned; the
writer stays frozen. Each training row is one source block, i.e. one write, in
the order of papers 1 and 2 (SME -> NAV -> HYE -> AFB -> SQI -> MKD -> AMH).
Stage 0 answers with empty memory (closed book). After task k the state is
saved, then the 448 held-out test probes and the seen-support probes of the
tasks written so far are answered by native greedy decoding. Each stage before
another task also measures the next seen64 as a separate pre-write control.

Weights are read-only. The 8B VAL/TEST data are not touched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import unicodedata

import torch

from . import fast_paths
from .chain_storage import ChainStore
from .compat.chain_format import (
    BUCKET_DELTA_SCHEMA, BUCKET_PREPARATION_SCHEMAS, CHAIN_PROTOCOL, MEAN_SLOT_SCHEMA,
)
from .prepare_inputs import TASKS, canonical, file_sha256, load_inputs

HERE = Path(__file__).resolve().parent
ENDPOINT_STEP = 48322
MAX_NEW_TOKENS = 256
STAGES = len(TASKS) + 1
LOG_EVERY = 500
CHECKPOINT_SHA256 = {
    ("mean_slot", "R"): "bf9a6707b312047c69f13f903e0686cf08580d4b8c37535a079e5d853ead706b",
    ("mean_slot", "X"): "c2179ee298cd7654b6f32d02b743693acb17e8c42d09a79b2f4aabfb32709cc5",
    ("bucket_delta", "R"): "29c3308ac9ed16522a23a662edcb96b87ec25b3a9ca0ebe493535e29e1f4e1ae",
    ("bucket_delta", "X"): "050a20a3a0ecdfe32534d03156702903879b1ac5d62961f2d74f83f975c7150f",
}
PREPARED_CONTRACT_SHA256 = {
    "R": "73ef9dd7523ffc5955ac93a2b30f18cfc98a5b7228bbb7a8404cc71af4a4e29a",
    "X": "915b43cbf0a8902dbb96987fc1584b45d498710f0921022eb96154f43f401337",
}

# --------------------------------------------------------------------------- adapters

def _top_rows(entries, limit=16):
    return sorted(entries, key=lambda item: (-item["count"], item["row"]))[:limit]


def _chunked_norms(tensors, chunk=4096):
    norms = []
    for start in range(0, len(tensors), chunk):
        norms.append(torch.stack(tensors[start:start + chunk]).float().flatten(1).norm(dim=1).cpu())
    return torch.cat(norms) if norms else torch.zeros(0)


class MeanSlotChain:
    method = "mean_slot"

    def __init__(self, runner, *, max_new_tokens=MAX_NEW_TOKENS):
        from ...common.text import ENCODING_PREFIX
        self.runner = runner
        self.arm = runner.readout_arm
        self.max_new_tokens = max_new_tokens
        self.prefix_length = len(runner.pilot.ids(ENCODING_PREFIX))
        self.device = runner.pilot.device
        self.pruned_rows = 0

    def empty(self):
        return self.runner.empty()

    def source_chunks(self, text):
        from ...common.text import tokenize_source_blocks
        return tokenize_source_blocks(self.runner.pilot.tokenizer, [text],
                                      max_block_tokens=self.runner.max_block_tokens)

    @torch.no_grad()
    def write(self, state, text):
        """MeanSlotRunner.write_blocks, continued from an existing state."""
        runner, writer = self.runner, self.runner.writer
        for ids in self.source_chunks(text):
            hidden, embeddings = runner.encode(ids, state)
            features = writer.excess_pool.feature_quadruples(
                hidden, runner.last_attention, prefix_length=self.prefix_length,
                right_window=writer.config.right_window, dtype=writer.head_embedding.weight.dtype)
            state = runner.write_encoded_block(state, ids, hidden, embeddings, feature_quadruples=features)
            self.pruned_rows += state.last_budget["rows_before"] - state.last_budget["rows_after"]
            # These native training diagnostics never enter the read or write equations.
            state.cap_observations.clear()
            state.beta_values["D1"].clear()
        return state

    @torch.no_grad()
    def generate(self, state, question):
        result = self.runner.generate_question(state, question, limit=self.max_new_tokens)
        prompt_tokens = int(result["prompt_tokens"])
        trace = result["read_trace"]
        return {"text": result["text"], "completed": bool(result["completed"]),
                "generated_tokens": int(result["generated_tokens"]), "token_ids": list(result["tokens"]),
                "prompt_tokens": prompt_tokens,
                "prompt_hits": sum(item["order"] > 0 for item in trace[:prompt_tokens]),
                "generated_hits": sum(item["order"] > 0 for item in trace[prompt_tokens:])}

    def statistics(self, state):
        rows = list(state.delta)
        norms = _chunked_norms([state.delta[row] for row in rows])
        entries = [{"row": list(row), "key": list(state.row_keys[row]), "count": state.counts[row],
                    "norm": float(norms[i]), "cap": state.row_caps[row], "mask": float(state.masks[row])}
                   for i, row in enumerate(rows)]
        counts = [state.counts[row] for row in rows]
        return {"rows": len(rows), "rows_by_order": dict(sorted(Counter(r[0] + 1 for r in rows).items())),
                "pruned_rows": self.pruned_rows, "collision_replacements": state.collision_replacements,
                "collision_dropped_events": state.collision_dropped_events,
                "commits": dict(state.commits), "events": dict(state.events), "budget": dict(state.last_budget),
                "count_mean": sum(counts) / len(counts) if counts else 0., "count_max": max(counts, default=0),
                "norm_mean": float(norms.mean()) if len(norms) else 0., "norm_max": float(norms.max()) if len(norms) else 0.,
                "top_rows_by_count": _top_rows(entries)}

    def save(self, state, path=None):
        rows = list(state.delta)
        for name in ("counts", "row_keys", "row_caps", "scores", "masks"):
            if set(getattr(state, name)) != set(rows):
                raise RuntimeError("Mean-Slot row mappings disagree after a completed write")
        empty = torch.zeros(0)

        def stack(name):
            values = [getattr(state, name)[row].detach().cpu() for row in rows]
            return torch.stack(values) if values else empty
        payload = {"schema": MEAN_SLOT_SCHEMA, "owner": state.owner,
                   "rows": [list(row) for row in rows], "row_keys": [list(state.row_keys[r]) for r in rows],
                   "counts": [state.counts[r] for r in rows], "row_caps": [state.row_caps[r] for r in rows],
                   "delta": stack("delta"), "scores": stack("scores"), "masks": stack("masks"),
                   "commits": dict(state.commits), "events": dict(state.events),
                   "collision_replacements": state.collision_replacements,
                   "collision_dropped_events": state.collision_dropped_events,
                   "last_budget": dict(state.last_budget)}
        if path is not None:
            _atomic_torch_save(payload, path)
        return payload_sha256(payload)

    def load(self, path):
        from ..mean_slot.memory import MeanSlotState
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != MEAN_SLOT_SCHEMA:
            raise ValueError("not a Mean-Slot chain state")
        state = MeanSlotState(owner=payload["owner"])
        delta = payload["delta"].to(self.device)
        scores = payload["scores"].to(self.device)
        masks = payload["masks"].to(self.device)
        for i, row in enumerate(payload["rows"]):
            row = tuple(row)
            state.delta[row] = delta[i].clone()
            state.scores[row] = scores[i].clone()
            state.masks[row] = masks[i].clone()
            state.row_keys[row] = tuple(payload["row_keys"][i])
            state.counts[row] = payload["counts"][i]
            state.row_caps[row] = payload["row_caps"][i]
        del delta, scores, masks
        state.commits, state.events = dict(payload["commits"]), dict(payload["events"])
        state.collision_replacements = payload["collision_replacements"]
        state.collision_dropped_events = payload["collision_dropped_events"]
        state.last_budget = dict(payload["last_budget"])
        return state

    def write_metrics(self):
        return None


class BucketDeltaChain:
    method = "bucket_delta"

    def __init__(self, runner, *, max_new_tokens=MAX_NEW_TOKENS):
        self.runner = runner
        self.arm = runner.readout_arm
        self.max_new_tokens = max_new_tokens
        self.device = runner.memory.device

    def empty(self):
        return self.runner.memory.empty()

    def source_chunks(self, text):
        from ...common.text import tokenize_source_blocks
        return tokenize_source_blocks(self.runner.backbone.tokenizer, [text],
                                      max_block_tokens=self.runner.write_block_tokens)

    @torch.no_grad()
    def write(self, state, text):
        updated = self.runner.write_sources([text], state)
        return fast_paths.compact_bucket_write(state, updated)

    @torch.no_grad()
    def generate(self, state, question):
        from ...common.text import question_prompt
        out = self.runner.generate(state, {"question": question}, max_new_tokens=self.max_new_tokens,
                                   use_cache=True)
        ids, completed = list(out["token_ids"]), bool(out["stopped_on_eos"])
        if completed:
            ids = ids[:-1]
        backbone = self.runner.backbone
        prompt = backbone.ids(question_prompt(backbone.tokenizer, question, arm=self.arm))
        row_keys = {row_id: row.key for row_id, row in state.rows.items()}
        consumed = ids if completed else ids[:-1]
        rows = self.runner.memory.addressing.read_rows(list(prompt) + consumed, row_keys)
        return {"text": out["text"], "completed": completed, "generated_tokens": len(ids), "token_ids": ids,
                "prompt_tokens": len(prompt),
                "prompt_hits": sum(row is not None for row in rows[:len(prompt)]),
                "generated_hits": sum(row is not None for row in rows[len(prompt):])}

    def statistics(self, state):
        memory = self.runner.memory
        rows = list(state.rows)
        norms = _chunked_norms([state.rows[r].matrix for r in rows])
        entries = [{"row": list(r), "key": list(state.rows[r].key), "count": state.rows[r].blocks,
                    "norm": float(norms[i]), "cap": state.rows[r].cap, "mask": float(state.rows[r].mask),
                    "frequency": state.rows[r].frequency} for i, r in enumerate(rows)]
        counts = [state.rows[r].blocks for r in rows]
        return {"rows": len(rows), "rows_by_order": dict(sorted(Counter(r[0] + 1 for r in rows).items())),
                "native_statistics": memory.state_statistics(state),
                "storage": fast_paths.bucket_storage_stats(state),
                "write_blocks": state.write_blocks, "events": state.events,
                "collision_dropped": state.collision_dropped, "collision_replacements": state.collision_replacements,
                "pruned_rows": state.pruned_rows,
                "count_mean": sum(counts) / len(counts) if counts else 0., "count_max": max(counts, default=0),
                "top_rows_by_count": _top_rows(entries)}

    _TENSORS = ("matrix", "score", "mask", "occupancy", "mean", "event_counts")

    def save(self, state, path=None):
        rows = list(state.rows)
        payload = {"schema": BUCKET_DELTA_SCHEMA,
                   "rows": [list(r) for r in rows], "keys": [list(state.rows[r].key) for r in rows],
                   "blocks": [state.rows[r].blocks for r in rows], "caps": [state.rows[r].cap for r in rows],
                   "frequencies": [state.rows[r].frequency for r in rows],
                   "counters": {name: getattr(state, name) for name in
                                ("write_blocks", "events", "collision_dropped", "collision_replacements", "pruned_rows")}}
        for name in self._TENSORS:
            values = [getattr(state.rows[r], name).detach().cpu() for r in rows]
            payload[name] = torch.stack(values) if values else torch.zeros(0)
        if path is not None:
            _atomic_torch_save(payload, path)
        return payload_sha256(payload)

    def load(self, path):
        from ..bucket_delta.memory import MemoryState, RowState
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != BUCKET_DELTA_SCHEMA:
            raise ValueError("not a Bucket-Delta chain state")
        tensors = {name: payload[name].to(self.device) for name in self._TENSORS}
        rows = {}
        for i, row in enumerate(payload["rows"]):
            rows[tuple(row)] = RowState(tuple(payload["keys"][i]), tensors["matrix"][i], payload["blocks"][i],
                                        payload["caps"][i], payload["frequencies"][i], tensors["score"][i],
                                        tensors["mask"][i], tensors["occupancy"][i], tensors["mean"][i],
                                        tensors["event_counts"][i])
        return fast_paths.compact_bucket_write(None, MemoryState(rows=rows, **payload["counters"]))

    def write_metrics(self):
        summary = self.runner.write_metrics()
        self.runner.reset_write_metrics()
        return summary


# --------------------------------------------------------------------------- loading

def load_mean_slot(run_dir, checkpoint, *, device, arm):
    from ..mean_slot.checkpoint import load_checkpoint
    expected = CHECKPOINT_SHA256[("mean_slot", arm)]
    runner, _config, _contract, receipt = load_checkpoint(run_dir, checkpoint, device=device)
    if (receipt["readout_arm"], receipt["step"], receipt["checkpoint_sha256"]) != (arm, ENDPOINT_STEP, expected):
        runner.close()
        raise ValueError("Mean-Slot endpoint identity differs: " + json.dumps(receipt, default=str))
    return runner, {"run_dir": str(run_dir), "checkpoint": str(checkpoint), "checkpoint_sha256": expected,
                    "step": receipt["step"], "writer_sha256": receipt["writer_sha256"]}


def load_bucket_delta(prepared, checkpoint, *, device, arm):
    from ...compat.bucket_checkpoint import adapt_run_config
    from ..bucket_delta.checkpoint import load_checkpoint
    from ..bucket_delta.training import build_runner, canonical_hash
    payload = json.loads(Path(prepared).read_text(encoding="utf-8"))
    contract = payload["contract"]
    if (payload.get("schema") not in BUCKET_PREPARATION_SCHEMAS
            or canonical_hash(contract) != payload["contract_sha256"]
            or payload["contract_sha256"] != PREPARED_CONTRACT_SHA256[arm]):
        raise ValueError("unexpected Bucket-Delta preparation for arm " + arm)
    config = adapt_run_config(contract["config"])
    if config.get("readout_arm") != arm:
        raise ValueError("prepared readout arm differs")
    config["device"] = device
    expected = CHECKPOINT_SHA256[("bucket_delta", arm)]
    if file_sha256(Path(checkpoint)) != expected:
        raise ValueError("incorrect Bucket-Delta endpoint file")
    for name in ("frequencies", "cap_calibration", "pool_calibration", "tokenizer_verification", "model_manifest"):
        if file_sha256(Path(config[name])) != contract["artifacts"][name]["sha256"]:
            raise ValueError("archived artifact changed: " + name)
    for name, digest in contract["model_metadata"].items():
        if file_sha256(Path(config["model_path"]) / name) != digest:
            raise ValueError("backbone metadata changed: " + name)
    runner = build_runner(config, restore_center=True)
    loaded = load_checkpoint(checkpoint, runner.memory, restore_rng=False, strict=True, expected_readout_arm=arm)
    if loaded["step"] != ENDPOINT_STEP or loaded["sha256"] != expected or runner.readout_arm != arm:
        raise ValueError("Bucket-Delta endpoint identity differs")
    runner.memory.eval()
    runner.backbone.base.eval()
    return runner, {"prepared": str(prepared), "prepared_contract_sha256": payload["contract_sha256"],
                    "checkpoint": str(checkpoint), "checkpoint_sha256": expected, "step": loaded["step"]}


# --------------------------------------------------------------------------- scoring

def nfc(text):
    return unicodedata.normalize("NFC", text.strip())


def score(arm, generation, references):
    """Answer field by the shared 8B lenient parser; the seven-task exact rule is
    NFC/outer-whitespace equality with any reference (case and accents count);
    normalized EM is the 8B headline rule. Both require normal EOS."""
    from ...common.scoring import normalize_squad_answer, score_output
    completed = generation["completed"]
    base = score_output(generation["text"], completed, references[0], arm=arm)
    field = base["loose_answer_field"]
    exact = bool(completed and any(nfc(field) == nfc(r) for r in references))
    return {"answer_field": field,
            "exact": exact, "valid_exact": exact and base["format_valid"],
            "raw_exact": any(nfc(generation["text"]) == nfc(r) for r in references),
            "truncated": not completed,
            "normalized_em": bool(completed and any(
                normalize_squad_answer(field) == normalize_squad_answer(r) for r in references)),
            "format_valid": bool(base["format_valid"]), "explicit_recall": bool(base["explicit_recall"]),
            "answer_lines": base["answer_line_count"]}


def summarize(rows):
    groups = defaultdict(Counter)
    for row in rows:
        for key in ((row["set"], row["task"]), (row["set"], "total")):
            group = groups[key]
            group["n"] += 1
            for name in ("exact", "normalized_em", "valid_exact", "raw_exact", "truncated", "completed", "format_valid", "explicit_recall"):
                group[name] += int(row[name])
            group["prompt_hit_questions"] += int(row["prompt_hits"] > 0)
            group["generated_tokens"] += row["generated_tokens"]
    result = defaultdict(dict)
    for (name, task), counts in groups.items():
        result[name][task] = dict(counts)
    return {name: dict(tasks) for name, tasks in result.items()}


def stage_probes(tasks, stage):
    probes = [probe for task in tasks for probe in task["test"]]
    written = tasks if stage == 0 else tasks[:stage]
    probes += [probe for task in written for probe in task["seen"]]
    if 0 < stage < len(tasks):
        probes.extend({**p, "set": "pre"} for p in tasks[stage]["seen"])
    return probes


# --------------------------------------------------------------------------- files

def _fsync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_bytes(path, data: bytes):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def publish_json(path, value):
    _atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf-8"))


def payload_sha256(payload):
    """Content identity of a snapshot; torch.save bytes carry a random serialization id."""
    digest = hashlib.sha256()
    for name in sorted(payload):
        value = payload[name]
        digest.update(name.encode() + b"\0")
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            digest.update(repr((str(value.dtype), tuple(value.shape))).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy())
        else:
            digest.update(canonical(value))
    return digest.hexdigest()


def _atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def code_sha256():
    """Record installed Qwen3-8B and shared Python sources for provenance."""
    files = {name: file_sha256(HERE / name) for name in ("chain.py", "fast_paths.py", "prepare_inputs.py", "chain_storage.py")}
    package = HERE.parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        rel = path.relative_to(package)
        if "__pycache__" not in rel.parts and "qwen38" not in rel.parts:
            digest.update(rel.as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    files["looped_delta_ngram"] = digest.hexdigest()
    return files


# --------------------------------------------------------------------------- chain

class _Log:
    def __init__(self, path, echo=True):
        self.path, self.echo = Path(path), echo

    def __call__(self, **record):
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        if self.echo:
            print(line, flush=True)


def _evaluate(chain, state, tasks, stage, stage_dir, log):
    probes = stage_probes(tasks, stage)
    rows = []
    started = time.perf_counter()
    path = stage_dir / "predictions.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for number, probe in enumerate(probes, 1):
            tick = time.perf_counter()
            generation = chain.generate(state, probe["question"])
            row = {"id": probe["id"], "set": probe["set"], "task": probe["task"], "stage": stage,
                   "references": probe["references"], "text": generation["text"],
                   "completed": generation["completed"], "generated_tokens": generation["generated_tokens"],
                   "token_ids": generation["token_ids"], "prompt_tokens": generation["prompt_tokens"],
                   "prompt_hits": generation["prompt_hits"], "generated_hits": generation["generated_hits"],
                   "seconds": round(time.perf_counter() - tick, 4),
                   **score(chain.arm, generation, probe["references"])}
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if number == 1 or number % 64 == 0 or number == len(probes):
                log(event="evaluate", stage=stage, done=number, total=len(probes),
                    exact=sum(r["exact"] for r in rows), seconds=round(time.perf_counter() - started, 1))
        os.fsync(stream.fileno())
    return rows, time.perf_counter() - started, file_sha256(path)


def run_chain(chain, inputs, out_dir, *, metadata, stop_after_stage=None, echo=True):
    """Run or resume the chain. Returns the final summary (None if stopped early)."""
    content = inputs["content"]
    tasks = content["tasks"]
    if tuple(t["task"] for t in tasks) != TASKS:
        raise ValueError("chain inputs must hold the seven tasks in order")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metadata = {**metadata, "protocol": CHAIN_PROTOCOL, "method": chain.method, "arm": chain.arm,
                "inputs_content_sha256": inputs["content_sha256"], "max_new_tokens": chain.max_new_tokens}
    with ChainStore(out, metadata, tasks, stage_probes=stage_probes, score=score, summarize=summarize,
                    payload_sha256=payload_sha256, publish_json=publish_json) as store:
        return _run_locked(chain, tasks, out, store, stop_after_stage, echo)


def _run_locked(chain, tasks, out, store, stop_after_stage, echo):
    log = _Log(out / "log.jsonl", echo=echo)
    def restore(stage):
        root = out / f"stage_{stage}"
        current = chain.load(root / "state.pt")
        receipt = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if chain.method == "mean_slot":
            chain.pruned_rows = receipt["statistics"]["pruned_rows"]
        if chain.save(current) != receipt["state_content_sha256"]:
            raise RuntimeError("loaded snapshot content differs")
        return current

    last = store.last
    state = restore(last) if last >= 1 else chain.empty()
    if last >= 0:
        resume_info = {"event": "resume", "completed_stage": last}
        if store.code_sha256_changed:
            resume_info["code_sha256_changed"] = True
            resume_info["code_sha256"] = store.metadata.get("code_sha256")
        log(**resume_info)
    for stage in range(last + 1, STAGES):
        reuse = store.prepare(stage)
        stage_dir = out / f"stage_{stage}"
        if reuse:
            state = restore(stage)
            log(event="state_loaded", stage=stage)
            before = chain.save(state)
        elif stage >= 1:
            task = tasks[stage - 1]
            started = time.perf_counter()
            prior = state.pruned_rows if chain.method == "bucket_delta" else chain.pruned_rows
            for number, source in enumerate(task["sources"], 1):
                if len(chain.source_chunks(source["text"])) != 1:
                    raise RuntimeError("each example must be one block")
                state = chain.write(state, source["text"])
                if number % LOG_EVERY == 0 or number == len(task["sources"]):
                    elapsed = time.perf_counter() - started
                    rows = len(state.delta) if chain.method == "mean_slot" else len(state.rows)
                    extra = {}
                    if chain.method == "bucket_delta":
                        extra.update(fast_paths.bucket_storage_stats(state))
                        if extra["storage_bytes"] != extra["logical_bytes"]:
                            raise RuntimeError("shared batch backing storage retained")
                    if torch.device(chain.device).type == "cuda":
                        extra.update(allocated=torch.cuda.memory_allocated(chain.device),
                                     peak=torch.cuda.max_memory_allocated(chain.device),
                                     reserved=torch.cuda.memory_reserved(chain.device))
                    log(event="write", stage=stage, task=task["task"], written=number,
                        total=len(task["sources"]), rows=rows, seconds=round(elapsed, 1),
                        writes_per_second=round(number / elapsed, 3), **extra)
            duration = time.perf_counter() - started
            before = chain.save(state, stage_dir / "state.pt")
            stats = chain.statistics(state)
            stats["stage_pruned_rows"] = stats["pruned_rows"] - prior
            store.save_state(stage, {
                "stage": stage, "task": task["task"], "writes": len(task["sources"]),
                "source_chunks": len(task["sources"]), "write_seconds": duration,
                "state_content_sha256": before, "state_file_sha256": file_sha256(stage_dir / "state.pt"),
                "statistics": stats, "write_metrics": chain.write_metrics()})
        else:
            before = chain.save(state)
        rows, eval_seconds, predictions_sha = _evaluate(chain, state, tasks, stage, stage_dir, log)
        after = chain.save(state)
        if before != after:
            raise RuntimeError(f"stage {stage}: evaluation mutated the memory")
        summary = {"stage": stage, "written_tasks": list(TASKS[:stage]), "evaluation_seconds": eval_seconds,
                   "state_before_sha256": before, "state_after_sha256": after,
                   "predictions_sha256": predictions_sha, "scores": summarize(rows)}
        if stage == 0:
            summary["statistics"] = chain.statistics(state)
        store.commit(stage, summary)
        log(event="stage_done", stage=stage, test_exact=summary["scores"]["test"]["total"]["exact"],
            seen_exact=summary["scores"].get("seen", {}).get("total", {}).get("exact"))
        if stop_after_stage is not None and stage >= stop_after_stage:
            return None
    final = final_summary(out, store.verify())
    publish_json(out / "final_summary.json", final)
    log(event="chain_done")
    return final


def final_summary(out, stages):
    triangle = {}
    for name in ("test", "seen"):
        for metric in ("exact", "normalized_em"):
            triangle[f"{name}_{metric}"] = [
                {task: s["scores"].get(name, {}).get(task, {}).get(metric) for task in (*TASKS, "total")}
                for s in stages]
    acquisition = []
    for index, task in enumerate(TASKS, 1):
        cell = lambda k, metric: stages[k]["scores"]["test"][task][metric]  # noqa: E731
        acquisition.append({"task": task, "before_exact": cell(index - 1, "exact"),
                            "after_exact": cell(index, "exact"), "final_exact": cell(STAGES - 1, "exact"),
                            "before_normalized_em": cell(index - 1, "normalized_em"),
                            "after_normalized_em": cell(index, "normalized_em"),
                            "final_normalized_em": cell(STAGES - 1, "normalized_em")})
    seen = []
    for i, task in enumerate(TASKS, 1):
        pre = stages[i-1]["scores"]["seen" if i==1 else "pre"][task]
        seen.append({"task":task, "before":pre, "after":stages[i]["scores"]["seen"][task],
                     "final":stages[-1]["scores"]["seen"][task]})
    return {"stages": STAGES, "triangle": triangle, "test_before_after_final": acquisition,
            "seen_before_after_final": seen,
            "summary_sha256": [file_sha256(out / f"stage_{k}" / "summary.json") for k in range(STAGES)]}


# --------------------------------------------------------------------------- CLI

def hardware_trial(chain, inputs, out):
    """Detached probe stream. No stage data from the trial enters the formal run."""
    import tempfile
    tasks = inputs["content"]["tasks"]
    state = chain.empty()
    prompt = tasks[0]["test"][0]["question"]
    probe = chain.generate(state, prompt)
    for record in tasks[0]["sources"][:64]:
        state = chain.write(state, record["text"])
    stats = chain.statistics(state)
    if "storage" in stats and stats["storage"]["storage_bytes"] != stats["storage"]["logical_bytes"]:
        raise RuntimeError("backing storage mismatch")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        p = Path(tmp) / "trial.pt"
        before = chain.save(state, p)
        gen = chain.generate(state, prompt)
        restored = chain.load(p)
        if before != chain.save(state) or before != chain.save(restored):
            raise RuntimeError("trial snapshot content differs")
        repeat = chain.generate(restored, prompt)
        if repeat != gen:
            raise RuntimeError("trial snapshot generation differs")
        state = chain.write(restored, tasks[0]["sources"][64]["text"])
        if chain.method == "bucket_delta":
            stats["after_resume_storage"] = fast_paths.bucket_storage_stats(state)
            if stats["after_resume_storage"]["storage_ratio"] > 1.0 or state.write_blocks != 65:
                raise RuntimeError("restored storage or count differs")
        elif state.commits["D1"] != 65:
            raise RuntimeError("restored write count differs")
    peak = torch.cuda.max_memory_allocated(chain.device) if torch.device(chain.device).type == "cuda" else None
    return {"empty_tokens": probe["token_ids"], "empty_completed": probe["completed"],
            "snapshot_sha256": before, "resumed_writes": 65, "stats_at_64": stats,
            "peak": peak, "method": chain.method}


def check_trial_pair(gate):
    """Validate both preflight receipts before allowing either worker to write."""
    receipts = []
    for method in ("mean_slot", "bucket_delta"):
        trial = json.loads((Path(gate) / f"{method}.ready.json").read_bytes())
        if trial["method"] != method or trial["resumed_writes"] != 65:
            raise RuntimeError("incorrect preflight receipt for " + method)
        receipts.append(trial)
    first, second = receipts
    for field in ("empty_tokens", "empty_completed"):
        if first[field] != second[field]:
            raise RuntimeError("empty-memory trial differs: " + field)
    for field in ("inputs_content_sha256", "arm", "step"):
        if first["identity"][field] != second["identity"][field]:
            raise RuntimeError("worker identity differs: " + field)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=("mean_slot", "bucket_delta"), required=True)
    parser.add_argument("--arm", choices=("R", "X"), default="R")
    parser.add_argument("--run-dir", help="Mean-Slot run directory holding config.json")
    parser.add_argument("--prepared", help="Bucket-Delta prepared_formal_<arm>.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--inputs-sha256", required=True, help="expected chain input content sha256")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--native", action="store_true", help="disable the exact-value fast paths")
    parser.add_argument("--gate", type=Path, help="fresh, per-launch two-worker rendezvous directory")
    parser.add_argument("--stop-after-stage", type=int, choices=range(STAGES))
    args = parser.parse_args(argv)
    inputs = load_inputs(args.inputs)
    if inputs["content_sha256"] != args.inputs_sha256:
        raise ValueError("chain inputs differ from the pinned sha256")
    if args.method == "mean_slot":
        if not args.run_dir:
            parser.error("--run-dir is required for mean_slot")
        runner, identity = load_mean_slot(args.run_dir, args.checkpoint, device=args.device, arm=args.arm)
        chain = MeanSlotChain(runner)
        fast = {} if args.native else fast_paths.install_mean_slot(runner)
    else:
        if not args.prepared:
            parser.error("--prepared is required for bucket_delta")
        runner, identity = load_bucket_delta(args.prepared, args.checkpoint, device=args.device, arm=args.arm)
        chain = BucketDeltaChain(runner)
        fast = {} if args.native else fast_paths.install_bucket_delta()
    import transformers
    metadata = {**identity, "fast_paths": fast, "code_sha256": code_sha256(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(),
                "device_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "cpu",
                "test_executed": False}
    metadata.update(inputs_content_sha256=inputs["content_sha256"], arm=chain.arm, deterministic=torch.are_deterministic_algorithms_enabled(),
                    cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                    allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    compact_bucket=True, qa_benchmark_test_executed=False)
    try:
        if args.gate:
            trial = hardware_trial(chain, inputs, args.gate)
            chain.write_metrics()
            if chain.method == "mean_slot":
                chain.pruned_rows = 0
                runner.sources.clear()
            if torch.device(chain.device).type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(chain.device)
            publish_json(args.gate / (chain.method + ".ready.json"), {**trial, "identity":metadata})
            deadline = time.monotonic() + 900
            while True:
                if (args.gate / "abort").exists() or time.monotonic() > deadline:
                    raise RuntimeError("trial pair was not released")
                if (args.gate / "go").is_file():
                    check_trial_pair(args.gate)
                    break
                time.sleep(1)
        run_chain(chain, inputs, args.out, metadata=metadata, stop_after_stage=args.stop_after_stage)
    finally:
        if fast:
            if args.method == "mean_slot":
                fast_paths.uninstall_mean_slot(runner)
            else:
                fast_paths.uninstall_bucket_delta()
        if hasattr(runner, "close"):
            runner.close()


if __name__ == "__main__":
    main()

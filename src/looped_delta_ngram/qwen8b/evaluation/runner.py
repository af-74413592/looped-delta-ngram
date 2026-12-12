"""Evaluate both sealed endpoints, or measure drift over all eight memory states."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path

import torch
import transformers

from . import chain as c, probe_data
from .chain_storage import _lock
from .drift import run_drift
from .forward import FrozenForward, STOP_IDS
from .journal import Journal, guard, read, require, sha
from .prompts import CODE_PROTOCOL, MATH_PROTOCOL, check_pilot, math_items, render_code, render_math

INPUTS = "77e9cef61dedb9d2b6f2cd8e98fd7df0fdfd338378f8e27c71dbb9d2bb7bbe14"
SUITES = ("drift", "math", "code", "locomo")


def verify_source(c, root, method, inputs):
    """Only open a completed source run. The exclusive lock prevents a simultaneous resume."""
    from .chain_storage import ChainStore
    out = root / (method + "_R")
    require((out / "final_summary.json").is_file() and (out / "stage_7/done.json").is_file()
            and (out / ".chain.lock").exists(), "source chain is not finished")
    run = read(out / "run.json")
    pinned = sha(out / "run.json")
    expected = {"protocol": c.CHAIN_PROTOCOL, "method": method, "arm": "R", "step": c.ENDPOINT_STEP,
                "inputs_content_sha256": INPUTS,
                "checkpoint_sha256": c.CHECKPOINT_SHA256[method, "R"]}
    require(all(run.get(k) == v for k, v in expected.items()), "source chain identity mismatch")
    meta = {k: v for k, v in run.items() if k not in ("started", "chain_run_id")}
    with ChainStore(out, meta, inputs["content"]["tasks"], stage_probes=c.stage_probes, score=c.score,
                    summarize=c.summarize, payload_sha256=c.payload_sha256, publish_json=c.publish_json) as store:
        require(store.run_sha256 == pinned and read(out / "run.json") == run, "source changed while locking")
        require(store.last == 7 and c.final_summary(out, store.summaries) == read(out / "final_summary.json"),
                "source chain summary mismatch")
        seals = [read(out / f"stage_{i}/done.json") for i in range(8)]
    return run, seals


@contextmanager
def model_for(c, run, device):
    """Scope global acceleration hooks to one verified run, including failed setup."""
    mean = run["method"] == "mean_slot"
    if mean:
        runner, identity = c.load_mean_slot(run["run_dir"], run["checkpoint"], device=device, arm="R")
    else:
        runner, identity = c.load_bucket_delta(run["prepared"], run["checkpoint"], device=device, arm="R")
    with ExitStack() as cleanup:
        if hasattr(runner, "close"):
            cleanup.callback(runner.close)
        require(all(run[k] == v for k, v in identity.items()), "endpoint differs from source")
        adapter = c.MeanSlotChain(runner) if mean else c.BucketDeltaChain(runner)
        fast = {}
        if run["fast_paths"]:
            if mean:
                fast = c.fast_paths.install_mean_slot(runner)
                cleanup.callback(c.fast_paths.uninstall_mean_slot, runner)
            else:
                fast = c.fast_paths.install_bucket_delta()
                cleanup.callback(c.fast_paths.uninstall_bucket_delta)
        require(fast == run["fast_paths"], "reader differs from source")
        yield adapter


def load_state(chain, path, stage, seals):
    if stage == 0:
        return chain.empty()
    file = path / f"stage_{stage}/state.pt"
    seal = seals[stage]
    require(sha(file) == seal["state_file_sha256"], "wrong snapshot file")
    state = chain.load(file)
    require(chain.save(state) == seal["state_content_sha256"], "wrong restored snapshot content")
    return state


def batches(journal, key, items, fn, check, batch_size, pilot=None):
    out = []
    for i in range(0, len(items), batch_size):
        part = items[i:i+batch_size]
        unit = f"{key}/parts/{i:05d}"
        if not journal.done(unit):
            rows = [fn(p) for p in part]
            check()
            journal.commit(unit, rows)
        rows = journal.get(unit)
        require([r.get("id", r.get("task_id")) for r in rows] == [p["id"] for p in part], "wrong query order")
        if i == 0 and pilot is not None:
            pilot(rows)
        out.extend(rows)
    return out


def endpoints(adapter, f, journal, prompts, state_at, run, states):
    records = []
    for stage in (0, 7):
        state = state_at(stage)
        digest = states[f"F{stage}"]
        guard(adapter, state, digest)
        for kind, questions in prompts.items():
            key = f"answers/F{stage}/{kind}"
            protocol = MATH_PROTOCOL if kind == "math" else CODE_PROTOCOL
            if not journal.done(key):
                def generate(p):
                    return f.answer(state, p, budget=protocol["max_new_tokens"],
                                    stop_strings=protocol["stop_strings"])

                rows = batches(journal, key, questions, generate, lambda: guard(adapter, state, digest), 8,
                               pilot=check_pilot if kind == "math" else None)
                out = journal.root / key
                trace = out / "trace.jsonl"
                c._atomic_bytes(trace, b"".join(c.canonical(r) + b"\n" for r in rows))
                meta = dict(suite=kind, method=adapter.method, stage=stage, status="completed",
                            source_checkpoint=run["checkpoint"], source_run=run["chain_run_id"],
                            state_content_sha256=digest, trace_sha256=sha(trace), protocol=protocol, n=len(rows))
                c.publish_json(out / "summary.json", meta)
                journal.commit(key, meta, files=["summary.json", "trace.jsonl"])
            records.append(journal.get(key))
        del state
    return records


def run(args):
    base = args.chain_root.resolve()
    dest = args.out.resolve() / args.method
    require(not dest.is_relative_to(base), "use an independent output tree")
    suites = set(args.suite)
    require(len(suites) == len(args.suite), "duplicate suite")
    inputs = c.load_inputs(args.inputs or base / "inputs/chain_inputs.json")
    require(inputs["content_sha256"] == INPUTS, "changed seven-task population")
    run, seals = verify_source(c, base, args.method, inputs)
    if "locomo" in suites:
        from . import locomo
        conversations = locomo.load_locomo(args.locomo)
    if suites - {"locomo"}:
        probes = probe_data.load_probes(args.data / probe_data.PROBE_FOLDER)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with _lock(dest.parent / ("." + args.method + ".lock")):
        with model_for(c, run, args.device) as adapter:
            f = FrozenForward(adapter)
            require(set(f.backbone.base.generation_config.eos_token_id) == set(STOP_IDS),
                    "backbone stop IDs differ")
            prompts = {}
            if "math" in suites:
                prompts["math"] = render_math(f.tokenizer, math_items(probes))
            if "code" in suites:
                prompts["code"] = render_code(f.tokenizer, probes)
            states = {"F0": adapter.save(adapter.empty()), "F7": seals[7]["state_content_sha256"]}
            questions = [p for group in prompts.values() for p in group]
            identity = dict(protocol="qwen8b_evaluation", source_run=run, commits=seals,
                            state_content_sha256=states, suites=sorted(suites),
                            retention=probe_data.RECORDS_SHA256 if suites - {"locomo"} else None,
                            generation={"math": MATH_PROTOCOL, "code": CODE_PROTOCOL},
                            rendered_prompt_sha256={p["id"]: p["rendered_prompt_sha256"] for p in questions},
                            input_ids_sha256={p["id"]: p["input_ids_sha256"] for p in questions},
                            scripts=c.code_sha256(), device=args.device,
                            torch=str(torch.__version__), transformers=str(transformers.__version__))
            if "locomo" in suites:
                identity.update(locomo=locomo.DATA_SHA256, donor=locomo.DONOR_SHA256,
                                locomo_protocol=locomo.PROTOCOL, prompts_sha256=locomo.PIN)
            journal = Journal(dest, identity, c, ignore_keys=("scripts",))
            if journal.ignored_changes:
                print(json.dumps({"event": "resume_metadata_changed", "keys": journal.ignored_changes,
                                  "scripts": identity["scripts"]}), flush=True)

            def at(stage):
                return load_state(adapter, base / (args.method + "_R"), stage, seals)

            if "drift" in suites:
                records = run_drift(adapter, f, journal, inputs["content"]["tasks"], probes, at)
                c.publish_json(dest / "drift_summary.json", records)
            if prompts:
                records = endpoints(adapter, f, journal, prompts, at, run, states)
                c.publish_json(dest / "answers_summary.json", records)
            if "locomo" in suites:
                records = locomo.run_locomo(adapter, f, journal, conversations)
                c.publish_json(dest / "locomo_summary.json", records)
                if args.locomo_scores:
                    locomo.export_or_verify(dest, args.locomo_scores, conversations, f.tokenizer)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chain-root", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, help="Defaults to inputs/chain_inputs.json below the chain root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=("mean_slot", "bucket_delta"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data", type=Path, help="Retention data root")
    ap.add_argument("--locomo", type=Path, help="Original LoCoMo10 question and conversation file")
    ap.add_argument("--locomo-scores", type=Path, help="Optional fresh LoCoMo grade directory")
    ap.add_argument("--suite", nargs="+", choices=SUITES, default=list(SUITES))
    args = ap.parse_args(argv)
    if "locomo" in args.suite and not args.locomo:
        ap.error("--locomo is required for the locomo suite")
    if args.locomo_scores and "locomo" not in args.suite:
        ap.error("--locomo-scores requires the locomo suite")
    if set(args.suite) - {"locomo"} and not args.data:
        ap.error("--data is required for drift, math or code")
    run(args)


if __name__ == "__main__":
    main()

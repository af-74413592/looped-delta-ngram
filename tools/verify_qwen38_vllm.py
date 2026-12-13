"""Replay an archived Qwen3.8 verification on another TP group. Use a fresh process per phase."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from looped_delta_ngram.evaluation.journal import hash_value, read, require, sha
from looped_delta_ngram.qwen38.mean_slot.runtime import verified_model


def _save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def _exercise_batch(decoder, requests, batch_size):
    """Run actual F0 prompt IDs without loading grading labels or executing generated code."""
    from looped_delta_ngram.evaluation.endpoints import protocol

    report = {}
    jobs = read(requests)
    for kind, count in (("code", batch_size), ("math", 2)):
        job = next(j for j in jobs if j["key"] == "answers/F0/" + kind)
        questions = job["questions"][:count]
        require(len(questions) == count and len({q["id"] for q in questions}) == count and
                all(hash_value(q["ids"]) == q["input_ids_sha256"] for q in questions),
                "invalid or incomplete public prompt batch")
        settings = protocol(kind, [248044, 248046])
        start = time.perf_counter()
        rows = decoder.generate([q["ids"] for q in questions], budget=settings["max_new_tokens"],
                                stop_ids=settings["stop_token_ids"], stop_strings=settings["stop_strings"])
        report[kind] = dict(seconds=round(time.perf_counter() - start, 3), count=len(rows),
                            prompt_tokens=sum(row["prompt_tokens"] for row in rows),
                            text_stops=sum(row["stop_string"] is not None for row in rows),
                            eos=sum(row["stopped_on_eos"] for row in rows),
                            truncated=sum(row["truncated"] for row in rows))
        print(kind, report[kind], flush=True)
        report[kind]["rows"] = [dict(id=q["id"], input_ids_sha256=q["input_ids_sha256"], **r)
                                for q, r in zip(questions, rows, strict=True)]
    return report


def _fixed(output, options, model, batch_size, requests):
    from looped_delta_ngram.qwen38.evaluation.engine import SnapshotEngine
    from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import (
        FrozenMeanSlotVLLMSnapshot, load_vllm_snapshot, save_vllm_snapshot)

    live = read(output / "tier_b_report.json")
    cases = output / "selected_cases.json"
    require(live["model"] == model and live["init"]["tp_size"] == options["tp"]
            and live["fork_sha256"] == sha(options["fork"] / "fork_manifest.json")
            and live["cases_sha256"] == sha(cases), "live and fixed probe inputs differ")
    selected = read(cases)
    require(batch_size >= 2 and not (output / "tier_a_report.json").exists(),
            "use a batch of at least two and a fresh fixed report")
    names = ("babi_qa1/memory", "hotpotqa/memory")
    prompts = [selected[name]["record"]["prompt_ids"] for name in names]
    worlds = live["exports"]
    a = load_vllm_snapshot(output / "world_a.pt", expected_sha256=worlds["world_a.pt"]["sha256"])
    empty = FrozenMeanSlotVLLMSnapshot.empty(layout=a.layout, vocab_size=a.vocab_size)
    report = dict(tp=options["tp"], batch_size=batch_size, max_length=options["max_length"])
    with TemporaryDirectory(dir=output) as tmp:
        initial = Path(tmp) / "empty.pt"
        receipt = save_vllm_snapshot(initial, snapshot=empty)
        start = time.perf_counter()
        with SnapshotEngine(**options, work=Path(tmp), initial=initial, initial_sha256=receipt["sha256"],
                            batch_size=batch_size) as decoder:
            report["load_seconds"] = round(time.perf_counter() - start, 3)
            for index, key in enumerate(("empty_1", "world_a", "world_b", "empty_2")):
                if key.startswith("world"):
                    name = key + ".pt"
                    decoder.activate(output / name, expected_sha256=worlds[name]["sha256"])
                elif index:
                    decoder.activate(initial, expected_sha256=receipt["sha256"])
                require(decoder.active["replacement_count"] == index, "unexpected snapshot switch count")
                rows = decoder.generate(prompts, budget=256, stop_ids=[248044, 248046], stop_strings=[])
                # Preserve the historical archive convention for token comparisons.
                row = rows[int(key == "world_b")]
                tokens = row["token_ids"] + ([248046] if row["stop_token_id"] == 248046 else [])
                report[key] = dict(text=row["text"], tokens=tokens,
                                   finish_reason="stop" if row["completed"] else "length")
                print(key, repr(row["text"][:120]), flush=True)
                if index == 0:
                    first = rows
                elif index == 3:
                    report["both_empty_prompts_repeat"] = first == rows
            if requests is not None:
                report["batches"] = _exercise_batch(decoder, requests, batch_size)
    _save(output / "tier_a_report.json", report)
    require(report["both_empty_prompts_repeat"], "answers changed after return to empty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--fork", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.85)
    phases = parser.add_subparsers(dest="phase", required=True)
    live = phases.add_parser("live")
    for key in ("cases", "checkpoint", "calibration"):
        live.add_argument("--" + key, type=Path, required=True)
    fixed = phases.add_parser("fixed")
    fixed.add_argument("--requests", type=Path, help="public requests.json containing F0 HumanEval and MATH")
    fixed.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    output = args.out.resolve()
    options = dict(model=args.model.resolve(), fork=args.fork.resolve(), tp=args.tp,
                   max_length=args.max_length, gpu_memory_utilization=args.gpu_memory_utilization)
    require(args.max_length > 1 and 0 < args.gpu_memory_utilization <= 1, "invalid engine limits")
    model = verified_model(args.model, args.verification)
    cases = output / "selected_cases.json"
    if args.phase == "live":
        from qwen38_live_probe import run_live
        data = read(args.cases)
        require(set(data) == {"babi_qa1/memory", "hotpotqa/memory", "babi_qa1/absent"}, "unexpected cases")
        output.mkdir(parents=True, exist_ok=False)
        cases.write_bytes(args.cases.read_bytes())
        report = run_live(**options, output=output, calibration=args.calibration, checkpoint=args.checkpoint)
        report.update(model=model, cases_sha256=sha(cases), checkpoint_sha256=sha(args.checkpoint),
                      fork_sha256=sha(args.fork / "fork_manifest.json"))
        _save(output / "tier_b_report.json", report)
    else:
        _fixed(output, options, model, args.batch_size, args.requests)


if __name__ == "__main__":
    main()

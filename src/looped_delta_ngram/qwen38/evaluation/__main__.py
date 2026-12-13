"""Offline Qwen3.8 Mean-Slot benchmarks. Each phase runs in its own process."""
import argparse
import json
from pathlib import Path

from .plan import Plan, SUITES, create_plan


def parser():
    p = argparse.ArgumentParser(prog="qwen38-eval", description=__doc__)
    commands = p.add_subparsers(dest="phase", required=True)
    build = commands.add_parser("plan", help="CPU preparation of fixed prompts, source blocks and labels")
    build.add_argument("--tokenizer", required=True, type=Path, help="local Qwen3.8 tokenizer or model directory")
    build.add_argument("--inputs", type=Path, help="seven-task chain_inputs.json")
    build.add_argument("--locomo", type=Path, help="original locomo10.json")
    export = commands.add_parser("export", help="native EP4 memory writes, reference probes and snapshot export")
    export.add_argument("--run", required=True, type=Path, help="native Mean-Slot training run")
    export.add_argument("--config", type=Path, help="defaults to the run's config.json")
    export.add_argument("--checkpoint", type=Path, help="defaults to the run's final.pt")
    live = commands.add_parser("export-vllm", help="TP live writes, reference probes and snapshot export")
    live.add_argument("--checkpoint", type=Path, required=True, help="committed training run final.pt")
    live.add_argument("--calibration", type=Path, required=True)
    live.add_argument("--save-every", type=int, default=500, help="blocks between intra-stage continuations")
    live.add_argument("--sync", choices=("rows", "full"), default="rows",
                      help="broadcast requested rows, or rebuild the full reference snapshot per write")
    gen = commands.add_parser("generate", help="one vLLM process with a tensor-parallel worker group")
    for phase in (live, gen):
        phase.add_argument("--model", required=True, type=Path)
        phase.add_argument("--verification", required=True, type=Path, help="full native model verification receipt")
        phase.add_argument("--fork", required=True, type=Path, help="root created by prepare-vllm-fork")
        phase.add_argument("--tp", type=int, default=8 if phase is live else None,
                           help="defaults to eight for live export, then follows the export topology")
        phase.add_argument("--max-length", type=int, default=2048)
        phase.add_argument("--gpu-memory-utilization", type=float, default=.73 if phase is live else .9)
    gen.add_argument("--batch-size", type=int, default=32)
    grade = commands.add_parser("grade", help="verify committed artifacts and publish CPU grades")
    grade.add_argument("--generations", type=Path, help="required except for drift alone")
    grade.add_argument("--runtime", type=Path, help="CPython WASI binary for code")
    grade.add_argument("--validation", type=Path, help="validated WASI controls directory")
    for phase in (build, grade):
        phase.add_argument("--suite", dest="suites", nargs="+", choices=SUITES,
                           default=list(SUITES) if phase is build else None)
        phase.add_argument("--data", type=Path, help="retention dataset root")
    for phase in (gen, grade):
        phase.add_argument("--export", type=Path, required=True, help="completed native or vLLM export")
    for phase in (export, live, gen, grade):
        phase.add_argument("--plan", type=Path, required=True, help="CPU plan directory")
    for phase in commands.choices.values():
        phase.add_argument("--out", dest="output", type=Path, required=True)
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    phase = args.pop("phase")
    output = args["output"]
    if phase == "plan":
        meta = create_plan(**args)
        result = dict(plan_sha256=Plan(output).digest, counts=meta["counts"], max_generate=meta["max_generate"],
                      max_native=meta["max_native"], source_blocks=sum(s["writes"] for s in meta["states"]),
                      drift_probes=meta["drift_probes"], locomo_nll=meta["locomo_nll"])
    else:
        args["plan"] = Plan(args["plan"])
        if phase == "export":
            from .export import export_plan
            args["checkpoint"] = args["checkpoint"] or args["run"] / "final.pt"
            result = export_plan(**args)
        elif phase == "export-vllm":
            from .live_export import export_live
            result = export_live(**args)
        elif phase == "generate":
            from .pipeline import generate
            records = generate(**args)
            result = dict(groups=len(records), answers=sum(r["count"] for r in records.values()))
        else:
            from .score import score
            report = score(**args)
            result = dict(status=report["status"], suites=report["suites"], summary=str(output / "summary.json"))
    if result is not None:
        print(json.dumps(result, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()

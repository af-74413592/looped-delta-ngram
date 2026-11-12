"""Read-only CPU report pairing a V6 arm with its same-instruction 8B references."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import eval_v6_campaign as campaign
import eval_v6_readout as readout
import v6_hotpot_statistics as stats


def _rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_condition(directory, worlds, dataset_sha256, *, kind):
    directory = Path(directory)
    binding = campaign.read_json(directory / "binding.json")
    summary = campaign._completed(directory, binding)
    if summary is None or binding.get("kind") != kind or summary.get("kind") != kind:
        raise ValueError("HotpotQA report requires completed test/reference evidence of the declared kind")
    if (binding.get("schema") != campaign.SCHEMA or binding.get("selection_uses_results") is not False
            or summary.get("selection_uses_results") is not False
            or summary.get("parameters_unchanged") is not True
            or summary.get("gradients_unchanged") is not True
            or binding.get("max_new_tokens") != stats.MAX_NEW_TOKENS
            or binding.get("runtime", {}).get("dataset_sha256") != dataset_sha256
            or summary.get("readout_arm") != binding.get("readout_arm")
            or binding.get("hotpot_statistics_contract") != stats.analysis_contract()):
        raise ValueError("HotpotQA report input contract or dataset identity differs")
    for name, digest in binding["source_files"].items():
        path = campaign._contained(campaign.ROOT / "scripts", name)
        if campaign.file_sha(path) != digest:
            raise ValueError("HotpotQA report scoring/evaluation source changed: " + name)
    plan = campaign.read_json(directory / "plan.json")
    readout.verify_plan(plan, worlds, dataset_sha256=dataset_sha256, split="test")
    if plan["plan_sha256"] != binding["plan_sha256"] or summary.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("HotpotQA report plan differs from completed evidence")
    rows = _rows(campaign._contained(directory, summary["outputs_file"]))
    # Revalidate every occurrence and recompute scores before selecting HotpotQA.
    readout.summarize_outputs(rows, plan=plan, full_plan=True, arm=binding["readout_arm"])
    return binding, summary, plan, rows


def report(test, references, worlds, dataset_sha256, out):
    test, references, out = Path(test), Path(references), Path(out)
    test_binding, test_summary, test_plan, test_rows = _load_condition(
        test, worlds, dataset_sha256, kind="test")
    refs_binding = campaign.read_json(references / "binding.json")
    refs_summary = campaign._completed(references, refs_binding)
    if (refs_summary is None or refs_binding.get("kind") != "references"
            or refs_binding.get("runtime") != test_binding.get("runtime")
            or refs_binding.get("readout_arm") != test_binding["readout_arm"]
            or refs_binding.get("plan_sha256") != test_plan["plan_sha256"]
            or refs_binding.get("native_memory_enabled") is not False
            or refs_summary.get("selection_uses_results") is not False):
        raise ValueError("HotpotQA references differ in arm, frozen model/run, test plan, or completion")
    expected = campaign.reference_plans(test_plan, expected_counts=refs_binding["expected_counts"])
    evidence = {"test": {"directory": str(test.resolve()), "summary_sha256": campaign.file_sha(test / "summary.json"),
                         "outputs_sha256": test_summary["outputs_sha256"]},
                "references_summary_sha256": campaign.file_sha(references / "summary.json")}
    rows = {"selected_memory": test_rows}
    for name in ("hotpot_closed_book", "hotpot_full_context"):
        record = refs_summary["conditions"][name]
        if campaign.file_sha(campaign._contained(references, record["summary_file"])) != record["summary_sha256"]:
            raise ValueError("completed HotpotQA reference summary changed")
        binding, summary, plan, condition_rows = _load_condition(
            references / name, worlds, dataset_sha256, kind="reference/" + name)
        if (binding["runtime"] != test_binding["runtime"] or binding["readout_arm"] != test_binding["readout_arm"]
                or binding["source_files"] != test_binding["source_files"] or plan != expected[name]
                or summary["outputs_sha256"] != record["outputs_sha256"]):
            raise ValueError("HotpotQA condition does not match the paired model/instruction/occurrence contract")
        for row in condition_rows:
            generation = row["generation"]
            if (generation.get("reference_condition") != name or generation.get("native_memory_enabled") is not False
                    or generation.get("enable_thinking") is not False or generation.get("prompt_truncated") is not False):
                raise ValueError("HotpotQA reference generation violated frozen closed/full-context protocol")
        rows[name] = condition_rows
        evidence[name] = {"summary_sha256": record["summary_sha256"], "outputs_sha256": summary["outputs_sha256"]}
    arm = test_binding["readout_arm"]
    value = {"schema": "v6_hotpot_paired_report_v1", "status": "complete", "readout_arm": arm,
        "contract": stats.analysis_contract(), "dataset_sha256": dataset_sha256,
        "test_plan_sha256": test_plan["plan_sha256"], "runtime": test_binding["runtime"],
        "evidence": evidence, "optimizer_steps": 0, "selection_uses_results": False,
        "conditions": {name: stats.condition_statistics(values, worlds, arm=arm) for name, values in rows.items()},
        "versus_same_instruction_closed_book": {
            name: stats.paired_statistics(rows[name], rows["hotpot_closed_book"], worlds, arm=arm)
            for name in ("selected_memory", "hotpot_full_context")}}
    value["report_sha256"] = stats.canonical(value)
    campaign.immutable_json(out / "report.json", value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from train_v5_curriculum import load_worlds
    worlds, manifest = load_worlds(args.dataset)
    result = report(args.test, args.references, worlds, manifest["dataset_sha256"], args.out)
    print(json.dumps({"status": result["status"], "readout_arm": result["readout_arm"],
                      "report_sha256": result["report_sha256"], "out": str((args.out / "report.json").resolve())}))


if __name__ == "__main__":
    main()

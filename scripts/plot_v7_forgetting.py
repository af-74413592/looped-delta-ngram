"""Export measured free-generation forgetting curves, with optional matched V6.

Example: --series V7=run/outputs.jsonl --series V6=baseline/outputs.jsonl
The first series supplies fixed potential-path strata, never actual routes.
Additional series must have the exact same occurrences, source and questions.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

from v6_readout_contract import validate_arm
from v7_readout import FORGETTING_BINS, summarize_forgetting_curve


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _index(rows, arm):
    indexed = {}
    for row in rows:
        identity = row.get("id")
        if not identity or identity in indexed:
            raise ValueError("free-generation curve input requires unique occurrence IDs")
        if row.get("readout_arm") != arm:
            raise ValueError("forgetting curves cannot mix R/X arms")
        generated = row.get("generation", {})
        if (not isinstance(generated.get("text"), str) or type(generated.get("completed")) is not bool
                or generated.get("provided_action_prefix") != ""
                or generated.get("vocabulary_mask") is not False
                or generated.get("memory_readonly") is not True):
            raise ValueError("forgetting curves require actual unforced, read-only free-generation rows")
        indexed[identity] = row
    if not indexed:
        raise ValueError("no measured free-generation outputs supplied")
    return indexed


def align_comparison(reference, candidates, *, arm):
    """Use one paired cohort without inventing a V6 slot/lifetime audit."""
    expected, actual = _index(reference, arm), _index(candidates, arm)
    if set(expected) != set(actual):
        raise ValueError("comparison must contain every identical occurrence")
    result = []
    for identity, first in expected.items():
        row = actual[identity]
        if any(row.get(key) != first.get(key) for key in ("world_id", "question_id", "question", "family")):
            raise ValueError("comparison source/question identity differs")
        source_matches = any(first.get(key) is not None and first[key] == row.get(key)
            for key in ("world_sha256", "source_sha256"))
        if not source_matches:
            raise ValueError("comparison requires matching source or world fingerprints")
        if any(row["reference"].get(key) != first["reference"].get(key)
                for key in ("answer", "kind", "needs_recall", "recall")):
            raise ValueError("comparison reference supervision differs")
        fixed = (first["reference"].get("slot_retention_audit") or {}).get("read_path_age")
        other_fixed = (row["reference"].get("slot_retention_audit") or {}).get("read_path_age")
        if other_fixed is not None and (fixed is None
                or _digest(other_fixed) != _digest(fixed)):
            raise ValueError("comparison fixed potential read-path cohort differs")
        aligned = copy.deepcopy(row)
        for key in ("memory_role", "memory_length_class", "tokenized_source_chunks", "slot_retention_audit"):
            aligned["reference"].pop(key, None)
            if key in first["reference"]:
                aligned["reference"][key] = copy.deepcopy(first["reference"][key])
        aligned["fixed_path_cohort_provenance"] = {
            "kind": "paired_reference_stratum", "reference_occurrence_id": identity,
            "actual_read_observations_copied": False,
            "scope": "comparison grouping only; not this candidate model's own memory mechanism"}
        result.append(aligned)
    return result


def write_curve_artifacts(series, out, *, arm):
    """Write JSON, CSV and static SVG/PNG; null buckets remain visible gaps."""
    validate_arm(arm)
    if not series or any(not isinstance(label, str) or not label for label in series):
        raise ValueError("at least one named measured series is required")
    series = {label: list(rows) for label, rows in series.items()}
    reference_label = next(iter(series))
    reference = series[reference_label]
    _index(reference, arm)
    aligned = {label: rows if label == reference_label else align_comparison(reference, rows, arm=arm)
        for label, rows in series.items()}
    curves = {label: summarize_forgetting_curve(rows, arm=arm) for label, rows in aligned.items()}
    out = Path(out)
    if out.exists():
        raise FileExistsError("refusing to replace existing forgetting-curve evidence")
    out.mkdir(parents=True)
    report = {"schema": "v7_matched_read_path_forgetting_curves_v2", "readout_arm": arm,
        "stratification_reference_series": reference_label,
        "comparison_scope": "all series use the same fixed source/reference potential-path cohort within one arm; each series retains its own output-dependent actual branch observations; no V6 slot mechanism is fabricated",
        "inputs": {label: {"rows": len(rows), "canonical_rows_sha256": _digest(rows)} for label, rows in series.items()},
        "series": curves, "uses_teacher_forced_scores": False,
        "unrun_baseline_policy": "no baseline series or predictions are fabricated"}
    (out / "curve.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["series", "analysis", "readout_arm", "memory_role", "memory_length_class", "bin", "writes_after_support_min",
        "writes_after_support_max_exclusive", "questions", "correct", "free_generation_strict_accuracy"]
    with (out / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, curve in curves.items():
            for analysis, data in (("fixed_potential", curve),
                    ("actual_trajectory_output_dependent", curve["actual_trajectory"]),
                    ("legacy_focal_key_only", curve["legacy_focal_key_curve"])):
                for row in data["bins"] + data.get("special_strata", []):
                    writer.writerow({"series": label, "analysis": analysis, "readout_arm": arm,
                        "memory_role": "historical_slot_and_retain", **row})
                for role, group in data["by_memory_role"].items():
                    for row in group["bins"]:
                        writer.writerow({"series": label, "analysis": analysis, "readout_arm": arm, "memory_role": role, **row})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, constrained_layout=True)
    labels = [f"[{left}, {right if right is not None else 'inf'})" for left, right in FORGETTING_BINS]
    for axis, length in zip(axes, ("short", "long")):
        any_data = False
        for label, curve in curves.items():
            bins = [row for row in curve["bins"] if row["memory_length_class"] == length]
            rates = [float("nan") if row["free_generation_strict_accuracy"] is None
                     else row["free_generation_strict_accuracy"] for row in bins]
            if not any(row["questions"] for row in bins):
                continue
            any_data = True
            line, = axis.plot(range(len(bins)), rates, marker="o", linewidth=1.7, label=label)
            for index, row in enumerate(bins):
                if row["questions"]:
                    axis.annotate(f"n={row['questions']}", (index, row["free_generation_strict_accuracy"]),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7, color=line.get_color())
        axis.set_title(f"{length.capitalize()} worlds")
        axis.set_xticks(range(len(labels)), labels, rotation=20)
        axis.set_ylim(-.04, 1.08)
        axis.set_xlabel("Minimum writes on fixed potential read paths")
        axis.grid(axis="y", alpha=.25)
        if any_data:
            axis.legend(frameon=False)
        else:
            axis.text(.5, .5, "No measured fixed-path ages\nLegacy ages are not relabelled", ha="center", va="center",
                transform=axis.transAxes, fontsize=9, wrap=True)
        missing = "; ".join(label + ": " + ", ".join(f"{r['bin']} n={r['questions']}"
            for r in curve["special_strata"] if r["memory_length_class"] == length)
            for label, curve in curves.items() if any(r["memory_length_class"] == length for r in curve["special_strata"]))
        if missing:
            axis.text(.02, .02, missing, transform=axis.transAxes, fontsize=7, va="bottom", wrap=True)
    axes[0].set_ylabel("Free-generation strict accuracy")
    fig.suptitle(f"Fixed potential read-path strata, arm {arm}\nActual branches are a separate output-dependent table; no gold prefixes supplied", fontsize=10)
    try:
        fig.savefig(out / "curve.svg", metadata={"Date": None})
        fig.savefig(out / "curve.png", dpi=180)
    finally:
        plt.close(fig)
    return {name: str((out / name).resolve()) for name in ("curve.json", "curve.csv", "curve.svg", "curve.png")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", action="append", required=True, metavar="LABEL=OUTPUTS_JSONL")
    parser.add_argument("--arm", choices=("R", "X"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    series = {}
    for specification in args.series:
        if "=" not in specification:
            parser.error("each --series must be LABEL=OUTPUTS_JSONL")
        label, filename = specification.split("=", 1)
        if not label or label in series:
            parser.error("series labels must be nonempty and unique")
        with Path(filename).open(encoding="utf-8") as stream:
            series[label] = [json.loads(line) for line in stream if line.strip()]
    print(json.dumps(write_curve_artifacts(series, args.out, arm=args.arm)))


if __name__ == "__main__":
    main()

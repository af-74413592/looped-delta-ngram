"""Frozen-plan V6 evaluation with distinct strict and answer-field metrics.

R answer fields and HotpotQA EM/F1 use the final Answer: line, as specified by
V6. R strict accuracy still requires V5's unique final Answer, valid format and
EOS, so duplicate Answer lines cannot pass strict scoring. X takes the entire
trimmed output as its answer and requires EOS for strict scoring. A separately
reported loose parser uses the final Answer: line when present, else the whole
output, identically in both arms. Loose scores never select a checkpoint.

The V5 question plan, hashes and counterfactual/presence pair identities are
reused unchanged. Only final full validation may select a model: official EM
for the HotpotQA stratum, strict accuracy for each other stratum.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from pathlib import Path
import re
import time

import torch

import eval_v5_curriculum as v5
from train_v4_e01 import append, dump, tensor_hash
from v6_readout_contract import target_text, validate_arm


EVAL_SCHEMA = "v6_readout_free_generation_evaluation_v1"
PLAN_SCHEMA = v5.PLAN_SCHEMA
verify_plan = v5.verify_plan
hotpot_answer_metrics = v5.hotpot_answer_metrics
normalized_field = v5.normalized_field
normalized_terminal_period = v5.normalized_terminal_period


def _text(text):
    if not isinstance(text, str):
        raise ValueError("generated output must be text")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def last_answer_line(text):
    """Return the final complete Answer: line's field, not an inline substring."""
    fields = [match.group(1).strip() for line in _text(text).split("\n")
              if (match := re.fullmatch(r"Answer:[ \t]*(.*)", line)) is not None]
    return fields[-1] if fields else None


def loose_answer(text):
    field = last_answer_line(text)
    return field if field is not None else _text(text)


def score_output(text, completed, answer, *, arm, kind, needs_recall,
                 support=None, family=None):
    validate_arm(arm)
    text = _text(text)
    # Preserve V5's strict grammar and Recall diagnostics without sharing or
    # mutating its global scorer. Its field extraction is deliberately separate
    # from V6's explicit last-Answer-line rule below.
    result = v5.score_output(text, completed, answer, kind=kind,
                            needs_recall=needs_recall, support=support, family=family)
    field = last_answer_line(text) if arm == "R" else text
    field_correct = field is not None and normalized_field(field) == normalized_field(answer)
    period_correct = field is not None and normalized_terminal_period(field) == normalized_terminal_period(answer)
    result.update(readout_arm=arm, answer_field=field, field_answer_correct=field_correct,
                  terminal_period_tolerant_answer_correct=bool(completed and period_correct))
    if arm == "X":
        # No delimiter is needed. Every emitted character belongs to the answer;
        # explanations and unwanted prefixes cannot be discarded by this parser.
        valid = bool(field)
        result.update(format_valid=valid, unique_final_answer=valid,
                      strict_answer_correct=bool(completed and valid and field_correct),
                      terminal_period_tolerant_strict_answer_correct=bool(completed and valid and period_correct),
                      route_label_match=not result["explicit_recall"])
    unknown = normalized_field(field) == "unknown"
    result.update(missing_unknown=kind == "absent" and not unknown,
                  unsupported_nonunknown=kind == "absent" and field is not None and not unknown)
    official = hotpot_answer_metrics(field, answer) if family == "hotpotqa" else None
    result.update(hotpot_official_em=official["em"] if official else None,
                  hotpot_official_f1=official["f1"] if official else None)
    loose = loose_answer(text)
    loose_correct = normalized_field(loose) == normalized_field(answer)
    loose_hotpot = hotpot_answer_metrics(loose, answer) if family == "hotpotqa" else None
    result.update(loose_answer_field=loose, loose_field_answer_correct=loose_correct,
                  loose_completed_answer_correct=bool(completed and loose_correct),
                  loose_hotpot_official_em=loose_hotpot["em"] if loose_hotpot else None,
                  loose_hotpot_official_f1=loose_hotpot["f1"] if loose_hotpot else None)
    return result


def _metrics(rows):
    result = v5._metrics(rows)
    for name in ("loose_field_answer_correct", "loose_completed_answer_correct"):
        count = sum(row["score"][name] for row in rows)
        result[name] = {"correct": count, "total": len(rows), "rate": count / len(rows) if rows else None}
    for name in ("loose_hotpot_official_em", "loose_hotpot_official_f1"):
        values = [row["score"][name] for row in rows if row["score"][name] is not None]
        result[name] = {"sum": sum(values), "total": len(values),
                        "rate": sum(values) / len(values) if values else None}
    return result


def _arm(runner, arm=None):
    actual = getattr(runner, "readout_arm", None)
    if arm is None:
        arm = actual
    validate_arm(arm)
    if actual is not None and actual != arm:
        raise ValueError("evaluation readout arm differs from the runner")
    return arm


def preflight_targets(runner, worlds, plan, *, max_new_tokens=256, arm=None):
    arm = _arm(runner, arm)
    if type(max_new_tokens) is not int or max_new_tokens < 2:
        raise ValueError("generation limit must leave room for content and EOS")
    indexed = {world["id"]: world for world in worlds}
    lengths, first_tokens = [], defaultdict(Counter)
    for item in plan["items"]:
        question = next(q for q in indexed[item["world_id"]]["questions"] if q["id"] == item["question_id"])
        encoded = runner.target_encoding(question)
        count = len(encoded["target_ids"])
        if encoded.get("arm") != arm or encoded.get("loss_denominator") != count:
            raise ValueError("target encoding differs from the readout arm or full denominator")
        if encoded.get("loss_mask") != [1] * count or encoded.get("supervised_indices") != list(range(count)):
            raise ValueError("V6 requires every target token, including the first and EOS, to be supervised")
        first_tokens[question["kind"]][(encoded["first_token_id"], encoded["first_token_text"])] += 1
        if count > max_new_tokens:
            raise ValueError(f"validation/test target exceeds {max_new_tokens-1} text tokens plus EOS: {item['id']}")
        lengths.append(count)
    return {"questions": len(lengths), "readout_arm": arm,
            "max_target_tokens_including_eos": max(lengths, default=0), "max_new_tokens": max_new_tokens,
            "preflight_uses_targets_for_length_and_first_token_audit_only": True,
            "all_target_tokens_supervised": True,
            "target_first_token_by_kind": {kind: [{"id": token_id, "text": text, "questions": count}
                for (token_id, text), count in sorted(counts.items())] for kind, counts in sorted(first_tokens.items())}}


def summarize_outputs(rows, *, plan, full_plan, arm):
    validate_arm(arm)
    planned = {item["id"]: item for item in plan["items"]}
    if len(planned) != len(plan["items"]):
        raise ValueError("fixed plan contains duplicate occurrences")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("evaluation duplicated an occurrence")
    if full_plan and {row["id"] for row in rows} != set(planned):
        raise ValueError("full-plan evaluation omitted an occurrence")
    scored, strata, pairs = [], defaultdict(list), defaultdict(dict)
    for incoming in rows:
        item = planned.get(incoming["id"])
        if item is None or any(incoming.get(key) != value for key, value in item.items()):
            raise ValueError("evaluation occurrence or pairing differs from the fixed plan")
        if incoming.get("readout_arm", arm) != arm:
            raise ValueError("cannot aggregate different readout arms")
        row = copy.deepcopy(incoming)
        ref, generated = row["reference"], row["generation"]
        row["score"] = score_output(generated["text"], generated["completed"], ref["answer"],
            arm=arm, kind=ref["kind"], needs_recall=ref["needs_recall"],
            support=ref.get("recall"), family=row.get("family"))
        scored.append(row)
        strata[row["stratum"]].append(row)
        if row.get("pair_id"):
            key = (row["pair_kind"], row["pair_id"])
            if row["role"] in pairs[key]:
                raise ValueError("evaluation duplicated a pair role")
            pairs[key][row["role"]] = row["score"]["strict_answer_correct"]
    metrics = {name: _metrics(values) for name, values in sorted(strata.items())}
    if full_plan and set(metrics) != set(plan["strata"]):
        raise ValueError("full-plan evaluation omitted a selection stratum")
    selection = {name: ("hotpot_official_em" if {r.get("family") for r in values} == {"hotpotqa"}
                        else "strict_answer_correct") for name, values in strata.items()}
    rates = [metrics[name][metric]["rate"] for name, metric in selection.items()]
    pair_metrics = {}
    for kind, roles in (("memory", ("base", "counterfactual")), ("presence", ("present", "absent"))):
        complete = [p for (pair_kind, _), p in pairs.items() if pair_kind == kind and all(role in p for role in roles)]
        pair_metrics[kind] = {"both_correct": sum(all(p[role] for role in roles) for p in complete), "pairs": len(complete)}
    return {"readout_arm": arm, "overall": _metrics(scored), "strata": metrics,
        "first_token_distribution": {
            "by_kind": {kind: v5._first_token_distribution([r for r in scored if r["reference"]["kind"] == kind])
                        for kind in sorted({r["reference"]["kind"] for r in scored})},
            "by_family": {family: v5._first_token_distribution([r for r in scored if r.get("family") == family])
                          for family in sorted({r.get("family", "unknown") for r in scored})}},
        "absent_only": _metrics([r for r in scored if r["reference"]["kind"] == "absent"]),
        "common": _metrics([r for r in scored if r["reference"]["kind"] == "common"]),
        "historical_v5_common_baseline_scope": "V5 metadata is not a paired 8B reference and does not enter V6 scores",
        "macro_strict_accuracy": sum(v["strict_answer_correct"]["rate"] for v in metrics.values()) / len(metrics) if metrics else None,
        "macro_selection_accuracy": sum(rates) / len(rates) if rates else None,
        "selection_metric_by_stratum": selection,
        "macro_weighting": ("equal weight per memory family, absence and common stratum" if plan["split"] == "val"
                            else "equal weight per listed test stratum; descriptive only, never selects checkpoints"),
        "metric_definitions": {
            "strict_answer_correct": ("R: unchanged V5 EOS, valid direct Answer or multiline Recall, unique final Answer, exact normalized whole field"
                                      if arm == "R" else "X: EOS completed; entire trimmed output matches answer after casefold and whitespace folding"),
            "field_answer_correct": "R: final Answer: line; X: entire trimmed output; exact casefold/whitespace match, independent of EOS",
            "format_valid": "R: V5 direct/multiline grammar; X: nonempty whole output, with every character retained for answer scoring",
            "unique_final_answer": "R: exactly one Answer: line at the end; X: nonempty entire output is the one answer field",
            "route_label_match": "diagnostic only: R compares Recall prefix with needs_recall; X expects no Recall prefix; never used to score or select",
            "loose_field_answer_correct": "identical parser for both arms: final Answer: line if present, otherwise whole trimmed output; no EOS/format requirement",
            "loose_completed_answer_correct": "same cross-arm loose parser with EOS required",
            "hotpot_official_em_f1": "official V5 HotpotQA normalization/scorer on V6 arm-specific answer field; independent of EOS and strict format",
            "hotpot_scorer_source": "https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py",
            "recall_quality_scope": "literal support coverage and Recall-body identity, as in V5; R diagnostic, not an X objective or a selection criterion",
            "selection": "equal-weight stratum macro: arm-specific HotpotQA official EM; strict answer accuracy for other strata; only full final-stage validation",
            "loose_scores_select_checkpoints": False},
        "paired": pair_metrics,
        "official_base": {k.split("/", 1)[1]: v for k, v in metrics.items() if k.startswith("official_base/")},
        "derived_counterfactual": {k.split("/", 1)[1]: v for k, v in metrics.items() if k.startswith("derived_counterfactual/")},
        "full_plan": full_plan, "selection_uses_route_label": False}


@torch.no_grad()
def evaluate_plan(runner, worlds, plan, output_dir, *, dataset_sha256,
                  max_new_tokens=256, max_difficulty=None, runtime=None, arm=None):
    arm = _arm(runner, arm)
    indexed = verify_plan(plan, worlds, dataset_sha256=dataset_sha256, split=plan["split"])
    preflight = preflight_targets(runner, worlds, plan, max_new_tokens=max_new_tokens, arm=arm)
    selected = [item for item in plan["items"] if max_difficulty is None or item["difficulty"] <= max_difficulty]
    if not selected:
        raise ValueError("the opened curriculum has no validation questions")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("refusing to replace existing validation/test evidence")
    output_dir.mkdir(parents=True)
    writer_before = tensor_hash(runner.writer.state_dict().items())
    gradient_hash = lambda: tensor_hash((n, p.grad) for n, p in runner.writer.named_parameters() if p.grad is not None)
    gradients_before = gradient_hash()
    backbone = getattr(runner.pilot, "base", None)
    versions = {n: p._version for n, p in backbone.named_parameters()} if backbone is not None else {}
    started, rows = time.monotonic(), []
    raw_path = output_dir / "outputs.jsonl"
    summary = {"schema": EVAL_SCHEMA, "status": "running", "split": plan["split"], "readout_arm": arm,
        "plan_sha256": plan["plan_sha256"], "dataset_sha256": dataset_sha256,
        "writer_sha256": writer_before, "runtime": runtime or {}, "preflight": preflight,
        "max_difficulty": max_difficulty, "generation": "unmasked full vocabulary; no supplied action prefix"}
    dump(output_dir / "summary.json", summary)
    try:
        for item in selected:
            world = indexed[item["world_id"]]
            question = next(q for q in world["questions"] if q["id"] == item["question_id"])
            state = runner.write_world(world)
            generated = dict(runner.generate_question(state, question["question"], limit=max_new_tokens))
            if (generated.get("provided_action_prefix") != "" or generated.get("vocabulary_mask") is not False
                    or generated.get("memory_readonly") is not True):
                raise RuntimeError("generation violated the unforced, full-vocabulary, read-only protocol")
            trace = generated.pop("read_trace", [])
            generated["read_hits"] = sum(row["order"] > 0 for row in trace)
            generated["read_positions"] = len(trace)
            row = {**item, "readout_arm": arm, "question": question["question"],
                "reference": {**{key: question[key] for key in ("answer", "needs_recall", "kind")},
                              "recall": list(question["recall"]), "target_text": target_text(question, arm=arm)},
                "generation": generated}
            row["score"] = score_output(generated["text"], generated["completed"], question["answer"],
                arm=arm, kind=question["kind"], needs_recall=question["needs_recall"],
                support=question["recall"], family=world["family"])
            rows.append(row)
            append(raw_path, row)
        if writer_before != tensor_hash(runner.writer.state_dict().items()) or gradients_before != gradient_hash():
            raise RuntimeError("validation changed the writer or its gradient buffers")
        if backbone is not None and versions != {n: p._version for n, p in backbone.named_parameters()}:
            raise RuntimeError("validation changed a frozen backbone parameter")
        full_plan = len(selected) == len(plan["items"])
        summary.update(status="complete", **summarize_outputs(rows, plan=plan, full_plan=full_plan, arm=arm),
            elapsed_seconds=time.monotonic() - started, outputs_file=raw_path.name,
            outputs_sha256=v5.file_sha(raw_path), parameters_unchanged=True, gradients_unchanged=True)
        dump(output_dir / "summary.json", summary)
        return summary
    except Exception as error:
        summary.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        dump(output_dir / "summary.json", summary)
        raise


def update_selection(state, result, *, step, eligible, relative_summary, summary_sha256):
    arm = validate_arm(result.get("readout_arm"))
    if state is not None and state.get("readout_arm") != arm:
        raise ValueError("checkpoint selection cannot mix readout arms")
    updated, changed = v5.update_selection(state, result, step=step, eligible=eligible,
        relative_summary=relative_summary, summary_sha256=summary_sha256)
    updated["readout_arm"] = arm
    return updated, changed

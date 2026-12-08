"""Paired VAL-only evaluation with explicit, offset-checked token probes.

Probe coordinates index the rendered ``target_text(..., arm='R')`` string,
including its normalized Recall line spaces. They do not index raw source
text. Support-write indices are caller annotations, not inferred provenance.
"""
from __future__ import annotations

from collections import defaultdict
import math
import re

import torch

from ...common.text import canonical_numeric_answer, encode_target, question_prompt, target_text
from ...common.scoring import score_output, summarize_outputs, policy_contract
from .key_diagnostics import SourceKeyTrace, evaluate_key_query_alignment, aggregate_key_query_alignment


def _align_probe(probe, target, encoded):
    if not isinstance(probe, dict) or not isinstance(probe.get("name"), str) or not probe["name"]:
        raise ValueError("probes require a nonempty name")
    start, end = probe.get("target_char_start"), probe.get("target_char_end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(target):
        raise ValueError("probe character span is outside the rendered target")
    if target[start].isspace() or not target[start:end].strip():
        raise ValueError("probe must start at the first non-whitespace character of its target span")
    index = next((i for i, (left, right) in enumerate(encoded["target_offsets"])
                  if left <= start < right), None)
    if index is None:
        raise ValueError("no target token covers the probe start")
    left, right = encoded["target_offsets"][index]
    if target[left:start].strip() or right > end:
        raise ValueError("probe first token overlaps text outside its annotated span")
    write_index = probe.get("support_write_index")
    if write_index is not None and (type(write_index) is not int or write_index < 1):
        raise ValueError("support_write_index must be a positive 1-based annotation")
    return {"name": probe["name"], "kind": probe.get("kind", "explicit_span"),
            "target_char_start": start, "target_char_end": end,
            "text": target[start:end], "token_index": index,
            "token_id": encoded["target_ids"][index], "token_char_span": [left, right],
            "token_text": target[left:right], "support_write_index": write_index}


def _prepare(runner, records, *, arm="R"):
    prepared, identifiers = [], set()
    for record in records:
        if not isinstance(record, dict) or record.get("split") != "val":
            raise ValueError("evaluate_records accepts explicitly labeled split='val' only; TEST is excluded")
        identifier = record.get("id")
        if type(identifier) not in (str, int) or identifier == "" or str(identifier) in identifiers:
            raise ValueError("validation records require unique nonempty string/integer ids")
        identifiers.add(str(identifier))
        if record.get("kind") != "qa":
            raise ValueError("validation records must have kind='qa'")
        if record.get("readout_arm", arm) != arm:
            raise ValueError("validation occurrence readout_arm differs from evaluation")
        blocks, question = record.get("source_blocks"), record.get("question")
        if not isinstance(blocks, list) or any(not isinstance(block, str) for block in blocks):
            raise ValueError("source_blocks must be a list of strings")
        if not isinstance(question, dict):
            raise ValueError("question must contain public question and target fields")
        _question_aliases(question)
        tags = record.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError("tags must be nonempty strings")
        target = target_text(question, arm=arm)
        prompt = question_prompt(runner.backbone.tokenizer, question.get("question"), arm=arm)
        encoded = encode_target(runner.backbone.tokenizer, prompt, target, arm=arm)
        by_arm = record.get("probes_by_arm")
        if by_arm is not None:
            if not isinstance(by_arm, dict) or any(key not in ("R", "X") for key in by_arm):
                raise ValueError("probes_by_arm must map R/X to explicit probe lists")
            probes = by_arm.get(arm, [])
        else:
            # Old exported probes describe rendered R Recall. They have no
            # counterpart in X's bare-answer target and are never transplanted.
            probes = record.get("probes", []) if arm == "R" else []
        if not isinstance(probes, list):
            raise ValueError("probes must be an explicit list")
        if arm == "X" and any("recall" in str(probe.get("kind", "")).casefold()
                               or "recall" in str(probe.get("name", "")).casefold() for probe in probes):
            raise ValueError("X has no Recall target; Recall-place probes are not applicable")
        if not probes:
            if arm == "R":
                start = target.rfind("\nAnswer: ")
                start = start + len("\nAnswer: ") if start >= 0 else len("Answer: ")
            else:
                start = 0
            probes = [{"name": "answer_first_token", "kind": "answer_first_token",
                       "target_char_start": start, "target_char_end": len(target)}]
        aligned = [_align_probe(probe, target, encoded) for probe in probes]
        if len({probe["name"] for probe in aligned}) != len(aligned):
            raise ValueError("probe names must be unique within each record")
        _support_indices(record, aligned)
        prepared.append((record, list(dict.fromkeys(tags)), encoded, aligned))
    if not prepared:
        raise ValueError("validation set must be nonempty")
    return prepared


def _controlled_probe(probe):
    return probe["kind"] == "controlled_recall_first_place_token"


def _support_indices(record, probes):
    """Original world.blocks indices, never pre-pressure original_* indices."""
    if not any(_controlled_probe(probe) for probe in probes):
        return None
    indices = record["question"].get("support_block_indices")
    if indices is None:
        return None
    if (not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(record["source_blocks"])
                                           for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("support_block_indices must be unique 0-based indices into the actual source_blocks")
    return indices


def _range_diagnostics(read, start, stop):
    """Means over actual positions; an empty range has no observations."""
    target_count = stop - start
    hits = read.hits[start:stop].detach()
    result = {"prediction_positions": target_count, "hit_positions": int(hits.sum()),
              "hit_fraction": float(hits.float().mean()) if target_count else None}
    norms = read.diagnostics.get("query_norms")
    if norms is not None:
        selected = norms[start:stop].detach()
        result["query_head_norm_mean"] = selected.mean(0).cpu().tolist() if target_count else None
        result["query_head_norm_hit_mean"] = selected[hits].mean(0).cpu().tolist() if bool(hits.any()) else None
        joint = selected.float().square().sum(-1).sqrt()
        result["query_joint_norm_mean"] = float(joint.mean()) if target_count else None
        result["query_joint_norm_hit_mean"] = float(joint[hits].mean()) if bool(hits.any()) else None
    ratio = read.diagnostics.get("precap_ratio")
    if ratio is not None:
        selected = ratio[start:stop].detach()[hits]
        result["precap_ratio_hit_mean"] = float(selected.mean()) if selected.numel() else None
        result["precap_ratio_hit_max"] = float(selected.max()) if selected.numel() else None
        result["precap_ratio_above_one_hit_fraction"] = float((selected > 1).float().mean()) if selected.numel() else None
    state_norm = read.diagnostics.get("state_frobenius")
    if state_norm is not None:
        selected = state_norm[start:stop].detach()[hits]
        result["state_frobenius_hit_mean"] = float(selected.mean()) if selected.numel() else None
        result["state_frobenius_hit_max"] = float(selected.max()) if selected.numel() else None
        result["state_head_frobenius_hit_mean"] = selected.mean(0).cpu().tolist() if selected.numel() else None
        result["state_head_frobenius_hit_max"] = selected.max(0).values.cpu().tolist() if selected.numel() else None
        joint = selected.float().square().sum(-1).sqrt()
        result["state_joint_frobenius_hit_mean"] = float(joint.mean()) if selected.numel() else None
        result["state_joint_frobenius_hit_max"] = float(joint.max()) if selected.numel() else None
    result["query_norms_all"] = query_norm_statistics(norms[start:stop] if norms is not None else None)
    result["query_norms_hits"] = query_norm_statistics(norms[start:stop][hits] if norms is not None else None)
    return result


def query_norm_statistics(norms):
    """Measured gated query norms, with joint and per-head scales separate."""
    if norms is None or not len(norms):
        return {"positions": 0, "joint_mean": None, "joint_max": None,
                "per_head_mean": None, "per_head_max": None}
    norms = norms.detach().float()
    if norms.ndim != 2 or not bool(torch.isfinite(norms).all()) or bool((norms < 0).any()):
        raise ValueError("query norms must be finite nonnegative [positions, heads]")
    joint = norms.square().sum(-1).sqrt()
    return {"positions": len(norms), "joint_mean": float(joint.mean()), "joint_max": float(joint.max()),
            "per_head_mean": norms.mean(0).cpu().tolist(), "per_head_max": norms.max(0).values.cpu().tolist()}


def aggregate_query_norm_statistics(values):
    values = [value for value in values if value["positions"]]
    count = sum(value["positions"] for value in values)
    return {"positions": count,
        "joint_mean": sum(v["joint_mean"] * v["positions"] for v in values) / count if count else None,
        "joint_max": max(v["joint_max"] for v in values) if count else None,
        "per_head_mean": [sum(v["per_head_mean"][h] * v["positions"] for v in values) / count
                          for h in range(len(values[0]["per_head_mean"]))] if count else None,
        "per_head_max": [max(v["per_head_max"][h] for v in values)
                         for h in range(len(values[0]["per_head_max"]))] if count else None}


def _read_diagnostics(read, start, target_count):
    # Keep the original top-level target metrics while exposing disjoint
    # prompt and target ranges. Position start predicts the first target.
    target = _range_diagnostics(read, start, start + target_count)
    return {**target, "prompt": _range_diagnostics(read, 0, start),
            "target": target, "all": _range_diagnostics(read, 0, start + target_count)}


def _probe_read(read, position):
    result = {"prediction_position": position, "hit": bool(read.hits[position])}
    selected = getattr(read, "rows", None)
    row = selected[position] if selected is not None else None
    result["row_id"] = list(row) if row is not None else None
    norms = read.diagnostics.get("query_norms")
    if norms is not None:
        selected = norms[position].detach().float()
        result.update(query_head_norms=selected.cpu().tolist(), query_joint_norm=float(selected.norm()))
    else:
        result.update(query_head_norms=None, query_joint_norm=None)
    vectors = read.diagnostics.get("query_vectors")
    result["query_vectors"] = vectors[position].detach().float().cpu().tolist() if vectors is not None else None
    result["query_norm_statistics"] = query_norm_statistics(norms[position:position + 1] if norms is not None else None)
    return result


def _teacher_force(runner, state, encoded, *, probes=()):
    prefix, targets = encoded["prompt_ids"], encoded["target_ids"]
    output, read = runner._forward(state, prefix + targets[:-1])
    hidden = output.hidden[len(prefix) - 1:]
    if len(hidden) != len(targets):
        raise ValueError("teacher-forced prediction and target positions do not align")
    chunk_size = getattr(runner, "lm_head_chunk_tokens", 64)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("LM head chunk size must be positive")
    logps = []
    for start in range(0, len(targets), chunk_size):
        logits = runner.backbone.logits(hidden[start:start + chunk_size]).float()
        gold = torch.tensor(targets[start:start + chunk_size], dtype=torch.long, device=logits.device)
        token_logp = logits.gather(-1, gold[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
        if not bool(torch.isfinite(token_logp).all()):
            raise FloatingPointError("validation token log probabilities are nonfinite")
        logps.extend(token_logp.cpu().tolist())
    diagnostics = _read_diagnostics(read, len(prefix) - 1, len(targets))
    diagnostics["probes"] = {probe["name"]: _probe_read(read, len(prefix) - 1 + probe["token_index"])
                              for probe in probes}
    return logps, diagnostics


def _answers(gold, aliases):
    if not isinstance(gold, str) or not gold.strip():
        raise ValueError("answer must be a nonempty string")
    if not isinstance(aliases, (list, tuple)) or any(not isinstance(a, str) or not a.strip() for a in aliases):
        raise ValueError("answer_aliases must be nonempty strings")
    return list(dict.fromkeys([gold, *aliases]))


def _question_aliases(question):
    """Accept declared alias lists under either common field name, never infer."""
    combined = []
    for name in ("answer_aliases", "aliases"):
        values = question.get(name, [])
        if not isinstance(values, (list, tuple)) or any(not isinstance(a, str) or not a.strip() for a in values):
            raise ValueError(f"{name} must be a list of nonempty strings")
        combined.extend(values)
    return _answers(question["answer"], combined)[1:]


def score_answer(text, gold, *, aliases=(), completed=True, arm="R"):
    """Historical primary metrics and explicitly separate alias extensions.

    scoring.py is a byte-identical vendoring of the frozen model-free scorer
    (SHA256 d19709167fc879f751b538788fd82d2576acac1e65697410a1f6128288fe79b0).
    Alias scores never silently replace its historical selection metric.
    """
    if not isinstance(text, str):
        raise TypeError("generated text must be a string")
    lines = [line for line in text.splitlines() if line.strip()]
    matches = [(index, re.fullmatch(r"Answer:[ \t]*(.*)", line)) for index, line in enumerate(lines)]
    matches = [(index, match.group(1).strip()) for index, match in matches if match is not None]
    answer = matches[-1][1] if matches else None
    valid = len(matches) == 1 and matches[0][0] == len(lines) - 1 and bool(answer)
    gold = canonical_numeric_answer(gold)
    normalized = lambda value: " ".join(canonical_numeric_answer(value).split()).casefold()
    references = _answers(gold, aliases)
    primary = score_output(text, completed, gold, arm=arm)
    expanded = [score_output(text, completed, reference, arm=arm) for reference in references]
    if arm == "X":
        answer, valid = text.replace("\r\n", "\n").replace("\r", "\n").strip(), bool(text.strip())
    return {"answer": answer, "exact": bool(completed and valid and answer == gold),
            "normalized_exact": bool(completed and valid and normalized(answer) == normalized(gold)),
            **primary, "accepted_answers": references,
            "alias_strict_answer_correct": any(s["strict_answer_correct"] for s in expanded),
            "alias_lenient_answer_correct": any(s["lenient_answer_correct"] for s in expanded)}


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _aggregate(rows):
    tokens = sum(row["teacher_forced"]["target_tokens"] for row in rows)
    loss = sum(row["teacher_forced"]["memory_loss_sum"] for row in rows)
    empty_loss = sum(row["teacher_forced"]["empty_loss_sum"] for row in rows)
    generated = [row["generation"] for row in rows if row["generation"] is not None]
    head_rows = [row["read"]["query_head_norm_mean"] for row in rows if "query_head_norm_mean" in row["read"]]
    probes = defaultdict(list)
    support = defaultdict(list)
    measured_support, provenance = defaultdict(list), defaultdict(list)
    for row in rows:
        for probe in row["probes"]:
            probes[probe["name"]].append(probe)
            if probe["support_write_index"] is not None:
                support["first" if probe["support_write_index"] == 1 else "repeated"].append(probe)
            provenance[probe["support_provenance"]["status"]].append(probe)
            if probe["measured_support_write_index"] is not None:
                measured_support["first" if probe["measured_support_write_index"] == 1 else "repeated"].append(probe)
    def aggregate_probes(values):
        return {"count": len(values), "memory_probability_mean": _mean(p["memory_probability"] for p in values),
                "empty_probability_mean": _mean(p["empty_probability"] for p in values),
                "log_probability_gain_mean": _mean(p["log_probability_gain"] for p in values),
                "hit_fraction": _mean(p["read"]["hit"] for p in values),
                "query_joint_norm_mean": _mean(p["read"]["query_joint_norm"] for p in values
                    if p["read"]["query_joint_norm"] is not None),
                "query_head_norm_mean": _head_mean(p["read"]["query_head_norms"] for p in values),
                "query_norms": aggregate_query_norm_statistics(p["read"]["query_norm_statistics"] for p in values)}
    return {"questions": len(rows), "target_tokens": tokens,
            "write": aggregate_write_metrics(row["write"] for row in rows),
            "key_query_alignment": aggregate_key_query_alignment(row["key_query_alignment"] for row in rows),
            "memory_nll": loss / tokens, "empty_nll": empty_loss / tokens,
            "nll_improvement": (empty_loss - loss) / tokens,
            "generation_count": len(generated),
            "exact_accuracy": _mean(g["exact"] for g in generated),
            "normalized_exact_accuracy": _mean(g["normalized_exact"] for g in generated),
            "format_valid_fraction": _mean(g["format_valid"] for g in generated),
            "strict_accuracy": _mean(g["strict_answer_correct"] for g in generated),
            "lenient_accuracy": _mean(g["lenient_answer_correct"] for g in generated),
            "alias_strict_accuracy": _mean(g["alias_strict_answer_correct"] for g in generated),
            "alias_lenient_accuracy": _mean(g["alias_lenient_answer_correct"] for g in generated),
            "target_hit_fraction_mean": _mean(row["read"]["hit_fraction"] for row in rows),
            "query_head_norm_question_mean": [_mean(v[h] for v in head_rows) for h in range(len(head_rows[0]))] if head_rows else None,
            "precap_ratio_hit_question_mean": _mean(row["read"]["precap_ratio_hit_mean"] for row in rows
                if row["read"].get("precap_ratio_hit_mean") is not None),
            "read_by_scope": {scope: {
                "positions": sum(row["read"][scope]["prediction_positions"] for row in rows),
                "hit_positions": sum(row["read"][scope]["hit_positions"] for row in rows),
                "query_joint_norm_hit_mean": _weighted_read_mean(rows, scope, "query_joint_norm_hit_mean"),
                "query_head_norm_hit_mean": _weighted_head_mean(rows, scope),
                "query_norms_all": aggregate_query_norm_statistics(row["read"][scope]["query_norms_all"] for row in rows),
                "query_norms_hits": aggregate_query_norm_statistics(row["read"][scope]["query_norms_hits"] for row in rows),
                "state_frobenius_hit_mean": _weighted_read_mean(rows, scope, "state_frobenius_hit_mean"),
                "state_head_frobenius_hit_mean": _weighted_head_mean(rows, scope, "state_head_frobenius_hit_mean"),
                "state_joint_frobenius_hit_mean": _weighted_read_mean(rows, scope, "state_joint_frobenius_hit_mean"),
                "precap_ratio_hit_mean": _weighted_read_mean(rows, scope, "precap_ratio_hit_mean"),
                "precap_ratio_above_one_hit_fraction": _weighted_read_mean(rows, scope, "precap_ratio_above_one_hit_fraction"),
            } for scope in ("prompt", "target", "all")},
            "probes_by_name": {name: aggregate_probes(values) for name, values in sorted(probes.items())},
            "probes_by_annotated_support_write": {name: aggregate_probes(values) for name, values in sorted(support.items())},
            "probes_by_measured_support_write": {name: aggregate_probes(values) for name, values in sorted(measured_support.items())},
            "probes_by_support_provenance_status": {name: aggregate_probes(values) for name, values in sorted(provenance.items())}}


def _head_mean(values):
    values = [value for value in values if value is not None]
    return [_mean(value[h] for value in values) for h in range(len(values[0]))] if values else None


def _weighted_read_mean(rows, scope, key):
    values = [row["read"][scope] for row in rows if row["read"][scope].get(key) is not None]
    count = sum(value["hit_positions"] for value in values)
    return sum(value[key] * value["hit_positions"] for value in values) / count if count else None


def _weighted_head_mean(rows, scope, key="query_head_norm_hit_mean"):
    values = [row["read"][scope] for row in rows if row["read"][scope].get(key) is not None]
    count = sum(value["hit_positions"] for value in values)
    return [sum(value[key][h] * value["hit_positions"] for value in values) / count
            for h in range(len(values[0][key]))] if count else None


def _query_groups(record):
    question = record["question"]
    groups = []
    query = question.get("query", {})
    when = query.get("time") if isinstance(query, dict) else None
    if when == "latest":
        groups.append("latest")
    elif type(when) is int:
        groups.append("year")
    if question.get("memory_role") == "retain":
        groups.append("retain")
    family = record.get("family", str(record.get("stratum", "")).split("/")[0])
    if family in ("babi_qa1", "babi_qa2"):
        groups.append("babi")
    if question.get("kind") in ("memory", "absent", "common"):
        groups.append(question["kind"])
    return groups


def _query_norm_summary(rows):
    probes = [probe for row in rows for probe in row["probes"]]
    return {"questions": len(rows),
        "prompt_hits": aggregate_query_norm_statistics(row["read"]["prompt"]["query_norms_hits"] for row in rows),
        "full_target": aggregate_query_norm_statistics(row["read"]["target"]["query_norms_all"] for row in rows),
        "probe": aggregate_query_norm_statistics(probe["read"]["query_norm_statistics"] for probe in probes),
        "recall_probe": aggregate_query_norm_statistics(probe["read"]["query_norm_statistics"] for probe in probes if _controlled_probe(probe)),
        "probe_kinds": {kind: sum(probe["kind"] == kind for probe in probes) for kind in sorted({p["kind"] for p in probes})}}


def aggregate_write_metrics(writes):
    """Preserve beta configuration; weight each measurement by its own count.

    Write-value ratios use write_value_events, which can differ from measured
    beta events. A missing ratio/logit observation is never a measured zero.
    """
    writes = list(writes)
    events = sum(write.get("write_events_measured", 0) for write in writes)
    blocks = sum(write.get("write_budget_blocks", 0) for write in writes)
    result = {"write_events_measured": events, "write_budget_blocks": blocks}
    declared = [write for write in writes if write.get("write_events_measured", 0)
                or "beta_mode" in write or "beta_configured" in write]
    modes = {write.get("beta_mode") for write in declared}
    # Native diagnostics may contain tuples; JSON reloads contain lists.
    # Compare per-head configurations by value without merging the heads.
    configured = {tuple(value) if isinstance(value, (list, tuple)) else value
                  for value in (write.get("beta_configured") for write in declared)}
    if len(modes) > 1 or len(configured) > 1:
        raise ValueError("write summaries have differing beta modes or configured values")
    result["beta_mode"] = next(iter(modes), None)
    beta_configured = next(iter(configured), None)
    result["beta_configured"] = list(beta_configured) if isinstance(beta_configured, tuple) else beta_configured
    active = [write for write in writes if write.get("write_events_measured", 0)]
    for name in ("beta_mean", "beta_gt_099_fraction", "beta_lt_001_fraction", "beta_exact_0_or_1_fraction"):
        result[name] = [sum(write[name][h] * write["write_events_measured"] for write in active) / events
                        for h in range(len(active[0][name]))] if events else None
    logits_available = (events and result["beta_mode"] != "fixed"
                        and all(write.get("beta_logit_abs_max") is not None for write in active))
    result["beta_logit_abs_max"] = [max(write["beta_logit_abs_max"][h] for write in active)
        for h in range(len(active[0]["beta_logit_abs_max"]))] if logits_available else None
    for name, reduce in (("beta_min", min), ("beta_max", max)):
        result[name] = ([reduce(values) for values in zip(*(row[name] for row in active), strict=True)]
                        if active and all(row.get(name) is not None for row in active) else None)
    value_events = sum(write.get("write_value_events", 0) for write in writes)
    result["write_value_events"] = value_events
    value_active = [write for write in writes if write.get("write_value_events", 0)]
    for name in ("write_value_raw_ratio_mean", "write_value_capped_ratio_mean", "write_value_above_cap_fraction"):
        result[name] = sum(write[name] * write["write_value_events"] for write in value_active) / value_events if value_events else None
    for name in ("write_value_raw_ratio_max", "write_value_capped_ratio_max"):
        result[name] = max(write[name] for write in value_active) if value_events else None
    active = [write for write in writes if write.get("write_budget_blocks", 0)]
    result["budget_bound_fraction"] = sum(write["budget_bound_fraction"] * write["write_budget_blocks"]
        for write in active) / blocks if blocks else None
    for name in ("q", "T", "mass"):
        result[f"budget_{name}_mean"] = sum(write[f"budget_{name}_mean"] * write["write_budget_blocks"]
            for write in active) / blocks if blocks else None
        result[f"budget_{name}_max"] = max(write[f"budget_{name}_max"] for write in active) if blocks else None
    return result


@torch.no_grad()
def evaluate_records(runner, records, *, generate=True, max_new_tokens=256,
                     scoring_plan=None, expected_strata=None, expected_counts=None, arm=None):
    """Return compact JSON-serializable rows and summaries, without publishing.

    All split/target/probe validation occurs before the first source write.
    Each question writes source once, then compares the same teacher-forcing
    tokens with populated and empty memory. Generation uses populated memory.
    """
    if type(generate) is not bool or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("generate must be boolean and max_new_tokens positive")
    arm = getattr(runner, "readout_arm", "R") if arm is None else arm
    if arm not in ("R", "X") or getattr(runner, "readout_arm", arm) != arm:
        raise ValueError("evaluation arm must be R/X and agree with runner.readout_arm")
    prepared = _prepare(runner, records, arm=arm)
    full_plan = scoring_plan is not None or expected_strata is not None
    if full_plan:
        if any(record.get("stratum") is None for record, *_ in prepared):
            raise ValueError("registered scoring requires a stratum for every occurrence")
        if scoring_plan is not None:
            items = {item["id"]: item for item in scoring_plan["items"]}
            if len(items) != len(scoring_plan["items"]) or set(items) != {record["id"] for record, *_ in prepared}:
                raise ValueError("full-plan evaluation omitted or repeated an occurrence")
            if any(any(record.get(key) != value for key, value in items[record["id"]].items())
                   for record, *_ in prepared):
                raise ValueError("evaluation occurrence differs from the registered plan")
    rows = []
    for record, tags, encoded, probes in prepared:
        if hasattr(runner, "reset_write_metrics"):
            runner.reset_write_metrics()
        support_indices = _support_indices(record, probes)
        key_trace = SourceKeyTrace(runner, record) if arm == "R" and any(_controlled_probe(p) for p in probes) else None
        write_kwargs = {"key_observer": key_trace.observe_write} if key_trace is not None and key_trace.enabled else {}
        trace = None
        if support_indices:
            from .source_trace import SourceWriteTrace
            trace = SourceWriteTrace()
            state = runner.write_sources(record["source_blocks"], trace=trace, **write_kwargs)
        else:
            state = runner.write_sources(record["source_blocks"], **write_kwargs)
        writes = runner.write_metrics() if hasattr(runner, "write_metrics") else {}
        memory_logp, read = _teacher_force(runner, state, encoded, probes=probes)
        empty_logp, _ = _teacher_force(runner, runner.memory.empty(), encoded)
        measured = []
        for probe in probes:
            index = probe["token_index"]
            populated, empty = memory_logp[index], empty_logp[index]
            probe_read = read["probes"][probe["name"]]
            provenance = {"status": "missing_support" if _controlled_probe(probe) else "not_applicable",
                          "support_write_index": None}
            if _controlled_probe(probe) and trace is not None:
                row_id = probe_read["row_id"]
                provenance = trace.resolve(tuple(row_id) if row_id is not None else None, support_indices)
            measured_ordinal = provenance["support_write_index"] if provenance["status"] == "verified" else None
            if provenance["status"] == "verified" and (type(measured_ordinal) is not int or measured_ordinal < 1):
                raise RuntimeError("verified source trace returned an invalid write ordinal")
            measured.append({**probe, "memory_log_probability": populated, "empty_log_probability": empty,
                "memory_probability": math.exp(populated), "empty_probability": math.exp(empty),
                "log_probability_gain": populated - empty, "read": probe_read,
                "support_provenance": provenance, "measured_support_write_index": measured_ordinal})
        key_diagnostics = evaluate_key_query_alignment(record, measured, key_trace, trace, arm=arm)
        generated = None
        if generate:
            output = runner.generate(state, record["question"]["question"], max_new_tokens=max_new_tokens)
            generated = {**output, **score_answer(output["text"], record["question"]["answer"],
                aliases=_question_aliases(record["question"]), completed=output["stopped_on_eos"], arm=arm)}
        count = len(memory_logp)
        loss, empty_loss = -sum(memory_logp), -sum(empty_logp)
        occurrence = {key: value for key, value in record.items()
                      if key not in ("source_blocks", "question", "probes", "kind")}
        rows.append({**occurrence, "id": record["id"], "split": "val", "tags": tags, "readout_arm": arm,
            "query_groups": _query_groups(record),
            "recall_probe_status": "available_in_R" if arm == "R" else "not_applicable_to_bare_answer_X",
            "stratum": record.get("stratum"), "reference": record["question"],
            "write": writes,
            "key_query_alignment": key_diagnostics,
            "teacher_forced": {"target_tokens": count, "memory_loss_sum": loss,
                "empty_loss_sum": empty_loss, "memory_nll": loss / count,
                "empty_nll": empty_loss / count, "nll_improvement": (empty_loss - loss) / count},
            "probes": measured, "read": read, "generation": generated})
    groups = defaultdict(list)
    for row in rows:
        for tag in row["tags"]:
            groups[tag].append(row)
    summary = {"schema": "bucket_delta_validation", "split": "val", "readout_arm": arm, **_aggregate(rows),
        "query_norm_summary": _query_norm_summary(rows),
        "query_norms_by_kind": {kind: _query_norm_summary([row for row in rows if row["reference"].get("kind") == kind])
                               for kind in ("memory", "absent", "common")},
        "query_norms_by_group": {group: _query_norm_summary([row for row in rows if group in row["query_groups"]])
                                for group in ("latest", "year", "retain", "babi")},
        "by_tag": {tag: _aggregate(group) for tag, group in sorted(groups.items())},
        "metric_contract": {
            "nll": f"token-weighted full {arm} continuation plus EOS; same teacher-forcing prefix for paired memory/empty",
            "probe": "first token covering an explicit rendered-target character span; default is answer_first_token, not a recalled place name",
            "support_write_index": "caller-provided 1-based annotation retained separately from measurement",
            "measured_support_write_index": "unique verified 1-based block-write ordinal in the selected exact row's surviving lifetime; source support_block_indices are 0-based original world.blocks positions; ambiguous/lost/no-hit are excluded from measured first/repeated groups",
            "generation": "frozen EOS-required primary strict/lenient policy; alias expansion is separately named",
            "read": "probe at prefix_length-1+target_token_index; disjoint prompt and target scopes plus all positions; usage does not prove specialization",
            "query_norms": "actual joint/per-head gated query norms, position weighted within memory/absent/common and prompt hits/probe/full target; X has no Recall probe",
            "write": "beta_mode/beta_configured are configuration metadata; beta means are write-event weighted effective rates; extrema span observed events and configured base beta has no logit; raw/capped value norm-to-row-cap ratios and above-cap fraction are weighted by write_value_events, maxima take observed maxima; budget statistics are block weighted",
            "key_query_alignment": "actual committed focal/other-entity same-relation source keys versus actual Recall query, per head; exact read row and surviving source lifetime verified; no re-encoding or replacement; missing/zero-direction evidence remains missing",
            "groups": "tags may overlap; probe means average measured probes; read means average questions"}}
    scored_rows = [row for row in rows if row["generation"] is not None and row["stratum"] is not None]
    if full_plan and generate and len(scored_rows) != len(rows):
        raise ValueError("registered scoring requires generation and a stratum for every occurrence")
    if scored_rows:
        selection = summarize_outputs(scored_rows, arm=arm, plan=scoring_plan,
            full_plan=full_plan, expected_strata=expected_strata, expected_counts=expected_counts)
        # Aliases are an extension; never rewrite the historical primary macro.
        strata = selection["macro_strata"]
        selection["alias_strict_macro"] = _mean(_mean(row["generation"]["alias_strict_answer_correct"]
            for row in scored_rows if row["stratum"] == name) for name in strata) if full_plan else None
        selection["alias_lenient_macro"] = _mean(_mean(row["generation"]["alias_lenient_answer_correct"]
            for row in scored_rows if row["stratum"] == name) for name in strata) if full_plan else None
        summary["scoring"] = selection
    elif full_plan and not generate:
        summary["scoring"] = {"primary_metric": "normalized_em_macro", "checkpoint_policy": "fixed_endpoint", "full_plan": False,
            "plan_occurrences_verified": scoring_plan is not None,
            "strict_macro": None, "lenient_macro": None, "normalized_em_macro": None,
            "reason": "teacher-forcing-only evaluation has no generated-answer accuracy"}
    summary["scoring_policy"] = policy_contract()
    return rows, summary

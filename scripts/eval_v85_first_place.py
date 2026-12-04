"""Frozen VAL-only Recall first-place-token oracle, original vs E-only writes.

No model construction, training, free generation, or TEST input. All 120
controlled memory occurrences remain in coverage. Correct-public-slot metrics
exclude no-hit, count-one, evicted, and non-support rows. Pairing is by the same
occurrence, exact key, support block, and current write lifetime.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch

SCHEMA = "v85_recall_first_place_token_oracle_v1"
MISSING = object()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def first_place_plan(runner, question):
    """Use native joint target IDs; exclude the gold first place token itself."""
    from v7_text_contract import render_question, target_text
    if runner.readout_arm != "R" or question.get("kind") != "memory" or not question.get("needs_recall"):
        raise ValueError("requires R controlled memory with Recall")
    rendered = render_question(question, arm="R")
    body = "\n".join(rendered["recall"])
    text = target_text(question, arm="R")
    if text != "Recall:\n" + body + "\nAnswer: " + rendered["answer"]:
        raise ValueError("target differs from native R Recall contract")
    answer = rendered["answer"]
    pattern = r"(?<!\w)" + re.escape(answer) + r"(?!\w)"
    matches = list(re.finditer(pattern, body))
    if len(matches) != 1:
        raise ValueError("controlled answer must appear exactly once in Recall")
    start = len("Recall:\n") + matches[0].start()
    encoded = runner.target_encoding(question)
    prompt, target = list(encoded["prompt_ids"]), list(encoded["target_ids"])
    offsets = [tuple(pair) for pair in encoded["target_offsets"]]
    if (not prompt or not target or target[-1] != runner.pilot.eos
            or list(encoded["all_ids"]) != prompt + target or len(offsets) != len(target)-1):
        raise ValueError("native joint encoding/EOS contract differs")
    if any(not 0 <= left < right <= len(text) for left, right in offsets):
        raise ValueError("invalid target token offsets")
    candidates = [i for i, (left, right) in enumerate(offsets) if left <= start < right]
    if len(candidates) != 1:
        raise ValueError("first place character lacks one exact token boundary")
    index = candidates[0]
    left, right = offsets[index]
    if text[left:start].strip() or right > len("Recall:\n") + len(body):
        raise ValueError("place token crosses non-whitespace prefix or Recall boundary")
    ids = prompt + target[:index]
    return {"prefix_ids": ids, "prefix_ids_sha256": canonical(ids),
        "target_sha256": canonical(text), "target_index": index,
        "read_position": len(ids)-1, "gold_token_id": target[index],
        "gold_token_text": runner.pilot.tokenizer.decode([target[index]]),
        "place_start_character": start, "token_offset": [left, right],
        "prompt_tokens": len(prompt), "gold_prefix_tokens": index,
        "reference_prefix": text[:left], "answer": answer}


def route_records(state, traces, index, support):
    """Metadata-only policy: public certified support, otherwise mixed for K2."""
    if support.get("status") != "verified":
        raise ValueError("controlled support provenance must be certified")
    records = []
    for trace in traces:
        row = trace.get("row")
        record = {"position": int(trace["position"]), "row": None,
            "key": None, "status": "no_hit", "forced_index": None,
            "support_available": False, "write_count": 0,
            "support_write_ordinal": None, "support_write_class": None,
            "support_block_id": None, "target_slot": None,
            "run_write_block_ids": [], "source_write_block_ids": [],
            "public_slot_block_ids": []}
        if row is None:
            records.append(record)
            continue
        row, key = tuple(row), tuple(trace["key"])
        if tuple(state.row_keys[row]) != key:
            raise RuntimeError("read exact key differs from current row")
        final = index["final"].get((row, key))
        if final is None:
            raise RuntimeError("read lacks actual final write provenance")
        writes = list(final["run_write_block_ids"])
        count = int(state.counts[row])
        slots = [slot.block_id for slot in state.appearance_slots.get(row, ())]
        if (count != len(writes) or writes != sorted(set(writes)) or not writes
                or slots != (writes[-2:] if count >= 2 else [])):
            raise RuntimeError("write lifetime and actual public slots disagree")
        relevant = set(support["by_key"].get((row, key), ()))
        resident = [block for block in slots if block in relevant]
        record.update(row=list(row), key=list(key), write_count=count,
            run_write_block_ids=writes, public_slot_block_ids=slots,
            source_write_block_ids=list(index["writes"].get((row, key), ())),
            support_key_block_ids=sorted(relevant))
        if count == 1:
            record["status"] = "single_write_support_mixed" if writes[0] in relevant else "single_write_without_support"
        elif resident:
            block = max(resident)
            ordinal = writes.index(block) + 1
            record.update(status="support_public_slot" if len(resident) == 1 else "ambiguous_support_public_slots",
                forced_index=slots.index(block)+1, support_available=len(resident) == 1,
                support_block_id=block, support_write_ordinal=ordinal,
                support_write_class="first" if ordinal == 1 else "later",
                target_slot="old" if slots.index(block) == 0 else "new")
        else:
            record["forced_index"] = 0
            record["status"] = ("support_evicted_from_slots" if relevant.intersection(writes)
                else "support_lost_before_current_lifetime" if relevant else "support_never_on_key")
        records.append(record)
    return records


@contextmanager
def force_oracle_route(gate, records):
    """Override only existing candidate choice, preserving V7 gamma or V8 state."""
    if torch.is_grad_enabled():
        raise ValueError("oracle routing requires no_grad")
    if getattr(gate, "force_open", False) or getattr(gate, "force_mixed", False):
        raise ValueError("oracle starts from normal routing")
    is_v8 = callable(getattr(gate, "read_forward", None))
    name = "read_forward" if is_v8 else "route"
    previous = vars(gate).get(name, MISSING)
    original = getattr(gate, name)
    calls = []

    def choices(selected, available):
        if len(selected) != len(records):
            raise ValueError("oracle route must cover exactly one complete prefix")
        target = selected.new_tensor([-1 if r["forced_index"] is None else r["forced_index"] for r in records])
        chosen = torch.where(target >= 0, target, selected)
        if not bool(available.gather(1, chosen[:, None]).all()):
            raise ValueError("oracle selected unavailable public slot")
        calls.append({"positions": len(records), "forced_positions": int((target >= 0).sum()),
            "changed_positions": int((chosen != selected).sum()),
            "first_place_actual_index": int(chosen[-1]),
            "first_place_unforced_index_on_oracle_hidden": int(selected[-1])})
        return chosen, target >= 0

    def v7_route(codes, hidden, available):
        weights, selected, logits = original(codes, hidden, available)
        chosen, mask = choices(selected, available)
        hard = torch.nn.functional.one_hot(chosen, weights.shape[-1]).to(weights.dtype)
        return torch.where(mask[:, None], hard, weights), chosen, logits

    def v8_forward(values, codes, hidden, hits, available, **kwargs):
        injected, aux, prefix, diagnostic = original(values, codes, hidden, hits, available, **kwargs)
        chosen, mask = choices(diagnostic["selected"], available)
        selected_values = values[torch.arange(len(values), device=values.device), chosen]
        diagnostic = {**diagnostic, "selected": chosen}
        return torch.where(mask[:, None], selected_values, injected), aux, prefix, diagnostic

    setattr(gate, name, v8_forward if is_v8 else v7_route)
    try:
        yield calls
    finally:
        if previous is MISSING:
            delattr(gate, name)
        else:
            setattr(gate, name, previous)


@torch.no_grad()
def score_first_place(runner, state, plan, index, support):
    from eval_v8_selector import suppress_legacy_trace
    from v8_readout import qa_scope
    ids = plan["prefix_ids"]
    traces = runner.memory.read_trace(state, ids, start=0, allowed_orders=(1, 2, 3))
    if [int(t["position"]) for t in traces] != list(range(len(ids))):
        raise ValueError("memory trace does not cover every prefix input position")
    records = route_records(state, traces, index, support)
    with suppress_legacy_trace(runner), qa_scope(runner):
        residual = runner.native(state, ids)
        with force_oracle_route(runner.writer.readout_gate, records) as calls:
            hidden, cache = runner.pilot.run_base(runner.pilot.embeddings(ids), residual=residual)
    if len(calls) != 1:
        raise RuntimeError("first-place TF must execute exactly one complete oracle read")
    logits = runner.pilot.logit(hidden[-1:]).float()
    logprob = float(torch.log_softmax(logits, dim=-1)[0, plan["gold_token_id"]])
    if not math.isfinite(logprob) or logprob > 0:
        raise ValueError("invalid gold-token log probability")
    del hidden, cache, logits, residual
    probability = math.exp(logprob)
    return {"logprob": logprob, "nll": -logprob, "probability": probability,
        "probability_gt_half": logprob > math.log(.5), "first_place_route": records[-1],
        "oracle_path": {**calls[0], "by_status": dict(Counter(r["status"] for r in records))}}


def metrics(rows):
    n = len(rows)
    over = sum(bool(r["probability_gt_half"]) for r in rows)
    mean_nll = math.fsum(r["nll"] for r in rows)/n if n else None
    return {"n": n, "mean_probability": math.fsum(r["probability"] for r in rows)/n if n else None,
        "mean_nll": mean_nll, "geometric_mean_probability": math.exp(-mean_nll) if n else None,
        "probability_gt_half": {"numerator": over, "denominator": n, "rate": over/n if n else None}}


def summarize_arm(rows):
    eligible = [r for r in rows if r["first_place_route"]["support_available"]]
    groups = {"all_120_descriptive": metrics(rows), "correct_public_slot": metrics(eligible)}
    for label in ("first", "later"):
        groups["support_write/" + label] = metrics([r for r in eligible if r["first_place_route"]["support_write_class"] == label])
    exact2 = [r for r in eligible if r["first_place_route"]["write_count"] == 2]
    groups["exact_two_writes"] = metrics(exact2)
    for slot in ("old", "new"):
        groups["exact_two_writes/" + slot] = metrics([r for r in exact2 if r["first_place_route"]["target_slot"] == slot])
    by_ordinal = defaultdict(list)
    for row in eligible:
        by_ordinal[row["first_place_route"]["support_write_ordinal"]].append(row)
    return {"coverage": dict(sorted(Counter(r["first_place_route"]["status"] for r in rows).items())),
        "groups": groups, "by_support_write_ordinal": {str(k): metrics(v) for k, v in sorted(by_ordinal.items())}}


def paired_identity(row):
    route = row["first_place_route"]
    return (tuple(route["row"] or ()), tuple(route["key"] or ()), route["support_block_id"],
        tuple(route["run_write_block_ids"]), route["support_write_ordinal"])


def paired_metrics(pairs):
    n = len(pairs)
    improved = sum(not a["probability_gt_half"] and b["probability_gt_half"] for a, b in pairs)
    regressed = sum(a["probability_gt_half"] and not b["probability_gt_half"] for a, b in pairs)
    return {"n": n, "original": metrics([a for a, _ in pairs]), "input_only": metrics([b for _, b in pairs]),
        "delta_mean_probability": math.fsum(b["probability"]-a["probability"] for a,b in pairs)/n if n else None,
        "delta_mean_nll": math.fsum(b["nll"]-a["nll"] for a,b in pairs)/n if n else None,
        "probability_gt_half_gained": improved, "probability_gt_half_lost": regressed,
        "delta_probability_gt_half_rate": (improved-regressed)/n if n else None,
        "probability_improved": sum(b["probability"] > a["probability"] for a,b in pairs),
        "probability_regressed": sum(b["probability"] < a["probability"] for a,b in pairs)}


def summarize_paired(rows):
    all_pairs, comparable, excluded = [], [], []
    transitions = Counter()
    for row in rows:
        a, b = row["conditions"]["original"], row["conditions"]["input_only"]
        all_pairs.append((a,b))
        ar, br = a["first_place_route"], b["first_place_route"]
        transitions[ar["status"] + " -> " + br["status"]] += 1
        reason = ("original_support_unavailable" if not ar["support_available"] else
            "input_only_support_unavailable" if not br["support_available"] else
            "key_support_or_lifetime_changed" if paired_identity(a) != paired_identity(b) else None)
        if reason is None:
            comparable.append((a,b))
        else:
            excluded.append({"id": row["id"], "reason": reason,
                "original_status": ar["status"], "input_only_status": br["status"]})
    groups = {"all_120_descriptive": paired_metrics(all_pairs), "same_correct_public_slot": paired_metrics(comparable)}
    for label in ("first", "later"):
        groups["support_write/" + label] = paired_metrics([(a,b) for a,b in comparable if a["first_place_route"]["support_write_class"] == label])
    exact2 = [(a,b) for a,b in comparable if a["first_place_route"]["write_count"] == 2]
    groups["exact_two_writes"] = paired_metrics(exact2)
    for slot in ("old", "new"):
        groups["exact_two_writes/" + slot] = paired_metrics([(a,b) for a,b in exact2 if a["first_place_route"]["target_slot"] == slot])
    return {"groups": groups, "coverage_transitions": dict(sorted(transitions.items())), "excluded_pairs": excluded}


def controlled_cohort(worlds, plan, metadata):
    from v7_curriculum_inputs import verify_validation_plan
    if plan.get("split") != "val" or len(plan.get("items", [])) != 320 or metadata.get("readout_arm") != "R":
        raise ValueError("requires frozen R val320 plan")
    indexed = verify_validation_plan(plan, worlds, dataset_sha256=metadata["dataset_sha256"], split="val")
    cohort = []
    for item in plan["items"]:
        world = indexed[item["world_id"]]
        question = next(q for q in world["questions"] if q["id"] == item["question_id"])
        if world.get("family") == "controlled_relation_time" and question.get("kind") == "memory":
            cohort.append((item, world, question))
    if len(cohort) != 120 or len({item["id"] for item, _, _ in cohort}) != 120:
        raise ValueError("controlled memory cohort must contain exactly 120 unique planned occurrences")
    return cohort


def validate_paired_runner(runner, metadata):
    import v7_runtime
    from looped_delta_ngram.memory.next_token import event_successor_features
    from v8_readout import V8Runner
    if (metadata.get("checkpoint_step") != 48322 or isinstance(runner, V8Runner)
            or type(runner) is not v7_runtime.V7Runner):
        raise ValueError("zero-shot paired check requires unmodified R48322 V7.5 reader")
    if v7_runtime.event_successor_features is not event_successor_features:
        raise ValueError("original write condition is already patched; leave input-only scope before pairing")


@torch.no_grad()
def _evaluate(runner, worlds, val_plan, out, metadata, *, paired):
    from eval_v8_selector import parameter_snapshot, support_provenance, write_with_provenance
    from v7_runtime import state_fingerprint
    from v85_write import input_only_writes
    if runner.readout_arm != "R":
        raise ValueError("requires R runner")
    if paired:
        validate_paired_runner(runner, metadata)
    cohort = controlled_cohort(worlds, val_plan, metadata)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    before = parameter_snapshot(runner)
    expected_hash = metadata.get("writer_sha256")
    if not expected_hash or before["writer"] != expected_hash:
        raise ValueError("restored writer differs from metadata")
    flags = [(runner.writer, runner.writer.training), (runner.pilot.base, runner.pilot.base.training)]
    for module, _ in flags:
        module.eval()
    started, rows = time.monotonic(), []
    manifest = {"schema": SCHEMA, "status": "started", "metadata": metadata,
        "plan_sha256": val_plan["plan_sha256"], "paired": paired, "cohort_n": 120,
        "cohort_sha256": canonical([item for item, _, _ in cohort]),
        "write_comparison": "original first [E,1], later [U,0] vs input-only all valid [E,1]; combined feature/bit change",
        "read_policy": "full query/gold-prefix path oracle; certified existing support slot, latest if ambiguous; K2 without support uses mixed; count-one/no-hit unchanged",
        "token_metric": "first token overlapping answer location inside Recall, native joint tokenization, full gold prefix only before that token",
        "first_later_definition": "actual support write ordinal within current exact-key lifetime; deletion/rebirth and collision replacement reset the count",
        "correct_slot_population": "exactly one certified support public slot at first-place read; no-hit/single-write/evicted/ambiguous excluded",
        "paired_population": "both conditions have the same exact key, support block, and current write lifetime with a unique public support slot",
        "test_access": False, "optimizer_steps": 0, "free_generation_calls": 0,
        "writer_sha256": before["writer"]}
    write_json(out / "manifest.json", manifest)
    conditions = ("original", "input_only") if paired else ("input_only",)
    try:
        with (out / "outputs.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for number, (item, world, question) in enumerate(cohort, 1):
                plan = first_place_plan(runner, question)
                results = {}
                for condition in conditions:
                    scope = input_only_writes() if condition == "input_only" else nullcontext()
                    with scope:
                        state, layout, index = write_with_provenance(runner, world)
                    fingerprint = state_fingerprint(state)
                    support = support_provenance(runner, world, question, layout)
                    results[condition] = score_first_place(runner, state, plan, index, support)
                    if state_fingerprint(state) != fingerprint:
                        raise RuntimeError("oracle TF mutated historical memory")
                    results[condition]["state_sha256"] = fingerprint
                    del state, layout, index, support
                row = {**item, "first_place": {k:v for k,v in plan.items() if k != "prefix_ids"}, "conditions": results}
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps({"event": "first_place_complete", "completed": number, "total": 120,
                    "id": item["id"], "elapsed_seconds": time.monotonic()-started}), flush=True)
        if parameter_snapshot(runner) != before:
            raise RuntimeError("oracle TF changed parameters or gradient buffers")
        result = {**manifest, "status": "complete", "completed_questions": len(rows),
            "conditions": {c:summarize_arm([row["conditions"][c] for row in rows]) for c in conditions},
            "paired_metrics": summarize_paired(rows) if paired else None,
            "parameters_unchanged": True, "gradients_unchanged": True, "memory_readonly": True,
            "elapsed_seconds": time.monotonic()-started,
            "outputs_sha256": hashlib.sha256((out/"outputs.jsonl").read_bytes()).hexdigest()}
        write_json(out / "summary.json", result)
        return result
    except Exception as error:
        write_json(out / "failure.json", {"schema": SCHEMA, "status": "failed",
            "error": str(error), "completed_questions": len(rows)})
        raise
    finally:
        for module, training in flags:
            module.train(training)


def evaluate_paired_oracle_first_place(runner, worlds, val_plan, out, metadata):
    """R48322 frozen paired diagnostic: two fresh world writes per occurrence."""
    return _evaluate(runner, worlds, val_plan, out, metadata, paired=True)


def evaluate_terminal_oracle_first_place(runner, worlds, val_plan, out, metadata):
    """Terminal V8.5 extra TF line; nested input-only writer scopes are safe."""
    return _evaluate(runner, worlds, val_plan, out, metadata, paired=False)

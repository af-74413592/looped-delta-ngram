"""Read-only full-history teacher / memory-student distribution diagnostics.

No KD loss, backward pass, optimizer, or model/state update is introduced. The
student runs the archived Pilot.answer unchanged. Its actually consumed response
token IDs drive an independent, unpatched frozen-backbone teacher cache. Gold
trajectories are explicitly teacher-forced diagnostics, not free accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import torch
from looped_delta_ngram.model import pilot as model_api
from looped_delta_ngram.eval.scoring import score
from looped_delta_ngram.train.checkpoint import load_checkpoint, load_addons_strict, package_source_hashes
from looped_delta_ngram.diagnostics.common import resolve_saved_asset

COLORS = ("red", "blue", "green", "yellow")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_logs(student_logits, teacher_logits):
    p = student_logits.detach().float()
    q = teacher_logits.detach().float()
    if p.ndim != 1 or p.shape != q.shape or not p.numel():
        raise ValueError("Both logits must be nonempty, identically shaped vocabulary vectors")
    if not bool(torch.isfinite(p).all() and torch.isfinite(q).all()):
        raise ValueError("Non-finite logits; do not silently redefine KL support")
    return p.log_softmax(0), q.log_softmax(0)


def full_vocab_metrics(student_logits, teacher_logits, top_k=64, top_n=5):
    """p=student, q=teacher; all distribution arithmetic is float32."""
    lp, lq = normalized_logs(student_logits, teacher_logits)
    p, q = lp.exp(), lq.exp()
    lm = torch.logaddexp(lp, lq) - math.log(2.0)
    teacher_indices = torch.topk(lq, min(top_k, q.numel())).indices
    top = {}
    for name, log_probs in (("student", lp), ("teacher", lq)):
        values, indices = torch.topk(log_probs, min(top_n, log_probs.numel()))
        top[name + "_top5"] = [{"id": int(i), "probability": float(v.exp())}
                              for i, v in zip(indices, values)]
    return {
        "forward_kl_q_teacher_p_student": max(0.0, float((q * (lq - lp)).sum())),
        "reverse_kl_p_student_q_teacher": max(0.0, float((p * (lp - lq)).sum())),
        "jsd": max(0.0, float(0.5 * ((q * (lq - lm)).sum() + (p * (lp - lm)).sum()))),
        "teacher_top64_mass": float(q[teacher_indices].sum()),
        "student_mass_on_teacher_top64": float(p[teacher_indices].sum()),
        "teacher_top64_count": int(teacher_indices.numel()),
        "student_top1_id": int(lp.argmax()), "teacher_top1_id": int(lq.argmax()),
        **top,
    }


def build_color_probe(tokenizer, target, gold_color):
    """Assert four single-token alternatives have precisely the same prefix."""
    if gold_color not in COLORS:
        raise ValueError("Unknown gold color")
    matches = list(re.finditer(r"\b" + re.escape(gold_color) + r"\b", target))
    if len(matches) != 1:
        raise ValueError("Expected exactly one annotated color word")
    start, stop = matches[0].span()
    alternatives = {}
    for color in COLORS:
        text = target[:start] + color + target[stop:]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        positions = [i for i, (a, b) in enumerate(encoded["offset_mapping"])
                     if a < start + len(color) and b > start]
        if len(positions) != 1:
            raise ValueError("Color alternative is not exactly one token: " + color)
        position = positions[0]
        token_id = encoded["input_ids"][position]
        if tokenizer.decode([token_id]).strip().lower() != color:
            raise ValueError("Color token includes additional lexical content: " + color)
        alternatives[color] = {"position": position, "prefix_ids": encoded["input_ids"][:position],
                               "token_id": token_id}
    gold = alternatives[gold_color]
    if any(x["position"] != gold["position"] or x["prefix_ids"] != gold["prefix_ids"]
           for x in alternatives.values()):
        raise ValueError("Four color alternatives do not share exactly the same token prefix")
    if len({x["token_id"] for x in alternatives.values()}) != len(COLORS):
        raise ValueError("Color alternatives do not have four distinct token IDs")
    return {"position": gold["position"], "prefix_ids": list(gold["prefix_ids"]),
            "gold_color": gold_color, "gold_token_id": gold["token_id"],
            "token_ids": {color: alternatives[color]["token_id"] for color in COLORS}}


def color_metrics(student_logits, teacher_logits, probe, response_prefix_ids):
    if list(response_prefix_ids) != probe["prefix_ids"]:
        raise ValueError("Cannot score gold-color probability at a different response prefix")
    lp, lq = normalized_logs(student_logits, teacher_logits)
    indices = torch.tensor([probe["token_ids"][c] for c in COLORS], device=lp.device)
    gold = probe["gold_token_id"]
    result = {"gold_color": probe["gold_color"], "gold_token_id": gold,
              "alternative_token_ids": dict(probe["token_ids"])}
    for name, log_probs in (("student", lp), ("teacher", lq)):
        conditional = log_probs[indices].softmax(0)
        result[name + "_correct_color_probability"] = float(log_probs[gold].exp())
        result[name + "_four_color_mass"] = float(log_probs[indices].exp().sum())
        result[name + "_four_color_conditional"] = {
            color: float(conditional[i]) for i, color in enumerate(COLORS)}
        result[name + "_top1_is_gold_color_token"] = int(log_probs.argmax()) == gold
        result[name + "_conditional_top1_color"] = COLORS[int(conditional.argmax())]
    return result


def generated_color_positions(tokenizer, token_ids):
    """Only label observed color words when decoded text round-trips to the IDs."""
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded["input_ids"]) != list(token_ids):
        return {}, "generated_text_does_not_roundtrip_to_actual_token_ids"
    positions = {}
    for match in re.finditer(r"\b(red|blue|green|yellow)\b", text.lower()):
        overlaps = [i for i, (a, b) in enumerate(encoded["offset_mapping"])
                    if a < match.end() and b > match.start()]
        if len(overlaps) == 1:
            positions[overlaps[0]] = match[0]
    return positions, None


def select_samples(samples, maximum):
    if maximum <= 0 or maximum >= len(samples):
        return list(samples)
    # First cover distinct worlds, then fill with additional episode orderings.
    chosen, used, indices = [], set(), set()
    for index, sample in enumerate(samples):
        world = tuple(sorted(tuple(pair) for pair in sample["world"]))
        if world not in used:
            chosen.append(sample); used.add(world); indices.add(index)
            if len(chosen) == maximum:
                return chosen
    for index, sample in enumerate(samples):
        if index not in indices:
            chosen.append(sample)
            if len(chosen) == maximum:
                break
    return chosen


def memory_snapshot(state):
    rows = sorted(state.delta)
    values = (torch.stack([state.delta[row].detach().float().cpu() for row in rows])
              if rows else torch.empty((0, 0)))
    beta = {}
    for stage, tensors in sorted(state.beta_values.items()):
        beta[stage] = []
        for tensor in tensors:
            value = tensor.detach().cpu().contiguous()
            beta[stage].append({"shape": list(value.shape), "dtype": str(value.dtype),
                                "sha256": hashlib.sha256(
                                    value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()})
    metadata = {"owner": state.owner, "rows": rows,
                "counts": [state.counts.get(row, 0) for row in rows],
                "commits": dict(state.commits), "events": dict(state.events),
                "beta_values": beta}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    digest.update(values.contiguous().numpy().tobytes())
    return metadata, values, digest.hexdigest()


def compare_runs(first, second):
    fm, fv, fh = first["memory"]
    sm, sv, sh = second["memory"]
    same_shape = fv.shape == sv.shape
    return {
        "reply_token_ids_bit_exact": first["reply_ids"] == second["reply_ids"],
        "reply_completion_bit_exact": first["completion"] == second["completion"],
        "ce_bit_exact": first["loss"] == second["loss"],
        "reference_ce": first["loss"], "comparison_ce": second["loss"],
        "memory_metadata_equal": fm == sm,
        "memory_values_bit_exact": same_shape and torch.equal(fv, sv),
        "memory_max_abs_difference": (float((fv - sv).abs().max()) if fv.numel() else 0.0)
                                     if same_shape else None,
        "reference_memory_sha256": fh, "comparison_memory_sha256": sh,
    }


def parity_passes(record):
    return all(record[key] for key in (
        "reply_token_ids_bit_exact", "reply_completion_bit_exact", "ce_bit_exact",
        "memory_metadata_equal", "memory_values_bit_exact"))


def aggregate(records):
    fields = ("forward_kl_q_teacher_p_student", "reverse_kl_p_student_q_teacher", "jsd",
              "teacher_top64_mass", "student_mass_on_teacher_top64")
    output = {}
    for group in ("all", "color", "other"):
        rows = records if group == "all" else [r for r in records if r["token_group"] == group]
        output[group] = {"n": len(rows), **{
            name: sum(r[name] for r in rows) / len(rows) if rows else None for name in fields}}
    color_rows = [r["color_metrics"] for r in records if r["color_metrics"] is not None]
    output["aligned_color_probe"] = {"n": len(color_rows)}
    for name in ("teacher", "student"):
        output["aligned_color_probe"][name + "_correct_color_probability_mean"] = (
            sum(r[name + "_correct_color_probability"] for r in color_rows) / len(color_rows)
            if color_rows else None)
        output["aligned_color_probe"][name + "_top1_wrong_count"] = sum(
            not r[name + "_top1_is_gold_color_token"] for r in color_rows)
        output["aligned_color_probe"][name + "_conditional_color_wrong_count"] = sum(
            r[name + "_conditional_top1_color"] != r["gold_color"] for r in color_rows)
    return output


def make_probe_pilot(runner):
    class TeacherStepper:
        def __init__(self, pilot, prompt_ids):
            self.pilot, self.prompt_ids = pilot, list(prompt_ids)
            self.cache, self.consumed = None, []

        def next_logits(self, response_prefix_ids):
            prefix = list(response_prefix_ids)
            if self.pilot.base.model.layers[1]._forward_pre_hooks:
                raise AssertionError("Teacher forward would encounter a memory injection hook")
            if self.cache is None:
                if prefix:
                    raise AssertionError("First teacher step must have an empty response prefix")
                inputs = self.prompt_ids
            else:
                if len(prefix) != len(self.consumed) + 1 or prefix[:-1] != self.consumed:
                    raise AssertionError("Teacher response prefix is not the actual next student prefix")
                inputs = prefix[-1:]
            ids = torch.tensor([inputs], device=self.pilot.device)
            out = self.pilot.base.model(input_ids=ids, past_key_values=self.cache,
                                        use_cache=True, return_dict=True)
            self.cache = out.past_key_values
            self.consumed = prefix
            return self.pilot.base.lm_head(out.last_hidden_state[0, -1].to(torch.bfloat16)).float()

    class ProbePilot(runner.Pilot):
        def begin_diagnostic_episode(self, episode_id, trajectory, enabled):
            self.audit_enabled, self.trajectory, self.episode_id = enabled, trajectory, episode_id
            self.history, self.records, self.contexts, self.reply_ids = [], [], [], []
            self.current = None
            self.decode_active = False
            self.qa_index = 0

        def answer(self, state, qa, training, *args, **kwargs):
            self.decode_active = False
            self.current = None
            if self.audit_enabled and qa["turn_type"] == "question":
                self.current = {
                    "qa": qa, "training": training, "observed": [], "pending": None,
                    "targets": self.ids(qa["target"]) + [self.eos] if training else None,
                    "probe": build_color_probe(self.tokenizer, qa["target"], qa["color"]),
                    "rows": [], "qa_index": self.qa_index,
                }
            result = super().answer(state, qa, training, *args, **kwargs)
            actual_ids = list(self.last_reply_ids)
            self.reply_ids.append(actual_ids)
            if self.current is not None:
                context = self.current
                if context["observed"] != actual_ids:
                    raise AssertionError("Observed response token IDs differ from original Pilot.answer")
                if context["pending"] is not None and context["pending"] != self.eos:
                    raise AssertionError("An actual generated token was not observed")
                if bool(context["pending"] == self.eos) != bool(result[2]["completed"]):
                    raise AssertionError("EOS alignment differs from original Pilot.answer")
                actual_colors, warning = generated_color_positions(self.tokenizer, actual_ids)
                for row in context["rows"]:
                    row["actual_generated_color"] = actual_colors.get(row["step"])
                    row["token_group"] = (
                        "color" if (row["gold_color_position_aligned"] if training
                                    else row["step"] in actual_colors) else "other")
                self.records.extend(context["rows"])
                self.contexts.append({
                    "episode": self.episode_id, "trajectory": self.trajectory,
                    "qa_index": context["qa_index"], "question": qa["question"],
                    "teacher_history_messages": context["teacher_messages"],
                    "teacher_prompt_ids": context["teacher_prompt_ids"],
                    "student_prompt_ids": context["student_prompt_ids"],
                    "actual_reply_ids": actual_ids, "actual_reply": result[2]["text"],
                    "completed": result[2]["completed"],
                    "free_color_alignment_warning": warning,
                })
                self.qa_index += 1
            if self.audit_enabled:
                self.history.extend([{"role": "user", "content": qa["question"]},
                                     {"role": "assistant", "content": result[2]["text"]}])
            self.decode_active, self.current = False, None
            return result

        def prepare(self, *args, **kwargs):
            # prepare(trace=True) has non-response logit calls; never count them.
            self.decode_active = False
            prepared = super().prepare(*args, **kwargs)
            if self.current is not None:
                context = self.current
                messages = [dict(message) for message in self.history]
                messages.append({"role": "user", "content": context["qa"]["question"]})
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                context["teacher_messages"] = messages
                context["teacher_prompt_ids"] = self.ids(prompt)
                context["student_prompt_ids"] = list(prepared[3])
                context["teacher"] = TeacherStepper(self, context["teacher_prompt_ids"])
                self.decode_active = True
            return prepared

        def embeddings(self, ids):
            context = self.current
            if self.decode_active and context is not None and context["pending"] is not None:
                pending = context["pending"]
                if pending != self.eos:
                    actual = list(ids)
                    if actual != [pending]:
                        raise AssertionError("Student did not consume the exact selected token")
                    context["observed"].append(actual[0])
                    context["pending"] = None
            return super().embeddings(ids)

        def logit(self, hidden):
            student = super().logit(hidden)
            if not self.decode_active or self.current is None:
                return student
            context = self.current
            if context["pending"] is not None:
                raise AssertionError("Response logit called before the selected token was consumed")
            prefix = list(context["observed"])
            teacher = context["teacher"].next_logits(prefix)
            if context["teacher"].consumed != prefix:
                raise AssertionError("Teacher/student response token prefixes are not identical")
            chosen = context["targets"][len(prefix)] if context["training"] else int(student.argmax())
            probe = context["probe"]
            aligned = prefix == probe["prefix_ids"]
            if context["training"] and len(prefix) == probe["position"] and not aligned:
                raise AssertionError("Gold color position is not aligned")
            metrics = full_vocab_metrics(student, teacher)
            for name in ("teacher", "student"):
                metrics[name + "_top1_text"] = self.tokenizer.decode([metrics[name + "_top1_id"]])
                for item in metrics[name + "_top5"]:
                    item["text"] = self.tokenizer.decode([item["id"]])
            row = {
                "episode": self.episode_id, "trajectory": self.trajectory,
                "qa_index": context["qa_index"], "step": len(prefix),
                "response_prefix_ids": prefix, "teacher_response_prefix_ids": list(context["teacher"].consumed),
                "chosen_next_id": chosen, "chosen_next_text": self.tokenizer.decode([chosen]),
                "gold_color_position_aligned": aligned,
                "color_metrics": color_metrics(student, teacher, probe, prefix) if aligned else None,
                "color_metric_skip_reason": None if aligned else "not_the_exact_gold_color_prefix",
                **metrics,
            }
            if context["training"]:
                row["teacher_top1_matches_TF_target"] = metrics["teacher_top1_id"] == chosen
                row["student_top1_matches_TF_target"] = metrics["student_top1_id"] == chosen
            context["rows"].append(row)
            context["pending"] = chosen
            return student  # Return the exact original tensor; never teacher logits.

    return ProbePilot


def execute_episode(pilot, sample, trajectory, enabled):
    pilot.begin_diagnostic_episode(sample["id"], trajectory, enabled)
    loss, predictions, state = pilot.episode(
        sample, training=trajectory == "gold", retrieval_mode="hard", alpha=1.0, trace=False)
    result = {"loss": float(loss) if loss is not None else None,
              "reply_ids": list(pilot.reply_ids),
              "completion": [prediction["completed"] for prediction in predictions],
              "memory": memory_snapshot(state), "predictions": predictions,
              "records": list(pilot.records), "contexts": list(pilot.contexts)}
    pilot.last_trace, pilot.last_read_result = [], None
    return result


def configure_diagnostic_runtime():
    """Deterministic read-only evaluation; do not change archived training code."""
    if torch.cuda.is_initialized():
        raise RuntimeError("Set diagnostic determinism before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "num_threads": torch.get_num_threads(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "scope": "this read-only diagnostic process only; original training unchanged"}


def validate_checkpoint_config(checkpoint, config):
    recorded = checkpoint.get("args", {})
    keys = ("input_mode", "score_mode", "temperature", "gate_policy")
    mismatch = {key: {"checkpoint": recorded.get(key), "source_config": config.get(key)}
                for key in keys if key not in recorded or key not in config or recorded[key] != config[key]}
    if mismatch:
        raise ValueError("Checkpoint/source behavior mismatch: " + json.dumps(mismatch))
    return {key: recorded[key] for key in keys}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-step", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--writer-bundle", type=Path)
    parser.add_argument("--max-episodes", type=int, default=16)
    parser.add_argument("--trajectories", nargs="+", choices=("gold", "free"), default=["gold", "free"])
    options = parser.parse_args(argv)
    runtime = configure_diagnostic_runtime()
    root = options.root.resolve()
    run = options.run.resolve()
    source_run = (options.source_run or options.run).resolve()
    output = options.out.resolve()
    if not output.is_relative_to(root / "results"):
        raise ValueError("Diagnostic output must stay under the new root/results")
    if output.exists():
        raise FileExistsError("Use a new diagnostic output directory")
    output.mkdir(parents=True)
    config = json.loads((source_run / "config.json").read_text(encoding='utf-8'))
    checkpoint_path = (options.checkpoint or run / "final_addons.pt").resolve()
    checkpoint, compatibility_receipt = load_checkpoint(checkpoint_path, purpose='weights')
    settings = compatibility_receipt['effective_args']
    behavior = validate_checkpoint_config({'args': settings}, {**settings, **config})
    historical_sources = compatibility_receipt.get('historical_source_sha256', {})
    source = checkpoint_path.parent / "source_snapshot" if historical_sources else None
    if options.expected_step is not None and checkpoint["step"] != options.expected_step:
        raise ValueError("Wrong checkpoint step")
    ProbePilot = make_probe_pilot(model_api)
    pilot = ProbePilot(str(resolve_saved_asset(options.model or settings['model'], checkpoint_path, root)),
                       options.device or settings['device'], settings["input_mode"], settings["seed"],
                       writer_bundle=str(resolve_saved_asset(options.writer_bundle or settings['writer_bundle'], checkpoint_path, root)),
                       score_mode=settings["score_mode"], temperature=settings["temperature"],
                       gate_policy=settings["gate_policy"], diagnostics=True,
                       retrieval_space=settings['retrieval_space'])
    pilot.current, pilot.decode_active = None, False
    load_addons_strict(pilot, checkpoint["addons"])
    pilot.eval().requires_grad_(False)
    pilot.gate_warmup = False
    all_samples = json.loads((source_run / "data.json").read_text())["train"]
    samples = select_samples(all_samples, options.max_episodes)
    if not samples:
        raise ValueError("Diagnostic requires at least one training episode")
    result = {
        "status": "validating", "protocol": "read_only_distribution_gap_v1",
        "run": str(run), "source_run": str(source_run), "source_snapshot": str(source) if source else None,
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_sha(checkpoint_path),
        "checkpoint_step": checkpoint["step"], "input_mode": settings["input_mode"],
        "checkpoint_behavior_verified": behavior, "runtime": runtime,
        "checkpoint_compatibility": compatibility_receipt, "package_source_sha256": package_source_hashes(),
        "source_sha256": historical_sources,
        "episode_ids": [sample["id"] for sample in samples],
        "KD_training": False, "optimizer_created": False, "backward_called": False,
        "teacher": "same frozen unpatched backbone; complete actually observed turn history",
        "teacher_future_gold_in_context": False,
        "distribution_precision": "full-vocabulary float32",
        "gold_trajectory_is_main_free_accuracy": False,
        "token_group_semantics": {"gold": "asserted gold color-token position versus other",
                                  "free": "actual round-tripped generated color-word tokens versus other"},
        "free_color_probability_rule": "Only exact gold-color response prefixes have gold-color probabilities",
        "validation": {}, "trajectories": {},
    }
    started = time.monotonic()
    with torch.no_grad():
        # Keep strict separate token/CE/state checks, including an unhooked repeat
        # to expose underlying GPU nondeterminism rather than blame the hook.
        for trajectory in options.trajectories:
            first = execute_episode(pilot, samples[0], trajectory, False)
            repeated = execute_episode(pilot, samples[0], trajectory, False)
            instrumented = execute_episode(pilot, samples[0], trajectory, True)
            control = compare_runs(first, repeated)
            hooked = compare_runs(repeated, instrumented)
            result["validation"][trajectory] = {"original_repeat": control,
                                                 "original_vs_hooked": hooked}
            dump(output / "validation.json", result["validation"])
            if not parity_passes(control) or not parity_passes(hooked):
                result["status"] = "validation_failed"
                result["failure"] = "Strict N=1 parity failed; inspect token, CE and state fields separately"
                dump(output / "summary.json", result)
                raise RuntimeError(result["failure"])
            del first, repeated, instrumented
        for trajectory in options.trajectories:
            records, contexts, predictions = [], [], []
            for sample in samples:
                episode = execute_episode(pilot, sample, trajectory, True)
                records.extend(episode["records"])
                contexts.extend(episode["contexts"])
                predictions.extend([{**p, "episode": sample["id"]} for p in episode["predictions"]])
                print(json.dumps({"trajectory": trajectory, "episode": sample["id"],
                                  "qa_tokens": len(episode["records"]),
                                  "elapsed_seconds": round(time.monotonic() - started, 3)}), flush=True)
                del episode
            qa_predictions = [p for p in predictions if p["turn_type"] == "question"]
            payload = {"trajectory": trajectory, "records": records, "contexts": contexts,
                       "predictions": predictions, "metrics": aggregate(records)}
            dump(output / (trajectory + ".json"), payload)
            result["trajectories"][trajectory] = {"distribution_metrics": payload["metrics"],
                                                   "reply_metrics": score(qa_predictions)}
        result["status"] = "complete"
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        dump(output / "summary.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

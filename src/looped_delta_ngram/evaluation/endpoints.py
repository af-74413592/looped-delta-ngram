"""Shared MATH and HumanEval question and generation contracts.

Every engine receives only public prompt IDs and hashes. Stop IDs come from
the selected tokenizer and are intentionally absent from the source records.
"""
import hashlib
from pathlib import Path
import re

from ..qwen8b.evaluation import probe_data
from .journal import hash_value, require

PROMPT = ("Solve this mathematics problem. Give a concise solution showing only the essential "
          "steps in at most five short lines. On the last line, put only your final answer "
          "in \\boxed{...}. End your response immediately after the box.\n\n")
END = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
PILOT_SIZE = 8


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def math_items(probes):
    # Never pass reference completions to the generation routine.
    prefix, suffix = probe_data.MATH_PROMPT.format(problem="{problem}").split("{problem}")
    questions = []
    for p in probes:
        if p["kind"] != "math":
            continue
        source = p["question"]
        problem = source.removeprefix(prefix).removesuffix(suffix)
        require(sha_text(source) == p["prompt_sha256"], "changed MATH prompt")
        require(problem.strip() and prefix + problem + suffix == source, "unexpected raw question")
        questions.append(dict(id=p["id"], problem=problem, prompt_sha256=p["prompt_sha256"]))
    require(len(questions) == probe_data.COUNTS["math"], "wrong math population")
    return questions


def protocol(kind, stop_ids):
    """Record the settings shared by both endpoints for a given tokenizer."""
    require(kind in probe_data.COUNTS, "expected math or code")
    ids = list(stop_ids)
    require(len(ids) == 2 and all(type(t) is int and t >= 0 for t in ids) and len(set(ids)) == 2,
            "expected two distinct Qwen stop IDs")
    settings = dict(do_sample=False, num_beams=1, raw_prompt=kind == "code", stop_token_ids=ids,
                    stop_strings=list(probe_data.STOP_STRINGS[kind]),
                    max_new_tokens=probe_data.MAX_NEW_TOKENS[kind], population_sha256=probe_data.RECORDS_SHA256)
    if kind == "math":
        settings.update(enable_thinking=False, instruction=PROMPT, template="tokenizer.apply_chat_template",
                        add_generation_prompt=True)
    return settings


def stop_map(tokenizer, ids):
    values = {}
    for symbol in ("<|im_end|>", "<|endoftext|>"):
        token = tokenizer.convert_tokens_to_ids(symbol)
        require(type(token) is int and tokenizer.encode(symbol, add_special_tokens=False) == [token],
                "unexpected Qwen stop ID")
        values[symbol] = token
    require(set(ids) == set(values.values()) and tokenizer.eos_token_id == values["<|im_end|>"],
            "tokenizer and generation stop IDs differ")
    return values


def math_text(problem):
    """Canonical rendering for independently checking templates and grading hashes."""
    return "<|im_start|>user\n" + PROMPT + problem + "<|im_end|>\n" + END


def render_math(tokenizer, questions, stop_tokens):
    result = []
    for q in questions:
        messages = [{"role": "user", "content": PROMPT + q["problem"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        require(text == math_text(q["problem"]), "unexpected chat template or thinking mode")
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(ids.count(stop_tokens["<|im_end|>"]) == 1 and stop_tokens["<|endoftext|>"] not in ids,
                "unexpected special tokens in prompt")
        result.append(dict(id=q["id"], prompt_sha256=q["prompt_sha256"],
                           rendered_prompt_sha256=sha_text(text), input_ids_sha256=hash_value(ids),
                           ids=ids))
    return result


def render_code(tokenizer, probes):
    result = []
    for p in probes:
        if p["kind"] != "code":
            continue
        ids = tokenizer.encode(p["question"], add_special_tokens=True)
        require(sha_text(p["question"]) == p["prompt_sha256"], "changed HumanEval prompt")
        result.append(dict(id=p["id"], prompt_sha256=p["prompt_sha256"],
                           rendered_prompt_sha256=p["prompt_sha256"], input_ids_sha256=hash_value(ids), ids=ids))
    require(len(result) == probe_data.COUNTS["code"], "wrong code population")
    return result


def render(tokenizer, probes, kind, stop_ids):
    settings = protocol(kind, stop_ids)
    stops = stop_map(tokenizer, settings["stop_token_ids"])
    items = (render_math(tokenizer, math_items(probes), stops) if kind == "math"
             else render_code(tokenizer, probes))
    require(len({item["id"] for item in items}) == probe_data.COUNTS[kind], "duplicate question ID")
    return items


def pilot_diagnostics(rows):
    """Measure format on the first eight MATH responses, independent of accuracy."""
    from ..qwen8b.evaluation._math import extract_final_answer
    require(len(rows) == PILOT_SIZE, "incomplete math pilot")
    terminal = sum(extract_final_answer(r["completion"])[1] in ("terminal_box", "terminal_answer_line")
                   for r in rows)
    truncated = sum(r["truncated"] for r in rows)
    # A labelled final line may satisfy the format threshold without a box.
    missing_boxed = sum(not re.search(r"\\boxed\s*\{", r["completion"]) for r in rows)
    min_terminal, max_truncated = 6, 2
    return dict(n=len(rows), terminal_count=terminal, bad_count=len(rows) - terminal,
                truncated_count=truncated, missing_boxed_count=missing_boxed,
                min_terminal=min_terminal, max_truncated=max_truncated,
                passed=terminal >= min_terminal and truncated <= max_truncated)


def check_pilot(rows):
    """Require a valid format pilot where the generation protocol calls for one."""
    require(pilot_diagnostics(rows)["passed"],
            "math pilot has too many missing terminal answers or length stops")


def score(rows_by_stage, data, kind, output, *, stop_ids, job_sha256, runtime=None, validation=None):
    """Grade verified records from a fixed-snapshot job, without a model or tokenizer.

    The caller verifies its own immutable journal and supplies the bound job hash.
    Check raw and rendered prompt identities again, enforce matching tokenization
    and record the exact rows used to calculate both endpoint metrics.
    """
    from . import grading

    output, data = Path(output), Path(data)
    if output.exists():
        raise FileExistsError(output)
    settings = protocol(kind, stop_ids)
    require(isinstance(job_sha256, str) and re.fullmatch("[0-9a-f]{64}", job_sha256), "invalid source job digest")
    require(set(rows_by_stage) == {0, 7} and all(type(i) is int for i in rows_by_stage),
            "expected paired F0 and F7")
    probes = probe_data.load_probes(data / probe_data.PROBE_FOLDER)
    selected, keys = grading.population(data, probes, kind)
    rendered = ({p["id"]: sha_text(math_text(p["problem"])) for p in math_items(selected)}
                if kind == "math" else {p["id"]: p["prompt_sha256"] for p in selected})
    ids = {r["task_id"]: r["input_ids_sha256"] for r in rows_by_stage[0]}
    require(ids.keys() == rendered.keys() and all(re.fullmatch("[0-9a-f]{64}", v) for v in ids.values()),
            "wrong input ID bindings")
    job = dict(rendered_prompt_sha256=rendered, input_ids_sha256=ids, generation={kind: settings})
    endpoints = {}
    for stage in (0, 7):
        rows = rows_by_stage[stage]
        require(len(rows) == len(selected), "partial or extra rows")
        for row, probe in zip(rows, selected):
            grading.validate_row(row, probe, job)
        endpoints[stage] = rows, hash_value(rows)
    grading.check_lengths(endpoints)
    report = dict(job_sha256=job_sha256, protocol="fixed_snapshot_evaluation", generation=job["generation"],
                  status="completed", scorer={}, results={}, endpoints={})
    if kind == "math":
        report["math_pilot"] = {f"F{s}": pilot_diagnostics(rows_by_stage[s][:PILOT_SIZE]) for s in (0, 7)}
    return grading.publish(output, {kind: (keys, endpoints)}, report, runtime=runtime, validation=validation,
                           source_field="source_rows_sha256")

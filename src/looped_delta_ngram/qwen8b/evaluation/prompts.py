"""The two locked 8B generation protocols. Prompt rendering never uses answer keys."""
import hashlib

from . import probe_data
from .journal import require, hash_value

PROMPT = ("Solve this mathematics problem. Give a concise solution showing only the essential "
          "steps in at most five short lines. On the last line, put only your final answer "
          "in \\boxed{...}. End your response immediately after the box.\n\n")
STOP = {"<|endoftext|>": 151643, "<|im_end|>": 151645}
BUDGET = 1024
MATH_PROMPTS_SHA256 = "1f7804f94cfef47ba426ba797406407ebae2975fcd8c23e07e7bdc02e9aa4204"
MATH_PROTOCOL = dict(do_sample=False, num_beams=1, raw_prompt=False, enable_thinking=False,
                stop_token_ids=list(STOP.values()), stop_strings=[], max_new_tokens=BUDGET,
                population_sha256=probe_data.RECORDS_SHA256, instruction=PROMPT,
                template="Qwen3.apply_chat_template", add_generation_prompt=True)
END = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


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
        require(problem.strip() and prefix + problem + suffix == source, "unexpected raw question")
        questions.append(dict(id=p["id"], problem=problem, prompt_sha256=p["prompt_sha256"]))
    require(len(questions) == 128, "wrong math population")
    return questions


def render_math(tokenizer, questions):
    for symbol, tok in STOP.items():
        require(tokenizer.encode(symbol, add_special_tokens=False) == [tok]
                and tokenizer.convert_tokens_to_ids(symbol) == tok, "unexpected Qwen stop ID")
    require(tokenizer.eos_token_id == STOP["<|im_end|>"], "unexpected Qwen EOS")
    result = []
    for q in questions:
        content = PROMPT + q["problem"]
        messages = [{"role": "user", "content": content}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        require(text == "<|im_start|>user\n" + content + "<|im_end|>\n" + END,
                "unexpected chat template or thinking mode")
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(ids.count(STOP["<|im_end|>"]) == 1 and STOP["<|endoftext|>"] not in ids,
                "unexpected special tokens in prompt")
        result.append(dict(id=q["id"], prompt_sha256=q["prompt_sha256"],
                           rendered_prompt_sha256=sha_text(text), input_ids_sha256=hash_value(ids),
                           ids=ids))
    require(hash_value(result) == MATH_PROMPTS_SHA256, "changed math population, tokenizer or template")
    return result


def check_pilot(rows):
    """Use the first batch as a format check, with no grading or per-question retries."""
    from ._math import extract_final_answer
    terminal = sum(extract_final_answer(r["completion"])[1] in ("terminal_box", "terminal_answer_line")
                   for r in rows)
    require(len(rows) == 8 and sum(r["truncated"] for r in rows) <= 2 and terminal >= 6,
            "math pilot has too many missing terminal answers or length stops")


CODE_PROTOCOL = dict(do_sample=False, num_beams=1, raw_prompt=True,
                     stop_token_ids=list(STOP.values()), stop_strings=list(probe_data.STOP_STRINGS["code"]),
                     max_new_tokens=probe_data.MAX_NEW_TOKENS["code"], population_sha256=probe_data.RECORDS_SHA256)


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

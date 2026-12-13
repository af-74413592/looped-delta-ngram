"""Qwen3-8B bindings for the shared MATH and HumanEval protocols."""
from ...evaluation import endpoints
from ...evaluation.endpoints import END, PROMPT, check_pilot, math_items, render_code, sha_text
from .journal import hash_value, require

STOP = {"<|endoftext|>": 151643, "<|im_end|>": 151645}
BUDGET = 1024
MATH_PROMPTS_SHA256 = "1f7804f94cfef47ba426ba797406407ebae2975fcd8c23e07e7bdc02e9aa4204"
MATH_PROTOCOL = endpoints.protocol("math", STOP.values())
# Existing 8B receipts identify this template by its original name.
MATH_PROTOCOL["template"] = "Qwen3.apply_chat_template"
CODE_PROTOCOL = endpoints.protocol("code", STOP.values())


def render_math(tokenizer, questions):
    stops = endpoints.stop_map(tokenizer, STOP.values())
    require(stops == STOP, "unexpected Qwen stop ID")
    result = endpoints.render_math(tokenizer, questions, stops)
    require(hash_value(result) == MATH_PROMPTS_SHA256, "changed math population, tokenizer or template")
    return result

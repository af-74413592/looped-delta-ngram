"""Independent question/Recall/source formatting and full-token supervision."""
from __future__ import annotations

import re

ENCODING_PREFIX = "<|im_start|>user\n"
RECALL_INSTRUCTION = (
    "Answer the question. When useful, first restate the relevant stored facts "
    "under Recall: on its own line, then give the answer. Otherwise answer "
    "directly. Finish with one Answer: line containing only the short answer. "
    "For a question about private facts that are not available, answer unknown. "
    "Do not add other text.\n\nQuestion: "
)
DIRECT_INSTRUCTION = (
    "Answer the question with only the short answer. For a question about "
    "private facts that are not available, answer unknown. Do not add other "
    "text.\n\nQuestion: "
)
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def validate_arm(arm):
    """R emits Recall/Answer text; X emits only the canonical short answer."""
    if arm not in ("R", "X"):
        raise ValueError("readout arm must be R or X")
    return arm


_arm = validate_arm


def canonical_source_text(text: str) -> str:
    """Ensure an ASCII space before each nonblank line's first visible word.

    Retain existing indentation and CR/LF boundaries; this is idempotent.
    """
    if not isinstance(text, str):
        raise TypeError("source must be a string")
    parts = re.split(r"(\r\n|\r|\n)", text)
    for index in range(0, len(parts), 2):
        line = parts[index]
        boundary = len(line) - len(line.lstrip(" \t"))
        if boundary != len(line) and (boundary == 0 or line[boundary - 1] != " "):
            parts[index] = line[:boundary] + " " + line[boundary:]
    return "".join(parts)


def canonical_numeric_answer(answer: str) -> str:
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    answer = answer.strip()
    return answer[:-1] if answer.endswith(".") and _NUMBER.fullmatch(answer[:-1]) else answer


def tokenize_source_blocks(tokenizer, blocks, *, max_block_tokens=128) -> list[list[int]]:
    if type(max_block_tokens) is not int or not 1 <= max_block_tokens <= 128:
        raise ValueError("source chunk size must lie in 1..128")
    result = []
    for block in blocks:
        ids = list(tokenizer.encode(canonical_source_text(block), add_special_tokens=False))
        result.extend(ids[start:start + max_block_tokens] for start in range(0, len(ids), max_block_tokens))
    return result


def question_prompt(tokenizer, question: str, *, arm="R") -> str:
    _arm(arm)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty public text")
    instruction = RECALL_INSTRUCTION if arm == "R" else DIRECT_INSTRUCTION
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def target_text(question: dict, *, arm="R") -> str:
    _arm(arm)
    if type(question.get("needs_recall")) is not bool:
        raise ValueError("training records require boolean needs_recall")
    answer = question.get("answer")
    if not isinstance(answer, str) or not answer.strip() or "\n" in answer or "\r" in answer:
        raise ValueError("answer must be nonempty single-line text")
    answer = canonical_numeric_answer(answer)
    if question["needs_recall"]:
        recall = question.get("recall")
        if not isinstance(recall, list) or not recall or any(not isinstance(s, str) or not s.strip() for s in recall):
            raise ValueError("Recall supervision requires nonempty supporting facts")
        if arm == "R":
            return "Recall:\n" + "\n".join(canonical_source_text(s) for s in recall) + "\nAnswer: " + answer
    return "Answer: " + answer if arm == "R" else answer


def encode_target(tokenizer, prompt_text: str, continuation: str, *, arm="R", eos_token_id=None) -> dict:
    """Joint tokenization; all continuation tokens and explicit EOS are targets.

    Reject boundary merges rather than silently supervising part of a prompt.
    The caller computes next-token CE starting at prompt length minus one.
    """
    _arm(arm)
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("prompt must be nonempty")
    if not isinstance(continuation, str) or not continuation.strip():
        raise ValueError("continuation must be nonempty")
    if arm == "R" and not continuation.startswith(("Recall:\n", "Answer: ")):
        raise ValueError("R continuation must start with Recall or Answer")
    if arm == "X" and ("\n" in continuation or "\r" in continuation):
        raise ValueError("X continuation must be single-line")
    prompt = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    full = tokenizer(prompt_text + continuation, add_special_tokens=False, return_offsets_mapping=True)
    prefix, ids = list(prompt["input_ids"]), list(full["input_ids"])
    prefix_offsets = [tuple(pair) for pair in prompt["offset_mapping"]]
    offsets = [tuple(pair) for pair in full["offset_mapping"]]
    cut, boundary = len(prefix), len(prompt_text)
    if not cut or ids[:cut] != prefix or offsets[:cut] != prefix_offsets:
        raise ValueError("continuation changed prompt tokenization")
    if len(ids) != len(offsets) or len(ids) <= cut:
        raise ValueError("target tokenization is empty or malformed")
    if offsets[cut][0] != boundary or any(left < boundary or right <= left for left, right in offsets[cut:]):
        raise ValueError("target token crosses the prompt boundary")
    eos = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError("an explicit valid EOS id is required")
    targets = ids[cut:] + [eos]
    return {"schema": "bucket_delta_full_token_target_v1", "arm": arm,
            "prompt_ids": prefix, "target_ids": targets, "all_ids": prefix + targets,
            "target_offsets": [[left - boundary, right - boundary] for left, right in offsets[cut:]],
            "first_token_id": targets[0], "first_token_indices": [0],
            "loss_mask": [1] * len(targets), "loss_denominator": len(targets)}

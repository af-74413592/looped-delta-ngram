"""Question-only R/X readout contracts for the V6 paired experiment.

R preserves V5's instruction and targets byte for byte. X emits the answer
alone. Both arms supervise every target token, including the first and EOS.
An ``action_indices`` compatibility alias describes the first-token diagnostic;
it is not a loss mask, and X's first token can contain answer content.
"""
from __future__ import annotations

from v5_curriculum_contract import NEUTRAL_INSTRUCTION, target_text as v5_target_text


ARMS = ("R", "X")
CONTRACT_SCHEMA = "v6_paired_readout_full_token_ce_v1"
BARE_INSTRUCTION = (
    "Answer the question with only the short answer. For a question about "
    "private facts that are not available, answer unknown. Do not add other "
    "text.\n\nQuestion: "
)


def validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError("V6 readout arm must be R or X")
    return arm


def instruction(arm: str) -> str:
    return NEUTRAL_INSTRUCTION if validate_arm(arm) == "R" else BARE_INSTRUCTION


def question_prompt(tokenizer, question: str, *, arm: str) -> str:
    """Only the public question and the arm's fixed instruction enter input."""
    validate_arm(arm)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("inference requires a nonempty question string")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction(arm) + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def target_text(question: dict, *, arm: str) -> str:
    """Validate the unchanged V5 record, then select its R or bare-X target."""
    validate_arm(arm)
    recall_target = v5_target_text(question)
    return recall_target if arm == "R" else question["answer"]


def encode_target(tokenizer, prompt_text: str, continuation: str, *, arm: str,
                  eos_token_id: int | None = None) -> dict:
    """Joint tokenize without changing any prompt token; supervise all targets.

    Target offsets and diagnostic groups exclude the explicitly appended EOS.
    EOS is nevertheless included in the target IDs, denominator and loss mask.
    Unlike V5's ablation guard, this function does not prohibit the first token
    from containing answer text, which is the intended X output.
    """
    validate_arm(arm)
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("prompt text must be nonempty")
    if not isinstance(continuation, str) or not continuation.strip():
        raise ValueError("target text must be nonempty")
    if arm == "R":
        if continuation.startswith("Recall:\n"):
            prefix = "Recall:\n"
        elif continuation.startswith("Answer: "):
            prefix = "Answer: "
        else:
            raise ValueError("R target must begin with Recall or Answer text")
    else:
        prefix = ""
        if "\n" in continuation or "\r" in continuation:
            raise ValueError("X target must be single-line answer text")

    prompt = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    full = tokenizer(prompt_text + continuation, add_special_tokens=False,
                     return_offsets_mapping=True)
    prompt_ids, ids = list(prompt["input_ids"]), list(full["input_ids"])
    prompt_offsets = [tuple(pair) for pair in prompt["offset_mapping"]]
    offsets = [tuple(pair) for pair in full["offset_mapping"]]
    cut, boundary = len(prompt_ids), len(prompt_text)
    if not cut or ids[:cut] != prompt_ids or offsets[:cut] != prompt_offsets:
        raise ValueError("continuation changed question tokenization")
    if len(ids) != len(offsets) or len(ids) <= cut:
        raise ValueError("target tokenization is empty or offsets are missing")
    for left, right in offsets[cut:]:
        if left < boundary or right <= left:
            raise ValueError("target token crosses the input boundary")
    first_left, first_right = offsets[cut]
    if first_left != boundary:
        raise ValueError("first target token misses the target boundary")

    eos = eos_token_id if eos_token_id is not None else tokenizer.eos_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError("a valid explicit EOS token is required")
    targets = ids[cut:] + [eos]
    prefix_end = boundary + len(prefix)
    suffix = [i for i, (left, right) in enumerate(offsets[cut:])
              if i > 0 and left < prefix_end and right <= prefix_end]
    newline = [i for i, (left, right) in enumerate(offsets[cut:])
               if prefix == "Recall:\n" and left <= prefix_end - 1 < right]
    return {
        "schema": CONTRACT_SCHEMA, "arm": arm,
        "prompt_ids": prompt_ids, "target_ids": targets, "all_ids": prompt_ids + targets,
        "first_token_indices": [0], "action_indices": [0], "action_token_count": 1,
        "action_text": continuation[:first_right - boundary],
        "first_token_id": targets[0],
        "first_token_text": tokenizer.decode([targets[0]], skip_special_tokens=False),
        "first_token_is_action_choice": arm == "R",
        "format_prefix": prefix, "format_suffix_indices": suffix,
        "recall_newline_indices": newline,
        "target_offsets": [[left - boundary, right - boundary] for left, right in offsets[cut:]],
        "supervised_indices": list(range(len(targets))), "loss_mask": [1] * len(targets),
        "loss_denominator": len(targets), "all_target_tokens_supervised": True,
    }

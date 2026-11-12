"""Shared question-only prompt and ordinary text targets for formal training.

There is no external action selector. Recall/Answer markers belong to the
ordinary LM continuation. Gold labels are accepted only by target_text(),
never by question_prompt().
"""
from __future__ import annotations

NEUTRAL_INSTRUCTION = (
    "Answer the question. When useful, first restate the relevant stored facts "
    "under Recall: on its own line, then give the answer. Otherwise answer "
    "directly. Finish with one Answer: line containing only the short answer. "
    "For a question about private facts that are not available, answer unknown. "
    "Do not add other text.\n\nQuestion: "
)
ARMS = ("format_supervised", "no_action_loss")
CONTRACT_SCHEMA = "v5_question_only_first_token_ce_v2"


def question_prompt(tokenizer, question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("inference requires a nonempty question string")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": NEUTRAL_INSTRUCTION + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def target_text(question: dict, arm: str | None = None,
                adaptive_stage: bool | None = None) -> str:
    """Both arms use the same target; stage/arm cannot change its content."""
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown formal training arm")
    if type(question.get("needs_recall")) is not bool:
        raise ValueError("training question requires a boolean format label")
    answer = question.get("answer")
    if not isinstance(answer, str) or not answer.strip() or "\n" in answer or "\r" in answer:
        raise ValueError("answer must be nonempty single-line text")
    if question["needs_recall"]:
        facts = question.get("recall")
        if (not isinstance(facts, list) or not facts
                or any(not isinstance(s, str) or not s.strip() for s in facts)):
            raise ValueError("a Recall target requires supporting text")
        return "Recall:\n" + "\n".join(facts) + "\nAnswer: " + answer
    return "Answer: " + answer


def encode_target(tokenizer, prompt_text: str, continuation: str,
                  *, eos_token_id: int | None = None) -> dict:
    """Joint tokenization with exactly the first target token ablated.

    The first token must be wholly inside Recall/Answer and its separator.
    Every later token, including marker suffix, whitespace, body and EOS,
    remains supervised. Prefix/newline spans are diagnostics, not masks.
    """
    if continuation.startswith("Recall:\n"):
        marker, prefix = "Recall:", "Recall:\n"
    elif continuation.startswith("Answer: "):
        marker, prefix = "Answer:", "Answer: "
    else:
        raise ValueError("target must begin with Recall or Answer text")
    prompt = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    full = tokenizer(prompt_text + continuation, add_special_tokens=False,
                     return_offsets_mapping=True)
    prompt_ids, ids = list(prompt["input_ids"]), list(full["input_ids"])
    offsets = [tuple(pair) for pair in full["offset_mapping"]]
    prompt_offsets = [tuple(pair) for pair in prompt["offset_mapping"]]
    cut, boundary = len(prompt_ids), len(prompt_text)
    if not cut or ids[:cut] != prompt_ids or offsets[:cut] != prompt_offsets:
        raise ValueError("continuation changed question tokenization")
    if len(ids) != len(offsets) or len(ids) <= cut:
        raise ValueError("target tokenization is empty or offsets are missing")
    prefix_end = boundary + len(prefix)
    for left, right in offsets[cut:]:
        if left < boundary or right <= left:
            raise ValueError("target token crosses the input boundary")
    first_left, first_right = offsets[cut]
    if first_left != boundary or first_right > prefix_end:
        raise ValueError("first action token contains answer content or misses the marker boundary")
    action = [0]
    suffix = [i for i, (left, right) in enumerate(offsets[cut:])
              if i > 0 and left < prefix_end and right <= prefix_end]
    newline = [i for i, (left, right) in enumerate(offsets[cut:])
               if continuation.startswith("Recall:\n") and left <= prefix_end-1 < right]
    eos = eos_token_id if eos_token_id is not None else tokenizer.eos_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError("a valid explicit EOS token is required")
    targets = ids[cut:] + [eos]
    return {
        "schema": CONTRACT_SCHEMA,
        "prompt_ids": prompt_ids,
        "target_ids": targets,
        "all_ids": prompt_ids + targets,
        "action_indices": action,
        "action_token_count": len(action),
        "action_text": continuation[:first_right-boundary],
        "first_token_id": targets[0],
        "first_token_text": tokenizer.decode([targets[0]], skip_special_tokens=False),
        "format_prefix": prefix,
        "format_suffix_indices": suffix,
        "recall_newline_indices": newline,
        "target_offsets": [[left-boundary, right-boundary] for left, right in offsets[cut:]],
        "loss_denominator": len(targets),
    }

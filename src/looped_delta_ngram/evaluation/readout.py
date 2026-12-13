"""Public R prompts and separately encoded reference spans."""
from ..common.text import RECALL_INSTRUCTION, question_prompt, encode_target
from .endpoints import END, sha_text
from .journal import hash_value, require

CONDITIONS = ("self", "empty", "donor")


def render_r(tok, qid, question, stop_ids, *, trim_content=False):
    prompt = question_prompt(tok, question, arm="R")
    # The native 3.8 template trims the user turn. Always pass the original
    # question through question_prompt and hash the unmodified source string.
    content = RECALL_INSTRUCTION + question
    expected = content.strip() if trim_content else content
    require(prompt == "<|im_start|>user\n" + expected + "<|im_end|>\n" + END,
            "unexpected R chat template")
    ids = tok.encode(prompt, add_special_tokens=False)
    require(ids.count(tok.eos_token_id) == 1 and not (set(stop_ids) - {tok.eos_token_id}).intersection(ids),
            "unexpected stop token inside the question")
    return dict(id=qid, ids=ids, prompt_sha256=sha_text(question), rendered_prompt_sha256=sha_text(prompt),
                input_ids_sha256=hash_value(ids))


def target(tok, question, ref, prompt_ids):
    text = question_prompt(tok, question, arm="R")
    prefix = "Answer: "
    data = encode_target(tok, text, prefix + ref, arm="R")
    ids = data["target_ids"][:-1]
    start = next(i for i, (left, right) in enumerate(data["target_offsets"]) if right > len(prefix))
    require(data["prompt_ids"] == prompt_ids and data["target_ids"][-1] == tok.eos_token_id
            and 0 < start < len(ids), "wrong R answer span")
    return ids, start


def source_world(conv, tag):
    return {"self": conv["id"], "empty": None, "donor": conv["donor_id"]}[tag]

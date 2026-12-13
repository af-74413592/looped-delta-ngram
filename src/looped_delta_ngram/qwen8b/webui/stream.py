"""Read-only, request-local decoding with the two native 8B KV-cache paths."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math

import torch

from ...common.text import question_prompt


DEFAULT_MAX_CONTEXT_TOKENS = 4096


@dataclass(frozen=True)
class StreamEvent:
    """Cumulative output and reads. EOS ends the stream without entering token_ids."""

    text: str
    delta: str
    token_ids: tuple[int, ...]
    prompt_hits: int
    generated_hits: int
    fragments: tuple[str, ...]
    finished: bool
    truncated: bool


def _prompt(tokenizer, message, history, mode):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("请输入非空消息。")
    if mode == "qa_r":
        # Exactly the evaluation prompt. Even a populated transcript is ignored.
        return question_prompt(tokenizer, message, arm="R")
    if mode != "free_chat":
        raise ValueError("对话模式必须是 qa_r 或 free_chat。")
    messages = []
    for turn in history:
        if (not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant")
                or not isinstance(turn.get("content"), str)):
            raise ValueError("历史消息应包含用户或助手角色和文本内容。")
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _sample(logits, temperature, top_p):
    if temperature == 0:
        return int(logits.argmax())
    scores = logits.float()
    scores = (scores - scores.max()) / max(temperature, torch.finfo(scores.dtype).tiny)
    if top_p == 1:
        return int(torch.multinomial(scores.softmax(-1), 1))
    values, indices = scores.sort(descending=True)
    probabilities = values.softmax(-1)
    # Keep the first token crossing the threshold, even for tiny top_p.
    probabilities[1:].masked_fill_(probabilities.cumsum(-1)[:-1] >= top_p, 0)
    return int(indices[torch.multinomial(probabilities, 1)])


@torch.no_grad()
def _read(chain, state, ids, *, start=0, cache=None, pool_state=None):
    """Prefill or consume one token. Return only the last hidden position and read orders."""
    runner = chain.runner
    current = ids[start:]
    if chain.method == "mean_slot":
        # The longest Mean-Slot address spans three tokens. Never re-normalize
        # the full chat history for a single cached position.
        offset = max(0, start - 2)
        context = ids[offset:]
        residual = runner.native(state, context, start=start - offset)
        hidden, cache = runner.pilot.run_base(
            runner.pilot.embeddings(current), cache, residual=residual)
        orders = [item["order"] for item in runner.trace(state, context, start=start - offset)]
        return hidden[-1], cache, None, orders

    output, read = runner._forward(state, current, all_ids=ids, cache=cache,
                                   pool_state=pool_state, use_cache=True)
    orders = [0 if row is None else runner.memory.config.orders[row[0]] for row in read.rows]
    return output.hidden[-1:], output.cache, read.pool_state, orders


def _record_hits(tokenizer, ids, orders, fragments):
    """Count matched positions, showing bounded, recent n-grams in their original spelling."""
    hits = 0
    for end, order in enumerate(orders, start=len(ids) - len(orders) + 1):
        if not order:
            continue
        hits += 1
        piece = tokenizer.decode(ids[end - order:end], skip_special_tokens=True).strip()
        if piece and "\ufffd" not in piece and piece not in fragments:
            fragments.append(piece)
            if len(fragments) > 12:
                fragments.pop(0)
    return hits


def generate_stream(chain, state, message: str, *, history: Sequence[dict[str, str]] = (),
                    mode: str = "qa_r", temperature: float = 0.0, top_p: float = 0.9,
                    max_new_tokens: int = 256,
                    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS) -> Iterator[StreamEvent]:
    """Yield one event per sampled token, including a final event on immediate EOS.

    The caller serializes access to the shared backbone. Only free_chat uses history,
    which excludes the current message. No cache or memory write survives a request.
    """
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("最大生成 token 数必须为正整数。")
    if type(max_context_tokens) is not int or max_context_tokens < 1:
        raise ValueError("上下文 token 上限必须为正整数。")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("温度必须是非负有限数。")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError("top_p 必须大于 0 且不超过 1。")
    if chain.method not in ("mean_slot", "bucket_delta") or chain.arm != "R":
        raise ValueError("交互模式需要 Mean-Slot 或 Bucket-Delta 的 R 臂模型。")

    mean_slot = chain.method == "mean_slot"
    backbone = chain.runner.pilot if mean_slot else chain.runner.backbone
    tokenizer = backbone.tokenizer
    ids = list(backbone.ids(_prompt(tokenizer, message, history, mode)))
    limit = min(max_context_tokens, backbone.base.config.max_position_embeddings)
    if not ids or len(ids) + max_new_tokens > limit:
        raise ValueError(
            f"含模板的输入为 {len(ids)} 个 token，预留输出 {max_new_tokens} 个，"
            f"总上限为 {limit} 个。请清空对话、缩短输入或调低最大生成长度。")

    hidden, cache, pool_state, orders = _read(chain, state, ids)
    fragments = []
    prompt_hits = _record_hits(tokenizer, ids, orders, fragments)
    generated_hits = 0
    output = []
    text = ""
    for step in range(max_new_tokens):
        # Never suspend a generator inside no_grad. UI callbacks may resume on
        # another thread, and the consumer must retain its own grad mode.
        with torch.no_grad():
            logits = backbone.logit(hidden) if mean_slot else backbone.logits(hidden)[0]
            token = _sample(logits, temperature, top_p)
        eos = token == backbone.eos
        truncated = not eos and step + 1 == max_new_tokens
        finished = eos or truncated
        if not eos:
            output.append(token)
            ids.append(token)
            # Mean-Slot reads the last token even on length cutoff. Bucket-Delta
            # only reads generated tokens used to predict another token.
            if mean_slot or not truncated:
                hidden, cache, pool_state, orders = _read(
                    chain, state, ids, start=len(ids) - 1, cache=cache, pool_state=pool_state)
                generated_hits += _record_hits(tokenizer, ids, orders, fragments)

        # A byte-level token can end mid-character. Delay its incomplete suffix
        # until the next token and flush native decode verbatim on completion.
        decoded = tokenizer.decode(output, skip_special_tokens=True)
        if not finished:
            decoded = decoded.rstrip("\ufffd")
        delta, text = decoded[len(text):], decoded
        yield StreamEvent(text, delta, tuple(output), prompt_hits, generated_hits,
                          tuple(fragments), finished, truncated)
        if finished:
            return

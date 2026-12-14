"""Single-device interactive inference. Sessions own CPU state, never models or KV caches."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from threading import Lock
from typing import Iterator

import torch

from .memory import check_capacity, load_memory, save_memory
from .stream import StreamEvent, generate_stream

# Shared by all callbacks, including model switches. Gradio can resume a sync
# generator on a different thread, so this must not be a thread-owned RLock.
_DEVICE_LOCK = Lock()
POLICIES = ("off", "user_only", "user_and_assistant")
MAX_MESSAGE = 8192
MAX_DOCUMENT = 32768
MAX_NEW_TOKENS = 1024
MAX_BLOCKS = 32


@dataclass(frozen=True)
class Session:
    method: str
    memory: object
    blocks: int = 0
    history: tuple[dict[str, str], ...] = ()
    prompt_hits: int = 0
    generated_hits: int = 0
    fragments: tuple[str, ...] = ()
    notice: str = ""
    example: str = ""
    written: tuple[str, ...] = ()

    @property
    def rows(self):
        return self.memory.delta if self.method == "mean_slot" else self.memory.rows

    @cached_property
    def orders(self):
        counts = Counter(order + 1 for order, _ in self.rows)
        return tuple(counts[n] for n in (1, 2, 3))

    def clear_chat(self):
        return replace(self, history=(), fragments=(), prompt_hits=0, generated_hits=0,
                       example="", notice="上下文已清空，记忆仍在。")


def _snippet(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit - 1] + "…"


def _column(values, device):
    # One transfer per tensor field, instead of one sync for every scalar/row.
    return torch.stack(values).detach().to(device).unbind(0)


def _move(method, state, device):
    """Build a request-local view. Both native writers return functional updates."""
    if method == "mean_slot":
        result = state.fork()
        if state.delta:
            for name in ("delta", "masks", "scores"):
                values = getattr(state, name)
                setattr(result, name, dict(zip(values, _column(list(values.values()), device))))
        return result
    if not state.rows:
        return state
    from ..evaluation.chain import BucketDeltaChain
    rows = list(state.rows.values())
    fields = {k: _column([getattr(r, k) for r in rows], device) for k in BucketDeltaChain._TENSORS}
    return replace(state, rows={
        key: replace(row, **{name: col[i] for name, col in fields.items()})
        for i, (key, row) in enumerate(state.rows.items())
    })


@contextmanager
def _exclusive(chain):
    with _DEVICE_LOCK:
        try:
            yield
        finally:
            # The training runners keep source features and diagnostic buffers.
            # No session content may remain on the shared runner between users.
            runner = chain.runner
            if chain.method == "mean_slot":
                runner.sources.clear()
                runner.last_attention = None
                runner.attention_capture.abort()
                chain.pruned_rows = 0
            else:
                runner.reset_write_metrics()


class MemoryService:
    def __init__(self, chains, *, max_rows=50000, max_file_mb=128):
        if not chains or any(k != c.method or c.arm != "R" for k, c in chains.items()):
            raise ValueError("请加载 R 臂模型。")
        if not all(type(n) is int and n > 0 for n in (max_rows, max_file_mb)):
            raise ValueError("文件与行数上限必须为正整数。")
        self.chains = chains
        self.limits = dict(max_rows=max_rows, max_file_mb=max_file_mb)

    def new(self, method):
        if method not in self.chains:
            raise ValueError("当前服务未加载此方法。")
        return Session(method, self.chains[method].empty())

    def reset(self, session):
        # Dropping the chat too prevents an apparent recall from stale messages.
        return replace(self.new(session.method), notice="已重置当前方法的记忆和对话。")

    def restore(self, method, path):
        with _DEVICE_LOCK:
            state, blocks = load_memory(self.chains[method], path, **self.limits)
        return Session(method, state, blocks, notice="已恢复记忆，开始新对话。")

    def export(self, session, path):
        with _DEVICE_LOCK:
            return save_memory(self.chains[session.method], session.memory, path,
                               write_blocks=session.blocks, **self.limits)

    def _write(self, chain, session, state, texts):
        # Validate the entire turn before the first expensive source forward.
        blocks = 0
        pending = []
        for text in texts:
            chunks = chain.source_chunks(text)
            blocks += len(chunks)
            if blocks > MAX_BLOCKS or any(len(chunk) > 128 for chunk in chunks):
                raise ValueError(f"每次最多写入 {MAX_BLOCKS} 块，每块 128 个 token。请分段提交。")
            if chunks:
                pending.append(text)
        for text in pending:
            state = chain.write(state, text)
        rows = state.delta if chain.method == "mean_slot" else state.rows
        check_capacity(chain, state, session.blocks + blocks, **self.limits)
        delta = len(rows) - len(session.rows)
        return replace(session, memory=_move(chain.method, state, "cpu"), blocks=session.blocks + blocks,
                       example="", notice=f"+{blocks} 块 · {delta:+,} 活跃行 · 共 {len(rows):,} 行")

    def feed(self, session, text):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_DOCUMENT:
            raise ValueError(f"请提供 1 到 {MAX_DOCUMENT} 个字符的非空资料。")
        chain = self.chains[session.method]
        with _exclusive(chain):
            result = self._write(chain, session, _move(chain.method, session.memory, chain.device), [text])
        return replace(result, written=(*session.written, _snippet(text))[-3:])

    def turn(self, session, message, *, policy="user_only", mode="qa_r",
             temperature=0.0, top_p=0.9, max_new_tokens=256) -> Iterator[tuple[StreamEvent, Session | None]]:
        """Only the terminal event publishes a new session. Cancellation never writes."""
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE:
            raise ValueError(f"请发送 1 到 {MAX_MESSAGE} 个字符的非空消息。")
        if policy not in POLICIES:
            raise ValueError("请选择有效的自动写入策略。")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"最多生成 {MAX_NEW_TOKENS} 个 token。")
        chain = self.chains[session.method]
        with _exclusive(chain):
            state = _move(chain.method, session.memory, chain.device)
            stream = generate_stream(chain, state, message, history=session.history, mode=mode,
                                     temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)
            with closing(stream):
                for event in stream:
                    if event.finished:
                        break
                    yield event, None
                else:
                    raise RuntimeError("解码未返回终止事件。")

            # Release KV before the source prefill. When explicitly requested,
            # store the complete reply (including Recall/Answer) as a second
            # source so no n-gram spans a user/assistant boundary.
            result = replace(session, notice="本轮只读")
            if policy != "off":
                texts = [message]
                if policy == "user_and_assistant" and event.text.strip():
                    texts.append(event.text)
                try:
                    result = self._write(chain, session, state, texts)
                except ValueError as exc:
                    # A capacity error must not discard an already decoded answer.
                    result = replace(session, notice=f"本轮未写入。{exc}")
            del state
        turns = (*session.history, {"role": "user", "content": message},
                 {"role": "assistant", "content": event.text})
        yield event, replace(result, example="", history=turns[-64:], prompt_hits=event.prompt_hits,
                             generated_hits=event.generated_hits, fragments=tuple(event.fragments))

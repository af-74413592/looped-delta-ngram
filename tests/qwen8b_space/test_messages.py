"""UI notifications can change language without replacing stored session text."""
import pytest

from looped_delta_ngram.qwen8b.webui.messages import localized
from looped_delta_ngram.qwen8b.webui.service import (
    MAX_BLOCKS, MAX_DOCUMENT, MAX_MESSAGE, MAX_NEW_TOKENS, MemoryService,
)


@pytest.mark.parametrize("source, expected", [
    ("+1 块 · +1 活跃行 · 共 1 行", "+1 block · +1 active row · 1 row total"),
    ("+2 块 · -1,230 活跃行 · 共 10,002 行", "+2 blocks · -1,230 active rows · 10,002 rows total"),
    ("+1 块 · +0 活跃行 · 共 0 行", "+1 block · +0 active rows · 0 rows total"),
    ("+1 块 · +24 活跃行 · 共 1,280 行 · 已达到生成上限",
     "+1 block · +24 active rows · 1,280 rows total · Output limit reached"),
    ("本轮只读 · 已达到生成上限", "Read-only turn · Output limit reached"),
    ("本轮未写入。记忆活跃行数超过限制。 · 已达到生成上限",
     "Memory was not updated this turn. The number of active memory rows exceeds the limit. · Output limit reached"),
    ("本轮未写入。Unknown error", "Memory was not updated this turn. Unknown error"),
    ("上下文已清空，记忆仍在。", "Chat cleared. Memory preserved."),
    ("", ""),
    ("Unknown diagnostic", "Unknown diagnostic"),
    ("示例中的中文", "示例中的中文"),
])
def test_notice(source, expected):
    assert localized(source, "en") == expected
    assert localized(source, "zh") == source


@pytest.mark.parametrize("source, details", [
    (f"本轮未写入。每次最多写入 {MAX_BLOCKS} 块，每块 128 个 token。请分段提交。",
     ["not updated", str(MAX_BLOCKS), "128 tokens"]),
    (f"请提供 1 到 {MAX_DOCUMENT} 个字符的非空资料。", ["notes", str(MAX_DOCUMENT)]),
    (f"请发送 1 到 {MAX_MESSAGE} 个字符的非空消息。", ["message", str(MAX_MESSAGE)]),
    (f"最多生成 {MAX_NEW_TOKENS} 个 token。", [str(MAX_NEW_TOKENS), "tokens"]),
    (f"最大生成 token 数必须是 1 到 {MAX_NEW_TOKENS} 之间的整数。", ["whole number", str(MAX_NEW_TOKENS)]),
    ("含模板的输入为 4012 个 token，预留输出 256 个，总上限为 4096 个。请清空对话、缩短输入或调低最大生成长度。",
     ["4012", "template", "256", "4096", "Clear the chat"]),
    ("记忆包 SHA-256 校验失败。", ["SHA-256"]),
    ("记忆张量含 NaN 或 Inf。", ["NaN", "Inf"]),
    ("记忆包的版本、方法、读出臂或检查点不匹配。", ["version", "method", "readout arm", "checkpoint"]),
    ("交互模式需要 Mean-Slot 或 Bucket-Delta 的 R 臂模型。", ["Mean-Slot", "Bucket-Delta", "R-arm"]),
    ("显存不足。请减少生成长度或缩短输入，已保留之前的记忆。", ["GPU", "unchanged"]),
])
def test_error_preserves_limits_and_context(source, details):
    message = localized(source, "en")
    assert message.isascii() and all(detail in message for detail in details)
    assert localized(source, "zh") == source


def test_live_service_notices(chain):
    service = MemoryService({chain.method: chain})
    empty = service.new(chain.method)
    fed = service.feed(empty, "Kira lives in Paris.")
    assert localized(fed.notice, "en").startswith("+1 block · +")
    assert localized(fed.clear_chat().notice, "en") == "Chat cleared. Memory preserved."
    limited = MemoryService({chain.method: chain}, max_rows=1)
    _, result = next(limited.turn(empty, "Kira lives in Paris.", max_new_tokens=1))
    assert "active memory rows" in localized(result.notice, "en")
    assert "未写入" in localized(result.notice, "zh")

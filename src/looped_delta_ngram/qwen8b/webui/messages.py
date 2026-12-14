"""Translate service notices and errors at display time, leaving chat content alone."""
import re


_EN = {
    "正在读取记忆…": "Reading memory…",
    "写入资料后，这里会显示记忆变化。": "Memory changes will appear here after you add notes.",
    "上下文已清空，记忆仍在。": "Chat cleared. Memory preserved.",
    "已重置当前方法的记忆和对话。": "Memory and chat reset for this method.",
    "已恢复记忆，开始新对话。": "Memory restored. A new chat has started.",
    "本轮只读": "Read-only turn",
    "已达到生成上限": "Output limit reached",
    "请加载 R 臂模型。": "Load an R-arm model.",
    "文件与行数上限必须为正整数。": "File size and row limits must be positive integers.",
    "当前服务未加载此方法。": "This method is not loaded.",
    "请选择有效的自动写入策略。": "Select a valid auto-write policy.",
    "解码未返回终止事件。": "Generation ended without a final response.",
    "显存不足。请减少生成长度或缩短输入，已保留之前的记忆。": (
        "The GPU ran out of memory. Shorten the input or lower the output limit. "
        "Your previous memory is unchanged."
    ),
    "请选择记忆包。": "Select a memory file.",
    "记忆包格式错误或内容损坏。": "The memory file has an invalid format or is corrupted.",
    "模型检查点标识无效。": "The model checkpoint ID is invalid.",
    "记忆活跃行数超过限制。": "The number of active memory rows exceeds the limit.",
    "记忆写入块数无效。": "The memory block count is invalid.",
    "记忆行数与写入块数不一致。": "The memory row count is inconsistent with the number of blocks written.",
    "记忆张量形状或类型不匹配。": "A memory tensor has the wrong shape or data type.",
    "记忆张量含 NaN 或 Inf。": "A memory tensor contains NaN or Inf.",
    "记忆行索引无效或重复。": "A memory row index is invalid or duplicated.",
    "记忆地址与键不匹配。": "A memory address does not match its key.",
    "记忆文件为空或超过大小限制。": "The memory file is empty or exceeds the size limit.",
    "本次写入将超出记忆包容量，原有记忆未变。请先导出再重置。": (
        "This write would exceed the memory file size limit. Your memory is unchanged. "
        "Export it before resetting."
    ),
    "请上传本演示导出的记忆包。": "Upload a memory file exported from this demo.",
    "记忆包的版本、方法、读出臂或检查点不匹配。": (
        "The memory file version, method, readout arm or checkpoint does not match."
    ),
    "记忆包 SHA-256 校验失败。": "The memory file failed its SHA-256 check.",
    "请选择有效的记忆文件。": "Select a valid memory file.",
    "记忆包数据无效。": "The memory file contains invalid data.",
    "无法读取记忆包，请确认文件完整且模型版本一致。": (
        "Unable to read the memory file. Check that the file is complete and the model version matches."
    ),
    "请输入非空消息。": "Enter a message.",
    "对话模式必须是 qa_r 或 free_chat。": "Select qa_r or free_chat as the chat mode.",
    "历史消息应包含用户或助手角色和文本内容。": (
        "Each chat history entry needs a user or assistant role and text content."
    ),
    "最大生成 token 数必须为正整数。": "The output token limit must be a positive integer.",
    "上下文 token 上限必须为正整数。": "The context token limit must be a positive integer.",
    "温度必须是非负有限数。": "Temperature must be a finite number greater than or equal to zero.",
    "top_p 必须大于 0 且不超过 1。": "top_p must be greater than 0 and at most 1.",
    "交互模式需要 Mean-Slot 或 Bucket-Delta 的 R 臂模型。": (
        "Interactive mode requires a Mean-Slot or Bucket-Delta R-arm model."
    ),
}


def _count(number: str, unit: str) -> str:
    return f"{number} {unit}" + ("" if number.lstrip("+-") == "1" else "s")


def _english(text: str) -> str:
    if text in _EN:
        return _EN[text]
    if match := re.fullmatch(r"(\+\d+) 块 · ([+-][\d,]+) 活跃行 · 共 ([\d,]+) 行", text):
        blocks, delta, total = match.groups()
        return f"{_count(blocks, 'block')} · {_count(delta, 'active row')} · {_count(total, 'row')} total"
    if match := re.fullmatch(r"每次最多写入 (\d+) 块，每块 (\d+) 个 token。请分段提交。", text):
        blocks, tokens = match.groups()
        return (f"Each write supports up to {_count(blocks, 'block')} of {_count(tokens, 'token')} each. "
                "Split the text into smaller parts.")
    if match := re.fullmatch(r"请提供 1 到 (\d+) 个字符的非空资料。", text):
        return f"Enter nonblank notes between 1 and {match[1]} characters long."
    if match := re.fullmatch(r"请发送 1 到 (\d+) 个字符的非空消息。", text):
        return f"Enter a nonblank message between 1 and {match[1]} characters long."
    if match := re.fullmatch(r"最多生成 (\d+) 个 token。", text):
        return f"The maximum output length is {_count(match[1], 'token')}."
    if match := re.fullmatch(r"最大生成 token 数必须是 1 到 (\d+) 之间的整数。", text):
        return f"Enter a whole number between 1 and {match[1]} for max new tokens."
    if match := re.fullmatch(
        r"含模板的输入为 (\d+) 个 token，预留输出 (\d+) 个，"
        r"总上限为 (\d+) 个。请清空对话、缩短输入或调低最大生成长度。", text
    ):
        prompt, output, limit = match.groups()
        return (f"The input uses {_count(prompt, 'token')} including the template, "
                f"with {_count(output, 'token')} reserved for output. The total limit is {_count(limit, 'token')}. "
                "Clear the chat, shorten the input or lower the output limit.")
    return text


def localized(text: str, lang: str) -> str:
    """Translate known UI messages only. The caller handles HTML escaping."""
    if lang != "en":
        return text
    prefix = "本轮未写入。"
    suffix = " · 已达到生成上限"
    reason = text.removeprefix(prefix).removesuffix(suffix)
    result = _english(reason)
    if text.startswith(prefix):
        result = "Memory was not updated this turn." + (f" {result}" if result else "")
    if text.endswith(suffix):
        result += " · " + _EN["已达到生成上限"]
    return result

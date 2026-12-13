"""Gradio adapter for the native, session-local memory service."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from html import escape
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

import gradio as gr
import torch

from .service import MAX_DOCUMENT, MAX_MESSAGE, MAX_NEW_TOKENS, MemoryService

NAMES = {"mean_slot": "Mean-Slot", "bucket_delta": "Bucket-Delta"}
EXAMPLES = {
    "人物位置": ("Lin Zhou lives in Oslo.", "Where does Lin Zhou live?"),
    "物品属性": ("Mira's suitcase is green.", "What color is Mira's suitcase?"),
}
HEADER = """
<header class="mast">
  <div class="identity">
    <svg aria-hidden="true" width="42" height="42" viewBox="0 0 42 42" fill="none">
      <rect width="42" height="42" rx="13" fill="#106953"/>
      <path d="M9 16 21 10l12 6-12 6z" fill="#D0F9CE"/>
      <path d="m9 21 12 6 12-6M9 26l12 6 12-6" stroke="#D0F9CE" stroke-width="2.2"
            stroke-linejoin="round" stroke-linecap="round"/>
    </svg>
    <div><h1>稀疏记忆实验室</h1><span>Looped Delta N-gram</span></div>
  </div>
  <div class="model-tag">Qwen3-8B <span>·</span> 原生推理</div>
</header>
"""
# Keep the download component mounted so the first success event receives the
# new file URL. The same button is also a fallback if auto-download is blocked.
DOWNLOAD = """
(file) => {
    if (!file?.url) return;
    const url = new URL(file.url, window.location.href);
    if (url.origin !== window.location.origin) return;
    const link = document.createElement('a');
    link.href = url.href;
    link.download = file.orig_name || 'memory.mem.pt';
    document.body.appendChild(link);
    link.click();
    link.remove();
}
"""


def panel(session, live=None):
    """All user- and model-controlled fragments are plain text, never markup."""
    hits = live or session
    chips = "".join(f"<mark>{escape(s[:64])}</mark>" for s in hits.fragments[:12])
    orders = session.orders
    total = len(session.rows)
    segments = "".join(f'<i style="width:{n/max(total, 1):.3%}"></i>' for n in orders)
    counts = "".join(f"<span>{i}-gram <b>{n:,}</b></span>" for i, n in enumerate(orders, 1))
    note = "正在读取记忆…" if live else session.notice or "写入资料后，这里会显示记忆变化。"
    return f"""
    <section class="readout">
      <div class="stat-head"><span>记忆状态</span><small>{NAMES[session.method]}</small></div>
      <div class="stats">
        <div><strong>{total:,}</strong>活跃行</div>
        <div><strong>{session.blocks:,}</strong>累计写入块</div>
      </div>
      <div class="segments">{segments}</div>
      <div class="orders">{counts}</div>
      <div class="hit-row">提示命中 <b>{hits.prompt_hits:,}</b>
                           <span>生成命中 <b>{hits.generated_hits:,}</b></span></div>
      <div class="fragments">{chips or '暂无命中片段'}</div>
      <div role="status" class="note">{escape(note)}</div>
    </section>"""


@contextmanager
def _ui_errors():
    try:
        yield
    except ValueError as exc:
        raise gr.Error(escape(str(exc)), print_exception=False) from exc
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error("显存不足。请减少生成长度或缩短输入，已保留之前的记忆。", print_exception=False) from exc


def build_demo(service: MemoryService, *, zero_gpu=False):
    methods = [(NAMES[m], m) for m in service.chains]
    default = methods[0][1]

    def current(sessions, method):
        if method not in service.chains:
            raise gr.Error("当前服务未加载此方法。")
        return sessions.get(method) or service.new(method)

    def render(sessions, session, prompt=""):
        return ({**sessions, session.method: session}, list(session.history), panel(session), prompt,
                gr.update(interactive=False, value=None))

    def switch(sessions, method):
        return render(sessions, current(sessions, method))

    def reset(sessions, method):
        return render(sessions, service.reset(current(sessions, method)))

    def clear(sessions, method):
        return render(sessions, current(sessions, method).clear_chat())

    def load(sessions, method, upload):
        if not upload:
            raise gr.Error("请选择记忆包。")
        with _ui_errors():
            session = service.restore(method, upload)
        return render(sessions, session)

    def save(sessions, method):
        # Publish only this export to Gradio's expiring file cache. Never expose
        # the bundle, original upload path, model directory or a session folder.
        with _ui_errors(), TemporaryDirectory() as folder:
            session = current(sessions, method)
            file = Path(folder) / f"{session.method}-{token_hex(12)}.mem.pt"
            service.export(session, file)
            cached = gr.processing_utils.save_file_to_cache(file, download.GRADIO_CACHE)
        return gr.update(value=cached, interactive=True)

    def write(session, text):
        return service.feed(session, text)

    def decode(session, text, policy, mode, temp, p, maximum):
        yield from service.turn(session, text, policy=policy, mode=mode, temperature=temp,
                                top_p=p, max_new_tokens=maximum)

    if zero_gpu:
        import spaces
        write = spaces.GPU(duration=120)(write)
        decode = spaces.GPU(duration=120)(decode)

    def feed(sessions, method, text):
        with _ui_errors():
            session = write(current(sessions, method), text)
        return {**sessions, method: session}, panel(session), "", gr.update(interactive=False, value=None)

    def example(name):
        def run(sessions, method):
            source, question = EXAMPLES[name]
            with _ui_errors():
                session = write(current(sessions, method).clear_chat(), source)
            note = f"{session.notice}。已写入 “{source}” 并清空对话，发送预填问题试试。"
            return render(sessions, replace(session, notice=note), question)
        return run

    def reply(sessions, method, text, strategy, chat_mode, temp, p, maximum):
        session = current(sessions, method)
        with _ui_errors():
            history = [*session.history, {"role": "user", "content": text}]
            result = decode(session, text, strategy, chat_mode, temp, p, maximum)
            try:
                for event, updated in result:
                    if updated is not None:
                        if event.truncated:
                            updated = replace(updated, notice=updated.notice + " · 已达到生成上限")
                        yield render(sessions, updated)
                    else:
                        messages = [*history, {"role": "assistant", "content": event.text}]
                        yield gr.skip(), messages, panel(session, event), "", gr.skip()
            finally:
                result.close()

    shared = dict(concurrency_id="backbone", concurrency_limit=1, api_visibility="private",
                  show_progress="minimal")
    with gr.Blocks(title="稀疏记忆实验室 · Qwen3-8B", analytics_enabled=False,
                   delete_cache=(600, 3600)) as demo:
        sessions = gr.State({}, time_to_live=1800)
        gr.HTML(HEADER)
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=1, min_width=285, elem_id="controls"):
                with gr.Group(elem_id="settings"):
                    method = gr.Dropdown(methods, value=default, label="记忆方法", interactive=len(methods) > 1,
                                         filterable=False)
                    mode = gr.Radio([("问答 · R", "qa_r"), ("自由对话", "free_chat")],
                                    value="qa_r", label="对话模式", interactive=True)
                    policy = gr.Dropdown([("只记用户输入", "user_only"), ("关闭 · 仅读取", "off"),
                                          ("记录双方发言", "user_and_assistant")],
                                         value="user_only", label="回合结束后自动写入",
                                         interactive=True, filterable=False)
                stats = gr.HTML(panel(service.new(default)), elem_id="memory-panel")
                with gr.Row(equal_height=True):
                    export = gr.Button("导出记忆", size="sm", min_width=105)
                    upload = gr.UploadButton("导入记忆", type="filepath", file_types=[".pt"],
                                             size="sm", min_width=105)
                download = gr.DownloadButton("下载记忆包", interactive=False,
                                             elem_id="memory-download", size="sm")
                with gr.Row():
                    wipe = gr.Button("重置记忆及对话", size="sm", elem_id="reset")
                gr.Markdown("记忆包只保存当前方法的记忆。导入会替换该记忆并清空对话。", elem_classes="micro")
            with gr.Column(scale=2, min_width=320, elem_id="dialogue"):
                with gr.Row(equal_height=True):
                    gr.HTML('<div class="chat-title">对话</div>')
                    clear_chat = gr.Button("清空对话 · 保留记忆", size="sm", scale=0, min_width=168)
                chat = gr.Chatbot(show_label=False, height=335, layout="bubble", buttons=["copy"],
                                  allow_file_downloads=False, render_markdown=False, allow_tags=False,
                                  placeholder="选择一个示例写入记忆，或直接发送消息。", elem_id="thread")
                with gr.Row(equal_height=True, elem_id="compose"):
                    message = gr.Textbox(lines=1, max_lines=5, placeholder="输入问题或消息…",
                                         container=False, max_length=MAX_MESSAGE, scale=5, min_width=185)
                    send = gr.Button("发送", variant="primary", min_width=78, scale=1)
                with gr.Row(elem_id="examples"):
                    examples = [(name, gr.Button(f"试写 · {name}", size="sm", min_width=110))
                                for name in EXAMPLES]
                with gr.Accordion("投喂长文本或笔记", open=False):
                    doc = gr.Textbox(show_label=False, lines=5, max_lines=12, max_length=MAX_DOCUMENT,
                                     placeholder="粘贴要记住的资料。每次最多 32 块，每块 128 个 token。")
                    add = gr.Button("写入当前记忆", variant="primary")
                with gr.Accordion("生成参数", open=False):
                    with gr.Row():
                        temp = gr.Slider(0, 2, 0, step=.05, label="温度 · 0 为贪心")
                        p = gr.Slider(.05, 1, .9, step=.05, label="Top-p")
                        maximum = gr.Slider(1, MAX_NEW_TOKENS, 256, step=1, label="最大生成 token 数")
                gr.Markdown("问答模式只看当前问题和记忆，自由对话还会使用聊天历史。"
                            "命中表示查到了对应片段，不代表模型一定能正确回答。", elem_classes="micro")
                with gr.Accordion("如何验证记忆能随文件恢复？", open=False):
                    gr.Markdown("1. 点上方示例，发送预填问题。\n"
                                "2. 导出记忆包，重置记忆及对话，关闭自动写入，再问同一问题。\n"
                                "3. 导入刚才的文件，重新提问。比较命中片段和回答。"
                                "记忆包可能含有私人信息，请妥善保管。")

        common = [sessions, method]
        outputs = [sessions, chat, stats, message, download]
        method.input(switch, common, outputs, **shared)
        gr.on([message.submit, send.click], reply, [*common, message, policy, mode, temp, p, maximum],
              outputs, **{**shared, "show_progress": "hidden"}, stream_every=.04)
        gr.on([clear_chat.click, chat.clear], clear, common, outputs, **shared)
        wipe.click(reset, common, outputs, **shared)
        for name, button in examples:
            button.click(example(name), common, outputs, **shared)
        add.click(feed, [*common, doc], [sessions, stats, doc, download], **shared)
        upload.upload(load, [*common, upload], outputs, **shared)
        export.click(save, common, download, **shared).success(
            None, inputs=download, js=DOWNLOAD, api_visibility="private")
    return demo.queue(default_concurrency_limit=1, max_size=16, api_open=False)


def launch_options(service):
    return dict(theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate",
                                    font=["system-ui", "Microsoft YaHei", "sans-serif"]),
                css=Path(__file__).with_name("style.css").read_text(encoding="utf-8"),
                max_file_size=service.limits["max_file_mb"] * 1024**2, state_session_capacity=16,
                footer_links=[], enable_monitoring=False, share=False)

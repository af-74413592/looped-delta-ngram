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

from .messages import localized
from .service import MAX_DOCUMENT, MAX_MESSAGE, MAX_NEW_TOKENS, MemoryService

DEFAULT_LANGUAGE = "en"
NAMES = {"mean_slot": "Mean-Slot", "bucket_delta": "Bucket-Delta"}
# Both language modes use the verified English bAbI wording trained into the 8B
# R-arm checkpoints so the quick examples demonstrate reliable recall and update.
EXAMPLES = {
    "location": ("Mary moved to the bathroom.", "Give the current location of Mary."),
    "update": ("Mary moved to the kitchen.", "Give the current location of Mary."),
}
HINT = ("问答模式只看当前问题和记忆，自由对话还会使用聊天历史。"
        "命中表示查到了对应片段，不代表模型一定能正确回答。")
GUIDE = ("1. 点上方示例，发送预填问题。\n"
         "2. 导出记忆包，重置记忆及对话，关闭自动写入，再问同一问题。\n"
         "3. 导入刚才的文件，重新提问。比较命中片段和回答。记忆包可能含有私人信息，请妥善保管。")
HEADER = """
<header class="mast">
  <div class="identity">
    <svg aria-hidden="true" width="42" height="42" viewBox="0 0 42 42" fill="none">
      <rect width="42" height="42" rx="13" fill="#106953"/>
      <path d="M9 16 21 10l12 6-12 6z" fill="#D0F9CE"/>
      <path d="m9 21 12 6 12-6M9 26l12 6 12-6" stroke="#D0F9CE" stroke-width="2.2"
            stroke-linejoin="round" stroke-linecap="round"/>
    </svg>
    <div><h1>{title}</h1><span>Looped Delta N-gram</span></div>
  </div>
  <div class="model-tag">Qwen3-8B <span>·</span> {inference}</div>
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


def _copy(lang):
    if lang not in ("en", "zh"):
        raise ValueError("Unsupported language")
    return lambda zh, en: en if lang == "en" else zh


def panel(session, live=None, lang=DEFAULT_LANGUAGE):
    """All user- and model-controlled fragments are plain text, never markup."""
    tr = _copy(lang)
    hits = live or session
    chips = "".join(f"<mark>{escape(s[:64])}</mark>" for s in hits.fragments[:12])
    orders = session.orders
    total = len(session.rows)
    segments = "".join(f'<i style="width:{n/max(total, 1):.3%}"></i>' for n in orders)
    counts = "".join(f"<span>{i}-gram <b>{n:,}</b></span>" for i, n in enumerate(orders, 1))
    note = "正在读取记忆…" if live else session.notice or "写入资料后，这里会显示记忆变化。"
    note = localized(note, lang)
    if not live and session.example:
        fact = session.example
        note += tr(f"。已写入“{fact}”并清空对话，发送预填问题试试。",
                   f" · Saved “{fact}” and cleared the chat. Send the suggested question.")
    return f"""
    <section class="readout">
      <div class="stat-head"><span>{tr('记忆状态', 'Memory')}</span><small>{NAMES[session.method]}</small></div>
      <div class="stats">
        <div><strong>{total:,}</strong>{tr('活跃行', 'Active rows')}</div>
        <div><strong>{session.blocks:,}</strong>{tr('累计写入块', 'Blocks written')}</div>
      </div>
      <div class="segments">{segments}</div>
      <div class="orders">{counts}</div>
      <div class="hit-row">{tr('提示命中', 'Prompt hits')} <b>{hits.prompt_hits:,}</b>
                           <span>{tr('生成命中', 'Output hits')} <b>{hits.generated_hits:,}</b></span></div>
      <div class="fragments">{chips or tr('暂无命中片段', 'No matching fragments yet')}</div>
      <div role="status" class="note">{escape(note)}</div>
    </section>"""


def memory_banner(session, lang=DEFAULT_LANGUAGE):
    """Display recently saved facts above the chat without adding them to chat history."""
    tr = _copy(lang)
    if not session.written:
        return dict(
            value=f'<div class="memory-banner empty">{tr("尚未写入示例或笔记。", "No saved facts or notes yet.")}</div>',
            visible=False,
        )
    items = "".join(f"<li><code>{escape(item)}</code></li>" for item in session.written)
    lead = tr("已写入记忆（未放入对话上下文）", "Stored in memory (not in chat context)")
    hint = (
        f'<div class="memory-banner-hint">'
        f'{tr("下方「2 · 提问读取」已预填对应问题，点「提问」测试纯记忆回答。", "The matching question is prefilled in Step 2 below. Click Ask to test memory-only recall.")}'
        f'</div>'
        if session.example else ""
    )
    return dict(
        value=(
            f'<div class="memory-banner">'
            f'<div class="memory-banner-head">{lead}</div>'
            f'<ol class="memory-banner-list">{items}</ol>'
            f'{hint}</div>'
        ),
        visible=True,
    )


@contextmanager
def _ui_errors(lang):
    try:
        yield
    except ValueError as exc:
        raise gr.Error(escape(localized(str(exc), lang)), print_exception=False) from exc
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error(localized("显存不足。请减少生成长度或缩短输入，已保留之前的记忆。", lang), print_exception=False) from exc


def _ui_text(session, lang):
    """Use the same labels on first render and when switching languages.

    Input updates include only display properties to preserve the user's values.
    """
    tr = _copy(lang)
    return dict(
        heading=HEADER.format(title=tr("稀疏记忆实验室", "Sparse Memory Lab"),
                              inference=tr("原生推理", "Native inference")),
        stats=panel(session, lang=lang),
        method=dict(label=tr("记忆方法", "Memory method")),
        mode=dict(label=tr("对话模式", "Chat mode"),
                  choices=[(tr("问答 · R", "Q&A · R"), "qa_r"), (tr("自由对话", "Free chat"), "free_chat")]),
        policy=dict(label=tr("回合结束后自动写入", "Auto-write after each turn"),
                    choices=[(tr("只记用户输入", "User messages only"), "user_only"),
                             (tr("关闭 · 仅读取", "Off · Read only"), "off"),
                             (tr("记录双方发言", "Both sides"), "user_and_assistant")]),
        export=tr("导出记忆", "Export memory"),
        upload=dict(label=tr("导入记忆", "Import memory")),
        download=dict(label=tr("下载记忆包", "Download memory file")),
        wipe=tr("重置记忆及对话", "Reset memory and chat"),
        privacy=tr("记忆包只保存当前方法的记忆。导入会替换该记忆并清空对话。",
                   "Files contain memory for the selected method. Import replaces that memory and clears the chat."),
        write_title=(
            f'<div class="stage-head">'
            f'<div class="chat-title">{tr("1 · 写入记忆", "1 · Write to memory")}</div>'
            f'<span class="stage-tag">{tr("源块写入 · 不进入对话上下文", "Source write · Not added to chat")}</span>'
            f'</div>'
        ),
        doc=dict(placeholder=tr("输入要记住的事实或资料（每次最多 32 块 × 128 token），不触发回答…",
                                "Enter facts, notes or documents to store (up to 32 blocks × 128 tokens); no reply is generated…")),
        add=tr("写入记忆", "Write to memory"),
        location=tr("试写 1 · Mary → bathroom", "Try 1 · Mary → bathroom"),
        update=tr("试写 2 · 覆写 → kitchen", "Try 2 · Update → kitchen"),
        banner=memory_banner(session, lang=lang),
        chat_title=f'<div class="chat-title">{tr("2 · 提问读取", "2 · Query memory")}</div>',
        clear_chat=tr("清空对话 · 保留记忆", "Clear chat · Keep memory"),
        chat=dict(placeholder=tr("在上方写入事实（或点快捷示例）后，在这里发送问题测试纯记忆召回。",
                                 "Write a fact above (or click a quick example), then ask a question here to test memory recall.")),
        message=dict(placeholder=tr("输入要查询的问题或消息…", "Ask a question about stored memory…")),
        send=tr("提问", "Ask"),
        settings=dict(label=tr("生成参数", "Generation settings")),
        temp=dict(label=tr("温度 · 0 为贪心", "Temperature · 0 for greedy")),
        maximum=dict(label=tr("最大生成 token 数", "Max new tokens")),
        hint=tr(HINT, "Q&A uses the current question and memory. Free chat also includes chat history. "
                      "A hit counts a matching fragment and does not guarantee a correct answer."),
        help_box=dict(label=tr("如何验证记忆能随文件恢复？", "How can I test restoring memory?")),
        guide=tr(GUIDE, "1. Choose an example and send the suggested question.\n"
                        "2. Export memory, reset memory and chat, turn off auto-write and repeat the question.\n"
                        "3. Import the saved file and ask again. Compare the matches and answers. "
                        "Memory files may contain private information. Keep them safe."),
    )


def build_demo(service: MemoryService, *, zero_gpu=False):
    methods = [(NAMES[m], m) for m in service.chains]
    default = methods[0][1]
    backend = service
    if zero_gpu:
        from .zero_gpu import ZeroGPU
        backend = ZeroGPU(service)

    def current(sessions, method, lang):
        if method not in service.chains:
            raise gr.Error(localized("当前服务未加载此方法。", lang))
        return sessions.get(method) or service.new(method)

    def render(sessions, session, lang, prompt=""):
        return ({**sessions, session.method: session}, list(session.history), panel(session, lang=lang),
                gr.update(**memory_banner(session, lang=lang)), prompt, gr.update(interactive=False, value=None))

    def switch(sessions, method, lang=DEFAULT_LANGUAGE):
        return render(sessions, current(sessions, method, lang), lang)

    def reset(sessions, method, lang=DEFAULT_LANGUAGE):
        return render(sessions, service.reset(current(sessions, method, lang)), lang)

    def clear(sessions, method, lang=DEFAULT_LANGUAGE):
        return render(sessions, current(sessions, method, lang).clear_chat(), lang)

    def load(sessions, method, upload, lang=DEFAULT_LANGUAGE):
        if method not in service.chains:
            raise gr.Error(localized("当前服务未加载此方法。", lang))
        if not upload:
            raise gr.Error(localized("请选择记忆包。", lang))
        with _ui_errors(lang):
            session = service.restore(method, upload)
        return render(sessions, session, lang)

    def save(sessions, method, lang=DEFAULT_LANGUAGE):
        # Publish only this export to Gradio's expiring file cache. Never expose
        # the bundle, original upload path, model directory or a session folder.
        with _ui_errors(lang), TemporaryDirectory() as folder:
            session = current(sessions, method, lang)
            file = Path(folder) / f"{session.method}-{token_hex(12)}.mem.pt"
            service.export(session, file)
            cached = gr.processing_utils.save_file_to_cache(file, download.GRADIO_CACHE)
        return gr.update(value=cached, interactive=True)

    def feed(sessions, method, text, lang=DEFAULT_LANGUAGE):
        with _ui_errors(lang):
            session = backend.feed(current(sessions, method, lang), text)
        return ({**sessions, method: session}, panel(session, lang=lang),
                gr.update(**memory_banner(session, lang=lang)), "", gr.update(interactive=False, value=None))

    def example(name):
        def run(sessions, method, lang=DEFAULT_LANGUAGE):
            source, question = EXAMPLES[name]
            with _ui_errors(lang):
                session = backend.feed(current(sessions, method, lang).clear_chat(), source)
            return render(sessions, replace(session, example=source), lang, question)
        return run

    def reply(sessions, method, text, strategy, chat_mode, temp, p, maximum, lang=DEFAULT_LANGUAGE):
        session = current(sessions, method, lang)
        with _ui_errors(lang):
            history = [*session.history, {"role": "user", "content": text}]
            # Gradio may preserve an integral JSON float. Never round a fraction
            # or coerce bools and strings past MemoryService's strict checks.
            if (type(maximum) not in (int, float) or not 1 <= maximum <= MAX_NEW_TOKENS
                    or int(maximum) != maximum):
                raise ValueError(f"最大生成 token 数必须是 1 到 {MAX_NEW_TOKENS} 之间的整数。")
            result = backend.turn(session, text, policy=strategy, mode=chat_mode, temperature=temp,
                                  top_p=p, max_new_tokens=int(maximum))
            try:
                for event, updated in result:
                    if updated is not None:
                        if event.truncated:
                            updated = replace(updated, notice=updated.notice + " · 已达到生成上限")
                        yield render(sessions, updated, lang)
                    else:
                        messages = [*history, {"role": "assistant", "content": event.text}]
                        yield gr.skip(), messages, panel(session, event, lang), gr.skip(), "", gr.skip()
            finally:
                result.close()

    def translate(sessions, method, lang):
        text = _ui_text(current(sessions, method, lang), lang)
        return tuple(gr.update(**value) if isinstance(value, dict) else value for value in text.values())

    shared = dict(concurrency_id="backbone", concurrency_limit=1, api_visibility="private",
                  show_progress="minimal")
    ui = _ui_text(service.new(default), DEFAULT_LANGUAGE)
    with gr.Blocks(title="Sparse Memory Lab", analytics_enabled=False,
                   delete_cache=(600, 3600)) as demo:
        sessions = gr.State({}, time_to_live=1800)
        with gr.Row(elem_id="topbar", equal_height=True):
            heading = gr.HTML(ui["heading"])
            lang = gr.Radio([("English", "en"), ("中文", "zh")], value=DEFAULT_LANGUAGE, label="Language / 语言",
                            show_label=False, container=False, interactive=True, scale=0, min_width=210)

        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=1, min_width=285, elem_id="controls"):
                with gr.Group(elem_id="settings"):
                    method = gr.Dropdown(methods, value=default, interactive=len(methods) > 1,
                                         filterable=False, **ui["method"])
                    mode = gr.Radio(value="qa_r", interactive=True, **ui["mode"])
                    policy = gr.Dropdown(value="user_only", interactive=True, filterable=False, **ui["policy"])
                stats = gr.HTML(ui["stats"], elem_id="memory-panel")
                with gr.Row(equal_height=True):
                    export = gr.Button(ui["export"], size="sm", min_width=105)
                    upload = gr.UploadButton(type="filepath", file_types=[".pt"],
                                             size="sm", min_width=105, **ui["upload"])
                download = gr.DownloadButton(interactive=False, elem_id="memory-download", size="sm",
                                             **ui["download"])
                with gr.Row():
                    wipe = gr.Button(ui["wipe"], size="sm", elem_id="reset")
                privacy = gr.Markdown(ui["privacy"], elem_classes="micro")
            with gr.Column(scale=2, min_width=320, elem_id="dialogue"):
                with gr.Column(elem_id="write-stage"):
                    write_title = gr.HTML(ui["write_title"])
                    with gr.Row(equal_height=True, elem_id="write-compose"):
                        doc = gr.Textbox(show_label=False, lines=2, max_lines=6, container=False,
                                         max_length=MAX_DOCUMENT, scale=5, min_width=185, **ui["doc"])
                        add = gr.Button(ui["add"], variant="primary", scale=1, min_width=118)
                    with gr.Row(elem_id="examples"):
                        examples = {key: gr.Button(ui[key], size="sm", min_width=110) for key in EXAMPLES}
                    banner = gr.HTML(elem_id="memory-banner", **ui["banner"])
                with gr.Column(elem_id="query-stage"):
                    with gr.Row(equal_height=True):
                        chat_title = gr.HTML(ui["chat_title"])
                        clear_chat = gr.Button(ui["clear_chat"], size="sm", scale=0, min_width=168)
                    chat = gr.Chatbot(show_label=False, height=300, layout="bubble", buttons=["copy"],
                                      allow_file_downloads=False, render_markdown=False, allow_tags=False,
                                      elem_id="thread", **ui["chat"])
                    with gr.Row(equal_height=True, elem_id="compose"):
                        message = gr.Textbox(lines=1, max_lines=5, container=False, max_length=MAX_MESSAGE,
                                             scale=5, min_width=185, **ui["message"])
                        send = gr.Button(ui["send"], variant="primary", min_width=78, scale=1)
                    with gr.Accordion(open=False, **ui["settings"]) as settings:
                        with gr.Row():
                            temp = gr.Slider(0, 2, 0, step=.05, **ui["temp"])
                            p = gr.Slider(.05, 1, .9, step=.05, label="Top-p")
                            maximum = gr.Slider(1, MAX_NEW_TOKENS, 256, step=1, **ui["maximum"])
                    hint = gr.Markdown(ui["hint"], elem_classes="micro")
                    with gr.Accordion(open=False, **ui["help_box"]) as help_box:
                        guide = gr.Markdown(ui["guide"])

        common = [sessions, method]
        controls = dict(heading=heading, stats=stats, method=method, mode=mode, policy=policy, export=export,
                        upload=upload, download=download, wipe=wipe, privacy=privacy, write_title=write_title,
                        doc=doc, add=add, **examples, banner=banner, chat_title=chat_title,
                        clear_chat=clear_chat, chat=chat, message=message, send=send, settings=settings,
                        temp=temp, maximum=maximum, hint=hint, help_box=help_box, guide=guide)
        locale = [*common, lang]
        lang.input(translate, locale, [controls[key] for key in ui], **{**shared, "show_progress": "hidden"})
        outputs = [sessions, chat, stats, banner, message, download]
        method.input(switch, locale, outputs, **shared)
        gr.on([message.submit, send.click], reply, [*common, message, policy, mode, temp, p, maximum, lang],
              outputs, **{**shared, "show_progress": "hidden"}, stream_every=.04)
        gr.on([clear_chat.click, chat.clear], clear, locale, outputs, **shared)
        wipe.click(reset, locale, outputs, **shared)
        for name, button in examples.items():
            button.click(example(name), locale, outputs, **shared)
        add.click(feed, [*common, doc, lang], [sessions, stats, banner, doc, download], **shared)
        upload.upload(load, [*common, upload, lang], outputs, **shared)
        export.click(save, locale, download, **shared).success(
            None, inputs=download, js=DOWNLOAD, api_visibility="private")
    return demo.queue(default_concurrency_limit=1, max_size=16, api_open=False)


def launch_options(service):
    return dict(theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate",
                                    font=["system-ui", "Microsoft YaHei", "sans-serif"]),
                css=Path(__file__).with_name("style.css").read_text(encoding="utf-8"),
                max_file_size=service.limits["max_file_mb"] * 1024**2, state_session_capacity=16,
                footer_links=[], enable_monitoring=False, share=False)

"""Local Gradio interface for inspecting and replaying a single conversation."""
from __future__ import annotations

from contextlib import closing
from html import escape

import gradio as gr

from .session import BUDGET, CAPACITY, CASE


CSS = """
.gradio-container {width:100% !important;max-width:1160px !important; margin:auto; padding:22px 24px !important}
#memory-app {--ink:#182e32; --muted:#516669; --accent:#126359; --line:#c5d4d0;
  --paper:#ffffff; --wash:#edf4f1; color:var(--ink); gap:16px}
.dark #memory-app {--ink:#e3f1eb; --muted:#afc3bf; --accent:#8cd6bd;
  --line:#405952; --paper:#172723; --wash:#213830}
#mast {background:#173e3a; color:#f7faf5; border-radius:12px; padding:24px 30px;
  display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:18px}
#mast h1 {color:#f7faf5;font:normal clamp(31px,4vw,48px)/1.05 Georgia,serif; letter-spacing:-.04em; margin:0 0 8px}
#mast p {color:#cee2da; font-size:14px; margin:0}
#mast dl {display:flex; margin:0; gap:20px}
#mast dl div {border-left:1px solid #67857c; padding-left:14px}
#mast dt {font-size:12px; color:#cee2da}
#mast dd {color:#f7faf5;font:normal 23px/1.3 ui-monospace,monospace; margin:0}
#tools {align-items:center; gap:10px}
#memory-status {flex:1 1 270px !important; color:var(--muted); font-size:14px}
#memory-status .cache-track {display:block;width:min(230px,100%);height:5px;border-radius:3px;
  background:var(--line);overflow:hidden;margin-top:6px}
#memory-status .cache-fill {display:block;height:100%;background:var(--accent)}
#load,#reset,#back,#compare,#send {flex:0 1 auto !important; min-width:0 !important; padding-inline:16px}
#memory-app button {transition:background-color .14s,box-shadow .14s}
#memory-app :is(button,summary,textarea,input):focus-visible {outline:3px solid var(--accent) !important;outline-offset:2px}
#memory-app .sheet {padding:18px !important; border:1px solid var(--line);
  border-radius:12px; background:var(--paper);box-shadow:0 2px 6px #173e3a09}
#live,#replay {gap:12px}
#memory-app .section-title {font:600 20px/1.25 system-ui;letter-spacing:-.03em;color:var(--ink);margin:0}
#memory-app .panel {color:var(--ink);border:1px solid var(--line);border-radius:12px;
  background:var(--paper);padding:20px; overflow-wrap:anywhere}
.panel h3 {margin:0;font:600 19px/1.25 system-ui; letter-spacing:-.025em}
.panel h4 {font:600 14px/1.3 system-ui; margin:16px 0 8px}
.panel p {margin:8px 0;white-space:pre-wrap}
.panel .muted,#memory-app .sub {color:var(--muted);font-size:14px}
.panel .facts {display:grid; grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;
  border-block:1px solid var(--line);padding:13px 0;margin:14px 0}
.facts dt {font-size:12px;color:var(--muted)}
.facts dd {font:600 16px/1.5 system-ui;margin:0;font-variant-numeric:tabular-nums}
.panel .picker {display:flex; gap:6px;flex-wrap:wrap;position:relative}
.picker input {opacity:0;position:absolute;width:1px;height:1px}
.picker label {cursor:pointer;padding:4px 9px;border:1px solid var(--line);border-radius:5px;
  font:500 13px/1.4 ui-monospace,monospace;color:var(--ink)}
.picker input:checked + label {color:white;background:#226958;border-color:#226958}
.picker input:focus-visible + label {outline:3px solid var(--accent);outline-offset:1px}
.picker article {display:none;order:2;flex-basis:100%;background:var(--wash);
  border-left:3px solid var(--accent);padding:12px 14px;margin-top:4px}
.picker input:checked + label + article {display:block}
.picker small {color:var(--muted);font:12px/1.5 ui-monospace,monospace}
.panel details {margin-top:15px;color:var(--muted);font-size:13px}
.panel summary {cursor:pointer;width:fit-content}
.panel .answer {font:500 18px/1.5 system-ui; margin:14px 0}
#memory-app .panel.on {border-top:3px solid var(--accent)}
#memory-app .panel.off {border-top:3px solid #82908e}
#compare-row {align-items:center;border-top:1px solid var(--line);padding-top:10px}
#compare {margin-left:0} #back {align-self:flex-start}
#memory-app .replay-question {font:normal clamp(22px,3vw,32px)/1.2 Georgia,serif;
  color:var(--ink);margin:6px 0;overflow-wrap:anywhere}
#chat {border-color:var(--line)}
footer {display:none !important}
@media(max-width:700px) {
  .gradio-container {padding:12px !important}
  #mast {padding:18px} #mast dl {gap:14px} #mast dd {font-size:18px}
  #memory-status {flex-basis:100% !important} #memory-app .sheet,.panel {padding:14px !important}
  #compare {margin-left:0}
  .gradio-container main,.gradio-container main > .wrap {padding-inline:4px !important}
  #tools button {flex:1 1 230px !important;min-height:44px;padding-inline:8px !important}
  #memory-app .column {min-width:0 !important}
  #live > .row > .column {flex-basis:100% !important}
  #mast h1 {overflow-wrap:anywhere}
}
@media(prefers-reduced-motion:reduce) {#memory-app * {transition:none !important}}
"""


def facts(items):
    return '<dl class="facts">' + "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(str(value))}</dd></div>" for name, value in items
    ) + "</dl>"


def status_line(status, prefix=""):
    used, total = status["cache_len"], status["capacity"]
    width = min(100, max(0, used * 100 / total))
    return (f'<div>{escape(prefix)}Cache {used:,} / {total:,} tokens · {status["messages"]:,} messages</div>'
            f'<span class="cache-track" aria-hidden="true"><span class="cache-fill" style="width:{width:.1f}%">'
            '</span></span>')


def sources(records, scope):
    parts = ['<h4>Retrieved sources</h4><div class="picker" role="radiogroup" aria-label="Retrieved sources">']
    for i, record in enumerate(records):
        key = f"source-{scope}-{i}"
        number = escape(str(record["source_id"]))
        parts.append(
            f'<input type="radio" name="source-{scope}" id="{key}" {"checked" if i == 0 else ""}>'
            f'<label for="{key}">#{number}</label><article><small>'
            f'{escape(str(record["speaker"]))} · {escape(str(record["timestamp"]))}</small>'
            f'<p>{escape(record["text"])}</p></article>'
        )
    return "".join(parts) + "</div>"


def answer_panel(scope, update=None, enabled=None):
    title = {"live": "Answer evidence", "off": "Retrieval off", "on": "Retrieval on"}[scope]
    parts = [f'<section class="panel {scope}"><h3>{title}</h3>']
    if scope == "live" and enabled is not None:
        mode = "on" if enabled else "off"
        parts.append(f'<p class="muted">Retrieval {mode} for this answer</p>')
    if update is None:
        hint = "Send a question to inspect its sources and timing." if scope == "live" else "Waiting for replay…"
        parts.append(f'<p class="muted">{hint}</p>')
    else:
        if scope != "live":
            parts.append(f'<p class="answer">{escape(update.text) or "…"}</p>')
        if update.done:
            stats = update.stats
            if update.evidence:
                parts.append(sources(update.evidence, scope))
            else:
                parts.append('<p class="muted">No evidence supplied.</p>')
            parts.append(facts([("First token", f"{stats['ttft_ms']:.0f} ms"),
                                ("Evidence tokens", stats["evidence_tokens"]),
                                ("Displaced tokens", stats["displaced_tokens"])]))
            parts.append(f'<details><summary>Timing and cache details</summary><p>Retrieval '
                         f'{stats["retrieval_ms"]:.0f} ms · Prefill {stats["prefill_ms"]:.0f} ms</p>'
                         '<p>History displaced counts cache tokens pushed out by the question and any evidence.</p></details>')
        elif scope == "live":
            parts.append('<p class="muted">Generating the answer…</p>')
    return "".join(parts) + "</section>"


def replay_heading(prompt, message):
    return ('<h2 class="section-title">Replay comparison</h2>'
            f'<p class="replay-question">{escape(prompt)}</p><p class="sub">{escape(message)}</p>')


def build_ui(factory, runtime):
    theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate",
                           font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"]).set(
        body_background_fill="#f4f7f5", button_primary_background_fill="#205e52",
        button_primary_background_fill_hover="#184d43", button_primary_text_color="white")
    event = dict(concurrency_id="model", concurrency_limit=1)
    blank = answer_panel("live")

    with gr.Blocks(theme=theme, css=CSS, fill_width=True, title="Conversational memory", analytics_enabled=False) as app:
        state = gr.State(None)
        with gr.Column(elem_id="memory-app"):
            gr.HTML(f'<header id="mast"><div><h1>Conversational memory</h1><p>{escape(runtime)}</p></div>'
                    f'<dl><div><dt>Cache capacity (tokens)</dt><dd>{CAPACITY:,}</dd></div>'
                    f'<div><dt>Evidence budget</dt><dd>{BUDGET} tokens</dd></div></dl></header>', padding=False)
            with gr.Row(elem_id="tools"):
                status = gr.HTML("Load the example or start a new conversation.", padding=False, elem_id="memory-status")
                load = gr.Button("Load storage-unit conversation", elem_id="load")
                reset = gr.Button("Reset session", elem_id="reset")
            with gr.Column(elem_id="live") as live:
                with gr.Row():
                    with gr.Column(scale=3, min_width=280, elem_classes="sheet"):
                        gr.HTML('<h2 class="section-title">Live conversation</h2>', padding=False)
                        chat = gr.Chatbot(type="messages", height=192, elem_id="chat", show_label=False,
                                          render_markdown=False, show_share_button=False, allow_file_downloads=False,
                                          placeholder="Your conversation will appear here.")
                        question = gr.Textbox(label="Question", placeholder="Ask about the conversation…", max_lines=4)
                        with gr.Row():
                            retrieval = gr.Checkbox(label="Use retrieval", value=True)
                            send = gr.Button("Send", variant="primary", elem_id="send")
                        with gr.Row(elem_id="compare-row"):
                            compare = gr.Button("Compare last question", interactive=False, elem_id="compare")
                    with gr.Column(scale=2, min_width=260):
                        evidence = gr.HTML(blank, padding=False)
            with gr.Column(visible=False, elem_id="replay") as replay:
                compared = gr.HTML(padding=False)
                with gr.Row():
                    left = gr.HTML(padding=False)
                    right = gr.HTML(padding=False)
                back = gr.Button("Back to conversation", elem_id="back")

        outputs = [state, chat, question, evidence, status, compare, live, replay]

        def live_view(session, history, prompt, panel, message, can_replay):
            return (session, history, prompt, panel, message, gr.update(interactive=can_replay),
                    gr.update(visible=True), gr.update(visible=False))

        def start_over(session):
            if session is None:
                session = factory()
            else:
                session.reset()
            return live_view(session, [], "", blank, status_line(session.adapter.status()), False)

        def load_example(session, progress=gr.Progress()):
            session = session or factory()
            try:
                status_data = session.load_case(progress)
            except Exception as exc:
                gr.Warning(f"History load failed: {exc}")
                return live_view(session, [], "", blank, status_line(session.adapter.status()), False)
            return live_view(session, [], CASE["question"], blank,
                             status_line(status_data, "Correction evicted from the cache and available in the archive. "), False)

        def ask(session, prompt, enabled):
            session = session or factory()
            if not prompt.strip():
                raise gr.Error("Enter a question.")
            pending = session.chat + [{"role": "user", "content": prompt}]
            with closing(session.send(prompt, enabled)) as stream:
                for update in stream:
                    history = session.chat if update.done else pending + [{"role": "assistant", "content": update.text}]
                    message = status_line(session.adapter.status()) if update.done else "Generating on this machine…"
                    yield live_view(session, list(history), "", answer_panel("live", update, enabled), message, update.done)

        def compare_last(session):
            if session is None or session.replay_id is None:
                raise gr.Error("Send a question first.")
            panels = [answer_panel("off"), answer_panel("on")]
            switches = (gr.update(visible=False), gr.update(visible=True))
            title = replay_heading(session.last_question, "Replaying both answers from the same saved cache.")
            yield (*switches, title, *panels)
            for index, mode in enumerate(("off", "on")):
                with closing(session.replay(bool(index))) as stream:
                    for update in stream:
                        if mode == "on" and update.done:
                            title = replay_heading(session.last_question, "Replay complete. Live conversation restored.")
                        panels[index] = answer_panel(mode, update)
                        yield (*switches, title, *panels)

        reset.click(start_over, state, outputs, **event)
        chat.clear(start_over, state, outputs, **event)
        load.click(load_example, state, outputs, **event)
        gr.on(triggers=[send.click, question.submit], fn=ask, inputs=[state, question, retrieval],
              outputs=outputs, show_progress="hidden", **event)
        compare.click(compare_last, state, [live, replay, compared, left, right], show_progress="hidden", **event)
        back.click(lambda: (gr.update(visible=True), gr.update(visible=False)), outputs=[live, replay], **event)
    return app

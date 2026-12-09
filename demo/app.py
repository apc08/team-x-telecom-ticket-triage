"""Демо: сообщение клиента -> классы и сущности -> очередь и приоритет -> статьи -> черновик ответа."""
import json
from html import escape
from pathlib import Path

import gradio as gr

from pipeline import Triage

HERE = Path(__file__).parent
ROUTING = json.loads((HERE.parent / "router" / "routing_config.json").read_text(encoding="utf-8"))
TAXONOMY = json.loads((HERE.parent / "labels" / "taxonomy_v3.json").read_text(encoding="utf-8"))["intents"]
SUB_TO_INTENT = {sub: intent for intent, v in TAXONOMY.items() for sub in v["sub_intents"]}
SUB_DESCRIPTION = {sub: text for v in TAXONOMY.values() for sub, text in v["sub_intents"].items()}
# в финальной разметке neutral и positive объединены, в таксономии v3 их еще три
SENTIMENTS = ("negative", "non_negative")
# категориальные цвета ec1-ec6 заданы в style.css отдельно для светлой и темной темы
ENTITY_CLASS = {
    "SERVICE": "ec5", "PLAN": "ec2", "DEVICE": "ec3", "DEVICE_COMPONENT": "ec3", "TECHNOLOGY": "ec7", "PROVIDER": "ec0",
    "LOCATION": "ec6", "TIME": "ec1", "ERROR_MESSAGE": "ec4", "PAYMENT_METHOD": "ec2", "MONEY": "ec1", "QUANTITY": "ec5",
}
PRIORITY = {"P0": "bad", "P1": "bad", "P2": "warn"}
REFUSAL = {
    "no_clear_request": "В сообщении нет конкретного запроса, черновик просит уточнить проблему.",
    "low_retrieval_score": "В базе знаний нет подходящей статьи, черновик просит уточнить проблему.",
    "unsupported_steps": "Ни один шаг черновика не подтвержден статьями, ответ не предлагается.",
    "llm_error": "Модель не вернула черновик.",
}
EXAMPLES = [
    "Hi Sam, my mobile data stopped working right after I came back from my trip to Spain. Calls work fine.",
    "Hello, I was charged twice for my monthly bill this month and I want the extra payment refunded.",
    "Hi, my phone was stolen an hour ago and I need to block my SIM card right now before someone uses it!",
    "Hi Alex, I'm trying to connect my new Galaxy Buds to my phone but they never show up in Bluetooth.",
    "Hi Jordan, my account number is 4471029384.",
    # из test
    "Hi Elsa, I'm calling about my account activity monitoring. I believe there has been some unauthorized usage or fraudulent activity on my account.",
    "Hi Jeannine, thanks for picking up my call. I'm currently abroad and I've noticed that my data speeds are really slow. I'm not sure why this is happening.",
    "Hey, I'm calling to cancel my individual plan. I'm sick of the poor service and high prices.",
]
LOGO = """<svg class="tt-logo" viewBox="0 0 48 48" aria-hidden="true">
  <circle class="tt-logo-ring" cx="24" cy="24" r="22"/>
  <path class="tt-logo-solid" d="M33.5 13h-5.8L14.5 35h5.8z"/>
  <path class="tt-logo-hollow" d="M14.5 13h5.8l13.2 22h-5.8z"/></svg>"""
HEADER = f"""
<div class="tt-header">
  <div class="tt-brand">{LOGO}
    <div><div class="tt-title">Ticket Triage</div>
    <div class="tt-sub"><span class="tt-team">TEAM X</span> · помощник оператора поддержки мобильной связи</div></div></div>
  <div class="tt-stages"><span class="tt-stage ec5">классификация и маршрут</span><span class="tt-stage ec2">сущности</span>
    <span class="tt-stage ec7">поиск статей</span><span class="tt-stage ec3">черновик</span></div>
</div>
"""
WELCOME = ('<div class="tt-empty">Вставьте сообщение клиента или выберите пример слева: система определит тему, '
           "настроение и срочность, выберет очередь, найдет статьи и предложит черновик ответа</div>")
FOOTER = '<div class="tt-footer">Team X · Intelligent Telecom Support Ticket Triage</div>'
# светлая тема по умолчанию, темная по ссылке с ?__theme=dark
LIGHT_BY_DEFAULT = ("() => { if (new URLSearchParams(location.search).get('__theme') !== 'dark') "
                    "document.body.classList.remove('dark'); }")


def card(title, body, extra="", tone="ec7"):
    """Карточка раздела; tone - цвет раздела, тот же, что у этапа в шапке."""
    return (f'<div class="tt-card {tone}"><div class="tt-card-title"><span><i class="tt-dot"></i>{title}</span>{extra}</div>'
            f'{body}</div>')


def empty(text):
    return f'<div class="tt-empty">{text}</div>'


def pretty(label):
    return escape(label.replace("_", " "))


def render_message(text, r):
    spans = sorted(r["entities"], key=lambda e: e["start"])
    parts, pos = [], 0
    for e in spans:
        parts.append(escape(text[pos:e["start"]]))
        parts.append(f'<span class="tt-ent {ENTITY_CLASS.get(e["label"], "ec0")}">'
                     f'{escape(text[e["start"]:e["end"]])}<sup>{e["label"]}</sup></span>')
        pos = e["end"]
    parts.append(escape(text[pos:]))
    legend = "".join(f'<span class="{ENTITY_CLASS.get(lb, "ec0")}">{lb}</span>' for lb in sorted({e["label"] for e in spans}))
    body = f'<div class="tt-message">{"".join(parts)}</div>'
    body += f'<div class="tt-legend">{legend}</div>' if legend else '<div class="tt-note">Сущности не найдены</div>'
    return card("Сообщение и сущности", body, f'<span class="tt-pill accent">NER: {escape(r["ner_source"])}</span>', "ec2")


def render_ticket(r):
    sentiment = "bad" if r["sentiment"] == "negative" else "ok"
    urgency = {"high": "bad", "medium": "warn"}.get(r["urgency"], "")
    tiles = [
        ("Тема", pretty(r["sub_intent"]), pretty(r["intent"]), "ec5"),
        ("Настроение", f'<span class="tt-pill {sentiment}">{pretty(r["sentiment"])}</span>', "", sentiment),
        ("Срочность", f'<span class="tt-pill {urgency}">{pretty(r["urgency"])}</span>', "", urgency or "ec0"),
        ("Очередь", pretty(r["queue"]),
         f'приоритет <span class="tt-pill {PRIORITY.get(r["priority"], "")}">{escape(r["priority"])}</span>', "ec2"),
    ]
    body = '<div class="tt-grid">' + "".join(
        f'<div class="tt-tile {tone}"><div class="tt-tile-label">{label}</div><div class="tt-tile-value">{value}</div>'
        f'<div class="tt-tile-note">{note}</div></div>' for label, value, note, tone in tiles) + "</div>"
    if r["escalate"]:
        body += (f'<div class="tt-alert bad">Эскалация: негатив и высокая срочность, передать старшему оператору '
                 f'(исходная очередь {pretty(r["base_queue"])}).</div>')
    return card("Тикет", body, tone="ec5")


def render_draft(r):
    if r["refused"]:
        body = f'<div class="tt-alert warn">{REFUSAL.get(r["refusal_reason"], "Отказ")}</div>'
        body += f'<div class="tt-draft" style="margin-top: 10px">{escape(r["draft"])}</div>'
        return card("Черновик ответа", body, '<span class="tt-pill warn">отказ</span>', "ec3")
    kept = [s for s in r["sentences"] if s["supported"] is not False]
    removed = [s for s in r["sentences"] if s["supported"] is False]
    sentences = []
    for s in kept:
        cite = f'<span class="tt-cite">{escape(s["source"])}</span>' if s["kind"] == "step" else ""
        sentences.append(f'{escape(s["text"])}{cite}')
    body = f'<div class="tt-draft">{" ".join(sentences)}</div>'
    if removed:
        body += ('<div class="tt-removed"><div class="tt-note" style="text-decoration: none">'
                 'Убрано проверкой (нет подтверждения в статье):</div>'
                 + "".join(f'<div>{escape(s["text"])}</div>' for s in removed) + "</div>")
    steps = sum(s["kind"] == "step" for s in r["sentences"])
    status = "ok" if not removed else "warn"
    return card("Черновик ответа", body,
                f'<span class="tt-pill {status}">подтверждено {steps - len(removed)} из {steps} шагов</span>', "ec3")


def render_articles(r):
    used = {s["source"] for s in r.get("sentences", []) if s["kind"] == "step" and s["supported"]}
    items = []
    for a in r["articles"]:
        cited = any(u.startswith(a["id"] + ".") for u in used)
        steps = "".join(f'<li class="{"used" if a["id"] + f".{i}" in used else ""}">{escape(step)}</li>'
                        for i, step in enumerate(a["steps"], start=1))
        items.append(
            f'<div class="tt-article{" cited" if cited else ""}"><div class="tt-article-head">'
            f'<div><div class="tt-article-title">{escape(a["title"])}</div>'
            f'<div class="tt-article-meta">{escape(a["id"])} · {pretty(a["sub_intent"])}</div></div>'
            f'<span class="tt-pill accent">{a["rerank_prob"]:.2f}</span></div>'
            f'<div class="tt-bar"><div style="width: {min(a["rerank_prob"], 1) * 100:.0f}%"></div></div>'
            f'<details><summary>Шаги статьи ({len(a["steps"])})</summary><ol>{steps}</ol></details></div>')
    return card("Статьи базы знаний", "".join(items), '<span class="tt-note">вероятность реранкера</span>')


def render_details(r):
    trace = "".join(f"<div><code>{escape(t)}</code></div>" for t in r["route_trace"])
    timings = "".join(f"<span>{name}: {sec:.2f} с</span>" for name, sec in r["timings"].items())
    return ('<div class="tt-card ec0"><details><summary class="tt-card-title" style="margin: 0">'
            '<span><span class="tt-chevron">&#9656;</span>Как принято решение</span></summary>'
            f'<div class="tt-trace" style="margin-top: 10px">{trace}</div><div class="tt-timings">{timings}</div>'
            '</details></div>')


def render_routes(r=None):
    """Справочник очередей из конфига маршрутизатора; после разбора подсвечена тема тикета и ее очередь."""
    queues = {}
    for sub, queue in ROUTING["sub_intent_to_queue"].items():
        queues.setdefault(queue, []).append(sub)
    current = r["sub_intent"] if r else None
    blocks = []
    for queue, subs in queues.items():
        by_intent = {}
        for sub in subs:
            floor = ROUTING["sub_intent_overrides"].get(sub, {}).get("min_priority")
            by_intent.setdefault(SUB_TO_INTENT.get(sub, ""), []).append(
                f'<span class="tt-topic{" current" if sub == current else ""}" title="{escape(SUB_DESCRIPTION.get(sub, ""))}">'
                f'{pretty(sub)}</span>'
                + (f' <span class="tt-pill">не ниже {floor}</span>' if floor else ""))
        items = "".join(f'<li><span class="tt-note">{pretty(intent)}:</span> {", ".join(names)}</li>'
                        for intent, names in by_intent.items())
        blocks.append(f'<div class="tt-route{" current" if current in subs else ""}">'
                      f'<div class="tt-route-name">{pretty(queue)}</div><ul>{items}</ul></div>')
    urgency = ", ".join(f"{pretty(u)} {p}" for u, p in ROUTING["urgency_to_priority"].items())
    esc = ROUTING["escalation_rule"]
    rules = (f'<div>Срочность и приоритет: {urgency}.</div>'
             f'<div>Настроение: {", ".join(pretty(x) for x in SENTIMENTS)}.</div>'
             f'<div class="{"current" if r and r["escalate"] else ""}">{pretty(esc["sentiment"])} и {pretty(esc["urgency"])}: '
             f'очередь {pretty(ROUTING["escalation_queue"])}, приоритет не ниже {ROUTING["escalation_priority"]}.</div>')
    extra = f'<span class="tt-pill accent">{pretty(r["queue"])}</span>' if r else ""
    return ('<div class="tt-card ec5"><details><summary class="tt-card-title" style="margin: 0">'
            f'<span><span class="tt-chevron">&#9656;</span>Справочник тем и очередей</span>{extra}</summary>'
            f'<div class="tt-route-rules">{rules}</div><div class="tt-routes">{"".join(blocks)}</div></details></div>')


def run(text):
    text = (text or "").strip()
    if not text:
        return blank()
    r = triage(text)
    return (render_message(text, r), render_ticket(r), render_draft(r), render_articles(r), render_details(r),
            render_routes(r))


def blank():
    return (card("Сообщение и сущности", empty("Здесь появится сообщение с выделенными сущностями"), tone="ec2"),
            card("Тикет", WELCOME, tone="ec5"),
            card("Черновик ответа", empty("Черновик по найденным статьям"), tone="ec3"),
            card("Статьи базы знаний", empty("Три самые подходящие статьи")), "", render_routes())


def theme():
    """Палитра в цветах логотипа Team X без градиентов: светлая холодно-серая и темная темно-синяя."""
    return gr.themes.Base(font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
        body_background_fill="#eef0f6", body_background_fill_dark="#0b0d18",
        body_text_color="#12152b", body_text_color_dark="#eef0f8",
        body_text_color_subdued="#6b7189", body_text_color_subdued_dark="#868ca6",
        background_fill_primary="#ffffff", background_fill_primary_dark="#141729",
        background_fill_secondary="#f6f7fb", background_fill_secondary_dark="#1a1e33",
        block_background_fill="#ffffff", block_background_fill_dark="#141729",
        block_border_color="#e3e6f0", block_border_color_dark="#262b42",
        border_color_primary="#e3e6f0", border_color_primary_dark="#262b42",
        block_label_background_fill="#f6f7fb", block_label_background_fill_dark="#1a1e33",
        block_label_text_color="#444a63", block_label_text_color_dark="#b4b9cf",
        block_radius="16px", input_radius="12px",
        input_background_fill="#f6f7fb", input_background_fill_dark="#1a1e33",
        input_border_color="#e3e6f0", input_border_color_dark="#262b42",
        input_border_color_focus="#244efa", input_border_color_focus_dark="#6b8cff",
        button_primary_background_fill="#244efa", button_primary_background_fill_dark="#244efa",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#1a1e33",
        button_secondary_text_color="#12152b", button_secondary_text_color_dark="#eef0f8",
        color_accent="#244efa", color_accent_soft="rgba(80, 36, 255, 0.08)",
        color_accent_soft_dark="rgba(146, 35, 254, 0.16)",
    )


with gr.Blocks(title="Ticket Triage · Team X") as demo:
    gr.HTML(HEADER, elem_classes="tt-html")
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=320):
            message = gr.Textbox(label="Сообщение клиента", lines=6, placeholder="Hi, my mobile data stopped working...")
            with gr.Row():
                clear = gr.Button("Очистить", variant="secondary", elem_classes="tt-secondary")
                submit = gr.Button("Разобрать", variant="primary", elem_classes="tt-primary")
            gr.Examples(EXAMPLES, inputs=message, label="Примеры")
            message_view = gr.HTML(elem_classes="tt-html")
            routes_view = gr.HTML(elem_classes="tt-html")
        with gr.Column(scale=3, min_width=420):
            ticket_view = gr.HTML(elem_classes="tt-html")
            draft_view = gr.HTML(elem_classes="tt-html")
            articles_view = gr.HTML(elem_classes="tt-html")
            details_view = gr.HTML(elem_classes="tt-html")
    gr.HTML(FOOTER, elem_classes="tt-html")
    outputs = [message_view, ticket_view, draft_view, articles_view, details_view, routes_view]
    demo.load(blank, outputs=outputs)
    # индикатор загрузки один, на карточке тикета, а не на каждой карточке
    submit.click(run, inputs=message, outputs=outputs, show_progress_on=ticket_view)
    message.submit(run, inputs=message, outputs=outputs, show_progress_on=ticket_view)
    clear.click(lambda: ("", *blank()), outputs=[message, *outputs])

if __name__ == "__main__":
    triage = Triage()
    demo.launch(css=(HERE / "style.css").read_text(encoding="utf-8"), theme=theme(), js=LIGHT_BY_DEFAULT)

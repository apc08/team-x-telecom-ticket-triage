"""Черновик ответа по найденным статьям, проверка groundedness LLM-судьей и отказ."""
import json
import os
import re
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

HERE = Path(__file__).parent
PROMPT = (HERE / "prompt_draft.txt").read_text(encoding="utf-8")
CHECK_PROMPT = (HERE / "prompt_check.txt").read_text(encoding="utf-8")
RETRIES = 3
# порог по val из evaluate.py (results/metrics.json); evaluate.py пересчитывает его при каждом прогоне
MIN_RERANK_PROB = 0.002
# модель иногда сама вписывает ссылку в текст, ссылка добавляется отдельно
CITATION = re.compile(r"\s*[\[(]KB-\d+(?:\.\w+)?(?:,\s*KB-\d+(?:\.\w+)?)*[\])]")
CLARIFY = ("Thanks for reaching out. Could you tell me a bit more about what is happening "
           "so I can find the right solution for you?")

load_dotenv(HERE.parent / ".env")


def article_steps(articles):
    """Шаги статей с id вида KB-001.2 и KB-001.escalate для промпта и проверки."""
    steps = {}
    for a in articles:
        for i, step in enumerate(a["steps"], start=1):
            steps[f"{a['id']}.{i}"] = step
        steps[f"{a['id']}.escalate"] = a["escalate_when"]
    return steps


def steps_block(articles):
    lines = []
    for a in articles:
        lines.append(f"{a['id']} {a['title']} (applies when: {a['applies_when']})")
        lines += [f"  {sid}: {text}" for sid, text in article_steps([a]).items()]
    return "\n".join(lines)


class Generator:
    def __init__(self):
        self.client = openai.OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                                    max_retries=0, timeout=300)
        self.model = os.environ["LLM_MODEL"]
        effort = os.environ.get("LLM_REASONING_EFFORT")
        self.extra = {"reasoning_effort": effort} if effort else {}

    def ask(self, prompt):
        """Один запрос к модели с повторами при сетевых ошибках, 429 и 5xx."""
        for attempt in range(RETRIES):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=4096,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}], **self.extra)
                return resp.choices[0].message.content
            except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError):
                if attempt == RETRIES - 1:
                    return None
                time.sleep(2 * 2 ** attempt)

    def check(self, sentences, steps):
        """Шаг подтвержден, если его источник есть среди статей и судья находит все его содержание в тексте шага."""
        todo = [s for s in sentences if s["kind"] == "step"]
        for s in sentences:
            s["supported"] = None
        for s in todo:
            if s["source"] not in steps:
                s["supported"] = False
        todo = [s for s in todo if s["supported"] is None]
        if todo:
            items = "\n\n".join(f"[{i}] Step: {steps[s['source']]}\nSentence: {s['text']}"
                                for i, s in enumerate(todo, 1))
            try:
                verdicts = {int(v["i"]): v["supported"] is True
                            for v in json.loads(self.ask(CHECK_PROMPT.replace("{items}", items)))["verdicts"]}
            except (TypeError, KeyError, ValueError):
                verdicts = {}
            # без вердикта шаг считается неподтвержденным
            for i, s in enumerate(todo, 1):
                s["supported"] = verdicts.get(i, False)
        return sentences

    def draft(self, message, articles, sub_intent=None, entities=()):
        """Черновик по статьям. Неподтвержденные шаги убираются; если подтвержденных не осталось, отказ."""
        result = {"draft": "", "sentences": [], "grounded": False, "refused": True, "refusal_reason": None}
        if sub_intent == "no_clear_request":
            return {**result, "draft": CLARIFY, "refusal_reason": "no_clear_request"}
        if not articles or articles[0]["rerank_prob"] < MIN_RERANK_PROB:
            return {**result, "draft": CLARIFY, "refusal_reason": "low_retrieval_score"}

        ents = ", ".join(f"{e['label']}: {e['text']}" for e in entities) or "none"
        prompt = (PROMPT.replace("{message}", message).replace("{sub_intent}", sub_intent or "unknown")
                  .replace("{entities}", ents).replace("{steps}", steps_block(articles)))
        raw = self.ask(prompt)
        try:
            # вопрос и приветствие не требуют источника; все остальное проверяется как шаг
            sentences = [{"text": CITATION.sub("", s["text"]).strip(), "source": s.get("source"),
                          "kind": s.get("kind") if s.get("kind") in ("question", "greeting") else "step"}
                         for s in json.loads(raw)["sentences"] if isinstance(s, dict) and str(s.get("text", "")).strip()]
        except (TypeError, KeyError, json.JSONDecodeError):
            return {**result, "draft": CLARIFY, "refusal_reason": "llm_error"}

        sentences = self.check(sentences, article_steps(articles))
        kept = [s for s in sentences if s["supported"] is not False]
        if not any(s["kind"] == "step" for s in kept):
            return {**result, "sentences": sentences, "draft": CLARIFY, "refusal_reason": "unsupported_steps"}
        text = " ".join(s["text"] + (f" [{s['source'].split('.')[0]}]" if s["kind"] == "step" else "") for s in kept)
        return {"draft": text, "sentences": sentences, "grounded": all(s["supported"] is not False for s in sentences),
                "refused": False, "refusal_reason": None}

"""Извлечение кандидатов и работа с непересекающимися спанами."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TERMS = json.loads(
    (ROOT / "entity_dictionaries.json").read_text(encoding="utf-8")
)["terms"]

# Сначала проверяем более длинные словарные выражения
DICTIONARIES = {
    label: re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(term) for term in sorted(terms, key=lambda x: (-len(x), x)))
        + r")(?!\w)",
        re.IGNORECASE,
    )
    for label, terms in TERMS.items() if terms
}

NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
FORMAL = {"MONEY", "QUANTITY"}

# Формальные сущности и кандидаты для обучаемых классов
REGEX = {
    "MONEY": rf"(?<![\w.])(?:[$€£]\s*{NUMBER}|{NUMBER}\s*(?:USD|EUR|GBP|dollars?|euros?|pounds?))(?!\w)",
    "QUANTITY": rf"(?<![\w.]){NUMBER}\s*(?:[KMGT]i?B|[KMG]bps|[KMG]b/s|[GMk]Hz|mAh)(?!\w)",
    "TIME": r"\b(?:(?:last|next|this)\s+(?:week|month|year|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|(?:\d+|one|two|three|four|five|a few)\s+(?:minutes?|hours?|days?|weeks?|months?|years?)(?:\s+ago)?|yesterday|tomorrow|today|\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?:\s*[ap]m)?)\b",
    # Извлекаем код без вводной фразы; текстовые сообщения — только кандидаты
    "ERROR_MESSAGE": r"\b(?:error(?:\s+code)?\s*[:#-]?\s*(?P<code>0x[\da-f]+|[a-z]{1,8}[-_]?\d{1,8}|\d{3,5})\b|server not found\b|connection timed out\b)",
}
REGEX = {label: re.compile(pattern, re.IGNORECASE) for label, pattern in REGEX.items()}


def matches(text, patterns, source):
    """Возвращает найденные спаны с координатами в исходном тексте."""
    spans = []
    for label, pattern in patterns.items():
        for match in pattern.finditer(text):
            group = "code" if match.groupdict().get("code") is not None else 0
            start, end = match.span(group)
            spans.append(dict(start=start, end=end, text=text[start:end], label=label, sources=[source]))
    return spans


def key(span):
    return span["start"], span["end"], span["label"]


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def merge_duplicates(spans):
    """Объединяет одинаковые спаны, сохраняя источники."""
    result = {}
    for span in spans:
        k = key(span)
        if k not in result:
            result[k] = {**span, "sources": []}
        result[k]["sources"] = sorted(set(result[k]["sources"] + span.get("sources", [])))
    return sorted(result.values(), key=key)


def flat(spans):
    """Формальные сущности приоритетны; затем выбираем длинные спаны."""
    ordered = sorted(merge_duplicates(spans), key=lambda s: (s["label"] not in FORMAL, s["start"] - s["end"], key(s)))
    kept = []
    for span in ordered:
        if not any(overlaps(span, old) for old in kept):
            kept.append(span)
    return sorted(kept, key=key)


def formal_spans(text):
    """Окончательные спаны MONEY и QUANTITY."""
    return flat(matches(text, {label: REGEX[label] for label in sorted(FORMAL)}, "regex"))


def extract_candidates(text):
    """Кандидаты обучаемых классов; пересечения сохраняем для LLM."""
    patterns = {label: pattern for label, pattern in REGEX.items() if label not in FORMAL}
    return merge_duplicates(matches(text, patterns, "regex") + matches(text, DICTIONARIES, "dictionary"))


def baseline(text):
    """Детерминированная разметка без LLM."""
    return flat(formal_spans(text) + extract_candidates(text))


def check(text, spans, labels):
    """Проверяет координаты, текст, классы, границы слов и пересечения."""
    end = 0
    for s in sorted(spans, key=key):
        start, stop = s["start"], s["end"]
        if not (end <= start < stop <= len(text) and s["label"] in labels and text[start:stop] == s["text"]):
            raise ValueError(f"Некорректный или пересекающийся спан: {s}")
        if (start > 0 and re.match(r"\w", text[start - 1])) or (stop < len(text) and re.match(r"\w", text[stop])):
            raise ValueError(f"Некорректные границы спана: {s}")
        end = stop

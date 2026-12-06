"""Frozen candidate extraction and flat span policy shared by both notebooks."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
TERMS = json.loads((ROOT / "entity_dictionaries.json").read_text(encoding="utf-8"))["terms"]
DICTIONARIES = {
    label: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(terms, key=len, reverse=True))) + r")(?!\w)", re.I)
    for label, terms in TERMS.items()
}
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
REGEX = {
    "MONEY": rf"(?<![\w.])(?:[$€£]\s*{NUMBER}|{NUMBER}\s*(?:USD|EUR|GBP|dollars?|euros?|pounds?))(?!\w)",
    "QUANTITY": rf"(?<![\w.]){NUMBER}\s*(?:[KMGT]i?B|[KMG]bps|[KMG]b/s|[GMk]Hz|mAh)(?!\w)",
    "TIME": r"\b(?:(?:last|next|this)\s+(?:week|month|year|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|(?:for\s+)?(?:\d+|one|two|three|four|five|a few)\s+(?:minutes?|hours?|days?|weeks?|months?|years?)(?:\s+ago)?|yesterday|tomorrow|today|\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?:\s*[ap]m)?)\b",
    "ERROR_MESSAGE": r"\b(?:error(?:\s+code)?\s*[:#-]?\s*(?:0x[\da-f]+|\d{3,5})|server not found|connection timed out)\b",
}
REGEX = {label: re.compile(pattern, re.I) for label, pattern in REGEX.items()}
FORMAL = {"MONEY", "QUANTITY"}


def matches(text, patterns, source):
    return [
        dict(start=m.start(), end=m.end(), text=m.group(), label=label, sources=[source])
        for label, pattern in patterns.items() for m in pattern.finditer(text)
    ]


def key(span):
    return span["start"], span["end"], span["label"]


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def flat(spans):
    """First keep formal values, then complete phrases before nested terms."""
    ordered = sorted(spans, key=lambda s: (s["label"] not in FORMAL, s["start"] - s["end"], key(s)))
    kept = []
    for span in ordered:
        if not any(overlaps(span, old) for old in kept):
            kept.append(span)
    return sorted(kept, key=key)


def baseline(text):
    return flat(matches(text, REGEX, "regex") + matches(text, DICTIONARIES, "dictionary"))


def check(text, spans, labels):
    end = 0
    for s in sorted(spans, key=key):
        if not (end <= s["start"] < s["end"] <= len(text) and s["label"] in labels
                and text[s["start"]:s["end"]] == s["text"]):
            raise ValueError(f"Invalid or overlapping span: {s}")
        end = s["end"]

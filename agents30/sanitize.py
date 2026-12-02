"""Text hygiene for anything that is printed, stored or sent: lone surrogates, personal numbers, unsafe text."""

from __future__ import annotations

import re

_SURROGATE = re.compile(r"[\ud800-\udfff]")


def clean(text: str) -> str:
    """Drop lone surrogate characters, which some datasets carry and which break JSON and printing."""
    return _SURROGATE.sub("", text or "")


# Card numbers (13 to 19 digits, spaces or dashes allowed), emails, and phone-like digit runs.
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)")


def redact(text: str) -> tuple[str, dict]:
    """Mask personal numbers before text reaches a model. Returns the masked text and what was masked."""
    counts = {}

    def sub(pattern, tag, s):
        n = len(pattern.findall(s))
        if n:
            counts[tag] = counts.get(tag, 0) + n
        return pattern.sub(f"[{tag}]", s)

    out = sub(_CARD, "CARD", text or "")
    out = sub(_EMAIL, "EMAIL", out)
    out = sub(_PHONE, "PHONE", out)
    return out, counts


def hide(text: str, label: str = "text") -> str:
    """Stand-in for text that must never be printed (unsafe prompts in chapter 28)."""
    return f"[{label} hidden, {len(text or '')} characters]"

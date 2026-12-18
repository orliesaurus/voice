"""Light cleanup for generated replies. The model sometimes adds polish he does not use."""

from __future__ import annotations

import re

_OPEN_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’"}
_DASHES = re.compile(r"\s*[—–]\s*")
_LOL_CLAUSE = re.compile(
    r"^(?P<body>.*?)(?:,)?\s+\blol\b(?P<punct>\s*[.!?])?\s*$",
    re.IGNORECASE,
)


def depolish_regex(text: str) -> str:
    """Undo a few habits the model adds and he does not.

    Wrapping quotes come off when the whole reply is quoted. A repeated line
    (same words, different case or a trailing question mark) is dropped.
    Em and en dashes become " - ". A trailing "lol" is removed when at least
    three other words remain; "lmao" and "lmaooo" stay. A single trailing
    period is removed from a one-sentence reply. Ellipses and multi-sentence
    replies keep their periods.
    """
    cleaned = _strip_wrapping_quotes(text.strip())
    cleaned = _collapse_duplicate_lines(cleaned)
    cleaned = _DASHES.sub(" - ", cleaned)
    cleaned = _strip_filler_lol(cleaned)
    cleaned = _strip_single_sentence_period(cleaned)
    return cleaned.strip()


def _strip_wrapping_quotes(text: str) -> str:
    if len(text) < 2:
        return text
    closing = _OPEN_QUOTES.get(text[0])
    if closing and text.endswith(closing):
        return text[1:-1].strip()
    return text


def _collapse_duplicate_lines(text: str) -> str:
    seen: set[str] = set()
    kept: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            if kept and kept[-1] != "":
                kept.append("")
            continue
        key = _line_key(line)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        kept.append(line.strip())
    while kept and kept[-1] == "":
        kept.pop()
    while kept and kept[0] == "":
        kept.pop(0)
    return "\n".join(kept)


def _line_key(line: str) -> str:
    key = line.strip().lower().strip("\"'“”‘’")
    key = re.sub(r"^[\s.?!]+|[\s.?!]+$", "", key)
    return re.sub(r"\s+", " ", key).strip()


def _strip_filler_lol(text: str) -> str:
    clauses = re.split(r"(?<=[.!?])\s+", text)
    cleaned: list[str] = []
    for clause in clauses:
        match = _LOL_CLAUSE.match(clause)
        if not match:
            cleaned.append(clause)
            continue
        body = match.group("body").rstrip()
        if len(body.split()) >= 3:
            punct = (match.group("punct") or "").strip()
            cleaned.append(f"{body}{punct}".strip())
        else:
            cleaned.append(clause)
    return " ".join(part.strip() for part in cleaned if part.strip())


def _strip_single_sentence_period(text: str) -> str:
    stripped = text.rstrip()
    if stripped.endswith("..."):
        return stripped
    if len(re.findall(r"[.!?]", stripped)) == 1 and stripped.endswith("."):
        return stripped[:-1]
    return stripped

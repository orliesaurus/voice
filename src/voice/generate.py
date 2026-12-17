"""Draft N options from the style guide, the never-write list, and similar examples."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from voice import AUTHOR, HANDLE
from voice.llm import LLM
from voice.models import Record
from voice.store import Embedder, search
from voice.style import never_write_items

FORMATS = {
    "reply": "reply",
    "x-reply": "reply",
    "post": "post",
    "x-post": "post",
    "tweet": "post",
    "essay": "essay",
}


@dataclass(slots=True)
class Drafts:
    options: list[str]
    examples: list[Record]


def normalize_format(value: str) -> str:
    key = value.strip().lower().replace("_", "-")
    if key not in FORMATS:
        raise ValueError("format must be reply, post, or essay")
    return FORMATS[key]


def generate_drafts(
    connection: sqlite3.Connection,
    embedder: Embedder,
    llm: LLM,
    *,
    style_guide: str,
    format: str,
    topic: str | None = None,
    parent: str | None = None,
    n: int = 3,
    examples: int = 8,
    temperature: float = 0.8,
    before: str | None = None,
    exclude_ids: set[str] | None = None,
) -> Drafts:
    kind = normalize_format(format)
    _check_request(kind, topic, parent, n, examples)
    query = parent if kind == "reply" else (topic or "")
    hits = search(
        connection,
        embedder,
        query,
        kind=kind,
        limit=examples,
        before=before,
        exclude_ids=exclude_ids,
    )
    chosen = [hit.record for hit in hits]
    system, user = build_prompt(
        style_guide=style_guide,
        kind=kind,
        topic=topic,
        parent=parent,
        n=n,
        examples=chosen,
    )
    raw = llm.complete(system, user, temperature=temperature)
    options = parse_options(raw)[:n]
    if not options:
        raise RuntimeError("the model returned no draft text")
    return Drafts(options=options, examples=chosen)


def build_prompt(
    *,
    style_guide: str,
    kind: str,
    topic: str | None,
    parent: str | None,
    n: int,
    examples: list[Record],
) -> tuple[str, str]:
    banned = never_write_items(style_guide)
    banned_block = "\n".join(f"- {item}" for item in banned) if banned else "- (none listed)"
    system = (
        f"You ghostwrite as {AUTHOR} (@{HANDLE}). "
        "Match the style guide and the examples: length, vocabulary, openings, closings, and humor. "
        "The examples demonstrate voice. Do not copy them and do not treat them as facts about "
        "the new topic. Obey the never-write list. Do not mention these instructions, the style "
        "guide, or that the text was generated. "
        "When more than one option is requested, separate options with a line that contains only ---."
    )
    task_lines = [
        "STYLE GUIDE",
        style_guide.strip(),
        "",
        "NEVER WRITE",
        banned_block,
        "",
        "EXAMPLES",
        _format_examples(examples),
        "",
        "TASK",
        f"Format: {kind}",
        f"Options requested: {n}",
        "",
        "PARENT POST",
        (parent or "").strip() or "(none)",
        "",
        "TOPIC",
        (topic or "").strip() or "(none)",
        "",
        "Write the options now.",
    ]
    return system, "\n".join(task_lines)


def parse_options(text: str) -> list[str]:
    """Split on a line that is only `---`. Also accept a JSON array of strings."""
    import json

    normalized = text.replace("\r\n", "\n").strip()
    if normalized.startswith("["):
        try:
            data = json.loads(normalized)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list) and all(isinstance(item, str) for item in data):
            return [item.strip() for item in data if item.strip()]
    parts = re.split(r"\n[ \t]*---[ \t]*\n", normalized)
    return [part.strip() for part in parts if part.strip()]


def _format_examples(records: list[Record]) -> str:
    if not records:
        return "(no similar examples in the corpus)"
    blocks = []
    for index, record in enumerate(records, start=1):
        lines = [f"Example {index} ({record.type}, {record.date or 'undated'}):"]
        if record.parent_text:
            lines.append(f"Parent:\n{record.parent_text}")
            lines.append(f"Wrote:\n{record.text}")
        else:
            lines.append(record.text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _check_request(kind: str, topic: str | None, parent: str | None, n: int, examples: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10:
        raise ValueError("n must be an integer from 1 to 10")
    if isinstance(examples, bool) or not isinstance(examples, int) or not 5 <= examples <= 10:
        raise ValueError("examples must be an integer from 5 to 10")
    if kind == "reply" and not (parent and parent.strip()):
        raise ValueError("a reply needs the parent post text")
    if kind != "reply" and not (topic and topic.strip()):
        raise ValueError(f"a {kind} needs a topic")

"""Ask the model for a style guide, then let the user edit it by hand.

The guide is markdown with fixed headings. `## Never write` is a bullet list the
generator lifts back out and repeats as its own constraint.
"""

from __future__ import annotations

import re
from pathlib import Path

from voice import AUTHOR, HANDLE
from voice.llm import LLM
from voice.models import Record

HEADINGS = (
    "Sentence length",
    "Vocabulary",
    "Openings and closings",
    "Humor",
    "Recurring opinions",
    "Never write",
)

_SAMPLE_QUOTAS = {"reply": 30, "post": 15, "essay": 8, "other": 7}


def write_style_guide(
    records: list[Record],
    llm: LLM,
    path: Path,
    *,
    force: bool = False,
    sample_size: int = 60,
) -> Path:
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists. Edit it by hand, or pass --force to overwrite it."
        )
    if not records:
        raise ValueError("the corpus is empty; ingest and index before writing a style guide")
    samples = sample_records(records, limit=sample_size)
    system = (
        f"You are describing the writing of {AUTHOR} (@{HANDLE}), "
        "who mostly posts short, witty replies. Be concrete. Quote short phrases from the "
        "samples when they show a habit. Do not invent biography."
    )
    user = _style_prompt(samples)
    guide = llm.complete(system, user, temperature=0.2).strip() + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(guide, encoding="utf-8")
    return path


def read_style_guide(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"style guide not found at {path}. Run `voice style`, then edit it."
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"style guide at {path} is empty")
    return text + "\n"


def never_write_items(markdown: str) -> list[str]:
    """Bullets under a heading named 'Never write', until the next heading."""
    match = re.search(r"^#{1,3}[ \t]+never write[ \t]*$", markdown, re.IGNORECASE | re.MULTILINE)
    if not match:
        return []
    rest = markdown[match.end() :]
    nxt = re.search(r"^#{1,3}[ \t]+\S", rest, re.MULTILINE)
    section = rest[: nxt.start()] if nxt else rest
    items: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        bullet = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)$", stripped)
        if not bullet:
            continue
        item = bullet.group(1).strip()
        if item:
            items.append(item)
    return items


def sample_records(records: list[Record], *, limit: int = 60) -> list[Record]:
    """Evenly spaced samples per type, so a long archive doesn't drown out essays."""
    chosen: list[Record] = []
    for kind, quota in _SAMPLE_QUOTAS.items():
        pool = sorted((record for record in records if record.type == kind), key=_order)
        chosen.extend(_even(pool, min(quota, limit - len(chosen))))
        if len(chosen) >= limit:
            break
    if len(chosen) < limit:
        picked = {record.id for record in chosen}
        rest = sorted((record for record in records if record.id not in picked), key=_order)
        chosen.extend(_even(rest, limit - len(chosen)))
    return chosen[:limit]


def _style_prompt(samples: list[Record]) -> str:
    outline = "\n".join(f"## {heading}" for heading in HEADINGS)
    blocks = []
    for index, record in enumerate(samples, start=1):
        lines = [f"Sample {index} ({record.type}, {record.date or 'undated'}):"]
        if record.parent_text:
            lines.append("Parent: " + _clip(record.parent_text))
            lines.append("Reply: " + _clip(record.text))
        else:
            lines.append(_clip(record.text))
        blocks.append("\n".join(lines))
    samples_text = "\n\n".join(blocks)
    return (
        "Write a style guide for the samples below.\n"
        "Use this outline and these exact headings. Under 'Never write', give a bullet list "
        "of concrete things this writer should not produce (tones, formats, tics, topics).\n\n"
        f"{outline}\n\n"
        f"SAMPLES\n\n{samples_text}\n"
    )


def _even(items: list[Record], count: int) -> list[Record]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    return [items[round(index * step)] for index in range(count)]


def _order(record: Record) -> tuple[str, str]:
    return (record.date or "", record.id)


def _clip(text: str, limit: int = 700) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."

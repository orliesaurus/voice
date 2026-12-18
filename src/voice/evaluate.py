"""Time holdout of recent real replies, scored later by a human who can't see which is which.

Retrieval for each held-out parent uses only records dated before the earliest held-out
reply, so the real reply (and anything newer) cannot show up as an example.
"""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

from voice.embed import Embedder
from voice.generate import generate_drafts
from voice.llm import LLM
from voice.models import Record
from voice.store import load_records


def holdout_replies(records: list[Record], holdout_n: int) -> tuple[list[Record], str]:
    """Most recent dated replies that have parent text, leaving at least one older reply."""
    if holdout_n < 1:
        raise ValueError("holdout must be at least 1")
    replies = sorted(
        (
            record
            for record in records
            if record.type == "reply" and record.parent_text and record.date
        ),
        key=lambda record: (record.date or "", record.id),
    )
    if len(replies) < 2:
        skipped = _parentless_reply_count(records)
        raise ValueError(
            "need at least two dated replies with parent text for a time holdout "
            f"({skipped} replies have no parent text and were skipped)"
        )
    groups: list[list[Record]] = []
    for record in replies:
        if not groups or groups[-1][0].date != record.date:
            groups.append([record])
        else:
            groups[-1].append(record)
    if len(groups) < 2:
        raise ValueError("need at least two distinct reply timestamps for a time holdout")
    # Hold out whole timestamp groups from the newest backward. A sibling left
    # at the cutoff would be dropped by `date < cutoff` and the eval would
    # have no reply examples. Always keep the earliest group for retrieval.
    held_groups: list[list[Record]] = []
    count = 0
    for group in reversed(groups[1:]):
        if held_groups and count + len(group) > holdout_n:
            break
        held_groups.append(group)
        count += len(group)
    held = [record for group in reversed(held_groups) for record in group]
    cutoff = held[0].date
    if cutoff is None:
        raise ValueError("holdout reply is missing a date")
    return held, cutoff


def run_eval(
    connection: sqlite3.Connection,
    embedder: Embedder,
    llm: LLM,
    *,
    style_guide: str,
    out_dir: Path,
    holdout_n: int = 10,
    examples: int = 8,
    seed: int = 0,
    temperature: float = 0.7,
    mode: str = "multiturn",
    prefix_size: int = 144,
    retrieved: int = 6,
    depolish: bool = True,
    reasoning: bool | None = None,
) -> dict:
    records = load_records(connection)
    skipped_no_parent = _parentless_reply_count(records)
    held, cutoff = holdout_replies(records, holdout_n)
    excluded = {record.id for record in held}
    rng = random.Random(seed)
    items = []
    blocks = [
        "# Blind comparison",
        "",
        "Each item is a parent post and two replies, labeled A and B.",
        "One reply is from the corpus and one was drafted. The order is shuffled.",
        "Which side is real is recorded in `answer_key.json` in this folder.",
        "",
    ]
    for number, record in enumerate(held, start=1):
        drafted = generate_drafts(
            connection,
            embedder,
            llm,
            style_guide=style_guide,
            format="reply",
            parent=record.parent_text,
            n=1,
            examples=examples,
            temperature=temperature,
            before=cutoff,
            exclude_ids=excluded,
            mode=mode,
            prefix_size=prefix_size,
            retrieved=retrieved,
            depolish=depolish,
            reasoning=reasoning,
        )
        generated = drafted.options[0]
        if rng.random() < 0.5:
            slot_a, slot_b, real_side = record.text, generated, "A"
        else:
            slot_a, slot_b, real_side = generated, record.text, "B"
        blocks.append(f"## {number}")
        blocks.append("")
        blocks.append("**Parent**")
        blocks.append("")
        blocks.append(_quote(record.parent_text or ""))
        blocks.append("")
        blocks.append("**A**")
        blocks.append("")
        blocks.append(_quote(slot_a))
        blocks.append("")
        blocks.append("**B**")
        blocks.append("")
        blocks.append(_quote(slot_b))
        blocks.append("")
        items.append(
            {
                "item": number,
                "real": real_side,
                "record_id": record.id,
                "date": record.date,
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison = out_dir / "comparison.md"
    answer_key = out_dir / "answer_key.json"
    comparison.write_text("\n".join(blocks).rstrip() + "\n", encoding="utf-8")
    payload = {
        "seed": seed,
        "cutoff": cutoff,
        "holdout": len(items),
        "skipped_no_parent": skipped_no_parent,
        "items": items,
    }
    answer_key.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"comparison": comparison, "answer_key": answer_key, **payload}


def _parentless_reply_count(records: list[Record]) -> int:
    return sum(1 for record in records if record.type == "reply" and not record.parent_text)


def _quote(text: str) -> str:
    lines = text.splitlines() or [""]
    return "\n".join(f"> {line}" if line else ">" for line in lines)

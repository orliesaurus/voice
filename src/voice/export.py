"""Export parent-post -> real-reply pairs for a later LoRA run. This does not train anything."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from voice.ingest import is_before
from voice.models import Record
from voice.store import load_records


def export_pairs(
    connection: sqlite3.Connection,
    path: Path,
    *,
    before: str | None = None,
) -> dict[str, int]:
    """Write JSONL with `prompt` (parent) and `completion` (the real reply).

    Replies with no parent text are skipped first, so they are reported as missing
    a parent rather than as part of the time cutoff. `before` then drops replies
    dated on or after that ISO timestamp. Undated replies that have a parent are kept.
    """
    replies = [record for record in load_records(connection) if record.type == "reply"]
    kept: list[Record] = []
    skipped_cutoff = 0
    skipped_no_parent = 0
    for record in replies:
        if not record.parent_text or not record.text.strip():
            skipped_no_parent += 1
            continue
        if before is not None and not is_before(record.date, before):
            skipped_cutoff += 1
            continue
        kept.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in kept:
            row = {
                "prompt": record.parent_text,
                "completion": record.text,
                "id": record.id,
                "date": record.date,
                "source": record.source,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "exported": len(kept),
        "skipped_cutoff": skipped_cutoff,
        "skipped_no_parent": skipped_no_parent,
    }

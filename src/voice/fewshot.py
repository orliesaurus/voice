"""Fixed, length-stratified reply pairs for a cacheable multi-turn prompt.

The prefix does not depend on the post being answered, so repeated calls share
the same leading messages. A short retrieved tail is added after it.
"""

from __future__ import annotations

import sqlite3

from voice.ingest import is_before
from voice.models import Record
from voice.store import Embedder, load_records, search

PREFIX_SIZE = 144
RETRIEVED_PAIRS = 6

# Word counts of the reply itself, matching the shape of his real replies.
SHORT_MAX = 4
MID_MAX = 12


def select_multiturn_examples(
    connection: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    prefix_size: int = PREFIX_SIZE,
    retrieved: int = RETRIEVED_PAIRS,
    before: str | None = None,
    exclude_ids: set[str] | None = None,
) -> tuple[list[Record], list[Record]]:
    """Return (fixed prefix, retrieved tail). The two lists never share an id."""
    if prefix_size < 1:
        raise ValueError("prefix size must be at least 1")
    if retrieved < 0:
        raise ValueError("retrieved count cannot be negative")
    excluded = set(exclude_ids or ())
    pool = [
        record
        for record in load_records(connection)
        if _eligible(record, before=before, excluded=excluded)
    ]
    prefix = stratified_prefix(pool, prefix_size)
    prefix_ids = {record.id for record in prefix}
    if retrieved == 0 or not query.strip():
        return prefix, []
    hits = search(
        connection,
        embedder,
        query,
        kind="reply",
        limit=retrieved,
        before=before,
        exclude_ids=excluded | prefix_ids,
        with_parent=True,
    )
    tail = [hit.record for hit in hits if hit.record.id not in prefix_ids]
    return prefix, tail


def stratified_prefix(records: list[Record], size: int) -> list[Record]:
    """Take up to `size` pairs, mirroring the short/mid/long mix of `records`.

    Fewer records than `size` returns every eligible pair, in the same stable order.
    """
    if size < 1 or not records:
        return []
    buckets = {"short": [], "mid": [], "long": []}
    for record in records:
        buckets[_bucket(record.text)].append(record)
    for name in buckets:
        buckets[name].sort(key=lambda record: (record.date or "", record.id))
    counts = {name: len(items) for name, items in buckets.items()}
    total = sum(counts.values())
    if total <= size:
        allocation = counts
    else:
        allocation = _allocate(counts, size)
    chosen = {name: _even(buckets[name], allocation[name]) for name in ("short", "mid", "long")}
    merged: list[Record] = []
    index = 0
    while len(merged) < sum(allocation.values()):
        grew = False
        for name in ("short", "mid", "long"):
            if index < len(chosen[name]):
                merged.append(chosen[name][index])
                grew = True
        if not grew:
            break
        index += 1
    return merged


def _eligible(record: Record, *, before: str | None, excluded: set[str]) -> bool:
    if record.type != "reply" or not record.parent_text or not record.text.strip():
        return False
    if record.id in excluded:
        return False
    if before is not None and not is_before(record.date, before):
        return False
    return True


def _bucket(text: str) -> str:
    words = len(text.split())
    if words <= SHORT_MAX:
        return "short"
    if words <= MID_MAX:
        return "mid"
    return "long"


def _allocate(counts: dict[str, int], size: int) -> dict[str, int]:
    """Largest-remainder split so the prefix matches the corpus mix."""
    total = sum(counts.values())
    names = ("short", "mid", "long")
    raw = {name: size * counts[name] / total for name in names}
    allocation = {name: min(int(raw[name]), counts[name]) for name in names}
    leftover = size - sum(allocation.values())
    order = sorted(names, key=lambda name: (-(raw[name] - int(raw[name])), name))
    while leftover > 0:
        moved = False
        for name in order:
            if allocation[name] < counts[name]:
                allocation[name] += 1
                leftover -= 1
                moved = True
                if leftover == 0:
                    break
        if not moved:
            break
    return allocation


def _even(items: list[Record], count: int) -> list[Record]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    return [items[round(index * step)] for index in range(count)]

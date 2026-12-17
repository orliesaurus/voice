"""The one record shape every stage shares."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

TYPES = ("reply", "post", "essay", "other")


@dataclass(slots=True)
class Record:
    id: str
    type: str
    date: str | None
    length: int
    source: str
    text: str
    parent_text: str | None = None
    parent_id: str | None = None
    origin: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Record":
        kind = data["type"]
        if kind not in TYPES:
            raise ValueError(f"unknown type {kind!r}")
        return cls(
            id=str(data["id"]),
            type=kind,
            date=data.get("date") or None,
            length=int(data["length"]),
            source=str(data["source"]),
            text=str(data["text"]),
            parent_text=data.get("parent_text") or None,
            parent_id=(str(data["parent_id"]) if data.get("parent_id") else None),
            origin=data.get("origin") or None,
        )


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Record]:
    if not path.exists():
        raise FileNotFoundError(f"corpus not found at {path}")
    records: list[Record] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(Record.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid record ({exc})") from exc
    return records

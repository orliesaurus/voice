"""Blind eval holds out recent replies and does not feed them back as examples."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from guide_text import HOLDOUT_REPLIES, STYLE_GUIDE

from voice.embed import HashEmbedder
from voice.evaluate import run_eval
from voice.ingest import MapFetcher, ingest_path
from voice.models import write_jsonl
from voice.store import connect, index_corpus


class FakeLLM:
    def __init__(self) -> None:
        self.users: list[str] = []

    def complete(
        self,
        system: str,
        user: str = "",
        *,
        temperature: float = 0.7,
        messages: list | None = None,
        reasoning: bool | None = None,
    ) -> str:
        if messages:
            self.users.append("\n".join(message.get("content", "") for message in messages))
        else:
            self.users.append(user)
        return "drafted reply that is not in the corpus"


@pytest.fixture
def indexed(tmp_path: Path, fixtures: Path):
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, result.records)
    database = tmp_path / "voice.db"
    index_corpus(corpus, database, HashEmbedder())
    return database, {record.id: record for record in result.records}


def test_eval_writes_a_blind_comparison_and_a_separate_key(tmp_path: Path, indexed):
    database, records = indexed
    llm = FakeLLM()
    connection = connect(database)
    try:
        first = run_eval(
            connection,
            HashEmbedder(),
            llm,
            style_guide=STYLE_GUIDE,
            out_dir=tmp_path / "eval",
            holdout_n=2,
            examples=5,
            seed=0,
        )
        again = run_eval(
            connection,
            HashEmbedder(),
            llm,
            style_guide=STYLE_GUIDE,
            out_dir=tmp_path / "eval-again",
            holdout_n=2,
            examples=5,
            seed=0,
        )
    finally:
        connection.close()

    assert first["holdout"] == 2
    assert first["skipped_no_parent"] >= 1
    assert first["cutoff"].startswith("2024-05-01")
    assert [item["record_id"] for item in first["items"]] == [
        item["record_id"] for item in again["items"]
    ]
    assert [item["real"] for item in first["items"]] == [item["real"] for item in again["items"]]

    comparison = (tmp_path / "eval" / "comparison.md").read_text(encoding="utf-8")
    key = json.loads((tmp_path / "eval" / "answer_key.json").read_text(encoding="utf-8"))
    assert "answer_key.json" in comparison
    for held in HOLDOUT_REPLIES:
        assert held not in "\n".join(llm.users)
    for item in key["items"]:
        real = records[item["record_id"]]
        assert item["record_id"] not in comparison
        assert real.text in comparison
        assert "drafted reply that is not in the corpus" in comparison
        side = _slot(comparison, item["item"], item["real"])
        other = "B" if item["real"] == "A" else "A"
        assert side == real.text
        assert _slot(comparison, item["item"], other) == "drafted reply that is not in the corpus"
        assert real.parent_text in llm.users[item["item"] - 1]


def test_holdout_needs_two_dated_replies(tmp_path: Path):
    from voice.evaluate import holdout_replies
    from voice.models import Record

    only = [
        Record(
            id="x:1",
            type="reply",
            date="2024-01-01T00:00:00+00:00",
            length=1,
            source="t",
            text="hi",
            parent_text="parent",
        )
    ]
    with pytest.raises(ValueError, match="two dated"):
        holdout_replies(only, 1)


def test_holdout_keeps_an_earlier_group_when_timestamps_match():
    from voice.evaluate import holdout_replies
    from voice.models import Record

    def reply(name: str, date: str) -> Record:
        return Record(
            id=name,
            type="reply",
            date=date,
            length=len(name),
            source="note.md",
            text=name,
            parent_text=f"parent of {name}",
        )

    same_day = "2024-06-01T00:00:00+00:00"
    earlier = "2024-05-01T00:00:00+00:00"
    records = [reply("early", earlier), reply("noon-a", same_day), reply("noon-b", same_day)]
    held, cutoff = holdout_replies(records, 1)
    assert cutoff == same_day
    assert {record.id for record in held} == {"noon-a", "noon-b"}
    assert earlier < cutoff

    with pytest.raises(ValueError, match="distinct"):
        holdout_replies([reply("a", same_day), reply("b", same_day)], 1)


def _slot(comparison: str, item: int, side: str) -> str:
    section = comparison.split(f"## {item}")[1].split("\n## ")[0]
    chunk = section.split(f"**{side}**")[1]
    if "**" in chunk:
        chunk = chunk.split("**")[0]
    lines = []
    for line in chunk.splitlines():
        if line.startswith("> "):
            lines.append(line[2:])
        elif line == ">":
            lines.append("")
    return "\n".join(lines).strip()

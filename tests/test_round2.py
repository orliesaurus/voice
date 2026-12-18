"""Round 2: HTML entities, cache-only ingest, parent-only search, reply prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice.cli import main
from voice.embed import HashEmbedder
from voice.generate import PLAIN_REPLY_SLOTS, generate_drafts
from voice.ingest import ingest_path, normalize_status_text
from voice.models import Record, write_jsonl
from voice.store import connect, index_corpus, search

STYLE = """# Style guide

## Never write
- hashtags
"""


class FakeLLM:
    def __init__(self) -> None:
        self.systems: list[str] = []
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
        self.systems.append(system)
        self.users.append(user)
        return "A short reply."


def test_normalize_status_text_unescapes_html_entities():
    assert normalize_status_text("a &amp; b &gt; c &lt; d") == "a & b > c < d"
    assert normalize_status_text("@ada fish &amp; chips &gt; soup") == "fish & chips > soup"


def test_ingest_unescapes_archive_text(tmp_path: Path):
    archive = tmp_path / "tweets.js"
    archive.write_text(
        "window.YTD.tweets.part0 = ["
        '{"tweet": {"retweeted": false, "id_str": "11",'
        ' "created_at": "Mon Jan 01 12:00:00 +0000 2024",'
        ' "full_text": "left &lt; right &amp; center &gt; none"}}]',
        encoding="utf-8",
    )
    result = ingest_path(archive)
    assert result.records[0].text == "left < right & center > none"


def test_parent_cache_applies_without_fetch_or_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    csv_path = tmp_path / "tweets.csv"
    csv_path.write_text(
        "created_at_utc,id,source,text\n"
        "2024-06-01T12:00:00+00:00,42,Timeline,@ada left &amp; right &gt; center\n",
        encoding="utf-8",
    )
    cache = tmp_path / "parents.json"
    cache.write_text(
        json.dumps({"42": {"parent_id": "7", "parent_text": "fish &amp; chips &lt; soup"}}),
        encoding="utf-8",
    )
    output = tmp_path / "corpus.jsonl"
    assert (
        main(
            [
                "ingest",
                str(csv_path),
                "-o",
                str(output),
                "--parent-cache",
                str(cache),
            ]
        )
        == 0
    )
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["text"] == "left & right > center"
    assert row["parent_text"] == "fish & chips < soup"
    assert row["parent_id"] == "7"
    assert "X_BEARER_TOKEN" not in capsys.readouterr().err


def _index(tmp_path: Path, records: list[Record]) -> Path:
    corpus = tmp_path / "corpus.jsonl"
    database = tmp_path / "voice.db"
    write_jsonl(corpus, records)
    index_corpus(corpus, database, HashEmbedder())
    return database


def test_search_with_parent_skips_replies_that_have_no_parent(tmp_path: Path):
    database = _index(
        tmp_path,
        [
            Record(
                id="x:1",
                type="reply",
                date="2024-01-01T00:00:00+00:00",
                length=10,
                source="t",
                text="ocean waves at dawn",
                parent_text="look at the ocean",
                parent_id="9",
            ),
            Record(
                id="x:2",
                type="reply",
                date="2024-01-02T00:00:00+00:00",
                length=10,
                source="t",
                text="ocean waves again and again",
            ),
        ],
    )
    connection = connect(database)
    try:
        hits = search(
            connection,
            HashEmbedder(),
            "ocean waves",
            kind="reply",
            limit=5,
            with_parent=True,
        )
    finally:
        connection.close()
    assert [hit.record.id for hit in hits] == ["x:1"]
    assert hits[0].record.parent_text == "look at the ocean"


def test_reply_drafts_lead_with_parent_pairs(tmp_path: Path):
    pairs = [
        Record(
            id=f"x:p{index}",
            type="reply",
            date=f"2024-02-0{index}T00:00:00+00:00",
            length=10,
            source="t",
            text=f"pair reply {index} about the harbor",
            parent_text=f"cardboard moon over the harbor number {index}",
            parent_id=str(index),
        )
        for index in range(1, 4)
    ]
    plain = [
        Record(
            id=f"x:n{index}",
            type="reply",
            date=f"2024-03-0{index}T00:00:00+00:00",
            length=10,
            source="t",
            text="cardboard moon over the harbor exactly tonight",
        )
        for index in range(1, 4)
    ]
    database = _index(tmp_path, pairs + plain)
    llm = FakeLLM()
    connection = connect(database)
    try:
        drafts = generate_drafts(
            connection,
            HashEmbedder(),
            llm,
            style_guide=STYLE,
            format="reply",
            parent="cardboard moon over the harbor tonight",
            n=1,
            examples=5,
            mode="single",
        )
    finally:
        connection.close()
    lead = max(5 - PLAIN_REPLY_SLOTS, 1)
    assert all(record.parent_text for record in drafts.examples[:lead])
    assert any(record.parent_text is None for record in drafts.examples[lead:])
    prompt = llm.users[0]
    system = llm.systems[0]
    assert "Parent:" in prompt
    assert "Reply:" in prompt
    assert "Wrote:" not in prompt
    assert "undated" not in prompt
    assert "Example 1 (reply):" in prompt
    assert "Reply rules:" in system
    assert "36 characters" in system
    assert "about 20-70 characters" in prompt

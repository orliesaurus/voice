"""Drafts: the prompt carries the guide, the ban list, and same-type examples."""

from __future__ import annotations

from pathlib import Path

import pytest
from guide_text import STYLE_GUIDE

from voice.embed import HashEmbedder
from voice.generate import generate_drafts, parse_options
from voice.ingest import MapFetcher, ingest_path
from voice.models import write_jsonl
from voice.store import connect, index_corpus


class FakeLLM:
    def __init__(self, n: int = 3) -> None:
        self.n = n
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
        self.users.append(user)
        return "\n---\n".join(f"option {index}" for index in range(1, self.n + 1))


@pytest.fixture
def connection(tmp_path: Path, fixtures: Path):
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, result.records)
    database = tmp_path / "voice.db"
    index_corpus(corpus, database, HashEmbedder())
    handle = connect(database)
    try:
        yield handle
    finally:
        handle.close()


def test_parse_options_splits_on_rule_or_json():
    assert parse_options("one\n---\ntwo") == ["one", "two"]
    assert parse_options('["a", "b"]') == ["a", "b"]


def test_reply_prompt_includes_guide_bans_and_examples(connection):
    llm = FakeLLM(n=3)
    drafts = generate_drafts(
        connection,
        HashEmbedder(),
        llm,
        style_guide=STYLE_GUIDE,
        format="x-reply",
        parent="the meeting could have been an email",
        n=2,
        examples=5,
        mode="single",
    )
    assert drafts.options == ["option 1", "option 2"]
    assert all(record.type == "reply" for record in drafts.examples)
    prompt = llm.users[0]
    assert "Short. One or two sentences" in prompt
    assert "- hashtags" in prompt
    assert "PARENT POST" in prompt
    assert "the meeting could have been an email" in prompt
    assert "Options requested: 2" in prompt
    assert "Example 1 (reply):" in prompt
    assert "Wrote:" not in prompt
    assert "undated" not in prompt
    assert "Parent:" in prompt
    assert "Reply:" in prompt
    assert "engagement bait" not in drafts.options[0]


def test_reply_requires_a_parent_and_post_requires_a_topic(connection):
    llm = FakeLLM()
    with pytest.raises(ValueError, match="parent"):
        generate_drafts(
            connection,
            HashEmbedder(),
            llm,
            style_guide=STYLE_GUIDE,
            format="reply",
            n=1,
            examples=5,
            mode="single",
        )
    with pytest.raises(ValueError, match="topic"):
        generate_drafts(
            connection,
            HashEmbedder(),
            llm,
            style_guide=STYLE_GUIDE,
            format="post",
            n=1,
            examples=5,
            mode="single",
        )
    drafts = generate_drafts(
        connection,
        HashEmbedder(),
        llm,
        style_guide=STYLE_GUIDE,
        format="essay",
        topic="leaving a party early",
        n=1,
        examples=5,
        mode="single",
    )
    assert drafts.options == ["option 1"]
    assert all(record.type == "essay" for record in drafts.examples)

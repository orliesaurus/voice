"""Hybrid retrieval: FTS5, sqlite-vec, and reciprocal rank fusion."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice.embed import HashEmbedder
from voice.ingest import MapFetcher, ingest_path
from voice.models import write_jsonl
from voice.store import (
    connect,
    index_corpus,
    load_records,
    reciprocal_rank_fusion,
    search,
)


@pytest.fixture
def db_path(tmp_path: Path, fixtures: Path) -> Path:
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, result.records)
    database = tmp_path / "voice.db"
    index_corpus(corpus, database, HashEmbedder())
    return database


def test_bge_small_is_a_known_fastembed_model():
    from fastembed import TextEmbedding

    from voice.embed import BGE_MODEL

    assert TextEmbedding.get_embedding_size(BGE_MODEL) == 384


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b"], ["a", "c"]])
    assert fused[0][0] == "a"
    assert {doc_id for doc_id, _score in fused} == {"a", "b", "c"}
    only_second = reciprocal_rank_fusion([["a"], ["b", "a"]])
    assert dict(only_second)["a"] > dict(only_second)["b"]


def test_hybrid_search_filters_by_type_and_date(db_path: Path):
    connection = connect(db_path)
    try:
        posts = search(connection, HashEmbedder(), "coffee personality", kind="post", limit=5)
        assert posts[0].record.id == "x:100"
        assert all(hit.record.type == "post" for hit in posts)

        replies = search(
            connection,
            HashEmbedder(),
            "the meeting could have been an email",
            kind="reply",
            limit=5,
        )
        assert replies[0].record.id == "x:103"
        assert all(hit.record.type == "reply" for hit in replies)

        punctuation = search(connection, HashEmbedder(), "thoughts on punctuation", kind="reply")
        assert punctuation[0].record.id == "x:110"

        essays = search(connection, HashEmbedder(), "leaving a party early", kind="essay", limit=5)
        assert essays
        assert all(hit.record.type == "essay" for hit in essays)

        held_back = search(
            connection,
            HashEmbedder(),
            "thoughts on punctuation",
            kind="reply",
            before="2024-05-01T12:00:00+00:00",
        )
        ids = {hit.record.id for hit in held_back}
        assert "x:109" not in ids
        assert "x:110" not in ids

        stored = {record.id: record for record in load_records(connection)}
        assert stored["x:102"].parent_text.startswith("coffee is a personality")
    finally:
        connection.close()


def test_embedder_mismatch_is_rejected(db_path: Path):
    other = HashEmbedder()
    other.name = "other"
    connection = connect(db_path)
    try:
        with pytest.raises(RuntimeError, match="built with"):
            search(connection, other, "coffee", kind="post", limit=3)
    finally:
        connection.close()

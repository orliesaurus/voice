"""Tweet CSV export: header detection, cleanup, and resumable parent lookup."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import pytest

from voice.cli import main
from voice.embed import HashEmbedder
from voice.ingest import XApiParentFetcher, ingest_path
from voice.models import write_jsonl
from voice.store import connect, index_corpus, search


def _by_id(result):
    return {record.id: record for record in result.records}


def test_csv_classifies_replies_and_drops_noise(fixtures: Path):
    result = ingest_path(fixtures / "csv" / "tweets.csv")
    records = _by_id(result)

    post = records["x:9001"]
    assert post.type == "post"
    assert post.text == "Best party in town is here right now"
    assert "t.co" not in post.text
    assert post.origin == "Timeline"
    assert post.date.startswith("2026-12-12")
    assert post.parent_text is None
    assert post.length == len(post.text)

    reply = records["x:9002"]
    assert reply.type == "reply"
    assert reply.text == "I don't think that's how it went down"
    assert reply.parent_text is None
    assert reply.parent_id is None

    two_handles = records["x:9003"]
    assert two_handles.type == "reply"
    assert two_handles.text == "this one has a comma, and then more"

    multiline = records["x:9004"]
    assert multiline.type == "reply"
    assert multiline.origin == "Search"
    assert "sure, but" in multiline.text
    assert "only if it stays short" in multiline.text

    other = records["x:9009"]
    assert other.type == "post"
    assert other.origin == "OtherApp"
    assert other.text == "A plain post with no link"

    assert "x:9005" not in records
    assert "x:9006" not in records
    assert "x:9007" not in records
    assert "x:9008" not in records
    assert result.skipped_retweets == 1
    assert result.skipped_empty == 3
    assert result.unresolved_parents == 3


def test_csv_inside_a_zip(fixtures: Path, tmp_path: Path):
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(fixtures / "csv" / "tweets.csv", "tweets.csv")
    zipped = ingest_path(archive)
    direct = ingest_path(fixtures / "csv" / "tweets.csv")
    assert {record.id for record in zipped.records} == {record.id for record in direct.records}


def test_other_csv_headers_are_skipped(tmp_path: Path):
    path = tmp_path / "notes.csv"
    path.write_text("name,notes\nAda,hello\n", encoding="utf-8")
    result = ingest_path(path)
    assert result.records == []
    assert result.warnings


def test_parent_lookup_is_resumable_across_rate_limits(fixtures: Path, tmp_path: Path):
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["ids"]
        requested.append(ids)
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.url.params["expansions"] == "referenced_tweets.id"
        if ids == "9002":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "9002",
                            "text": "@someone I don't think that's how it went down",
                            "referenced_tweets": [{"type": "replied_to", "id": "42"}],
                        }
                    ],
                    "includes": {"tweets": [{"id": "42", "text": "the post they answered"}]},
                },
            )
        return httpx.Response(
            429,
            headers={"x-rate-limit-reset": "9999999999"},
            json={"title": "Too Many Requests"},
        )

    cache = tmp_path / "parent_cache.json"
    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = XApiParentFetcher(
        "test-token",
        client=client,
        batch_size=1,
        max_rate_limit_retries=0,
        sleep=lambda _seconds: None,
        now=lambda: 0,
    )
    first = ingest_path(fixtures / "csv" / "tweets.csv", parent_fetcher=fetcher, parent_cache=cache)
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved["9002"]["parent_text"] == "the post they answered"
    assert saved["9002"]["parent_id"] == "42"
    assert "9003" not in saved
    assert _by_id(first)["x:9002"].parent_text == "the post they answered"
    assert any("rate limit" in warning for warning in first.warnings)

    requested.clear()

    def resume(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["ids"]
        requested.append(ids)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": ids,
                        "referenced_tweets": [{"type": "replied_to", "id": "77"}],
                    }
                ],
                "includes": {"tweets": [{"id": "77", "text": "the other parent"}]},
            },
        )

    second_fetcher = XApiParentFetcher(
        "test-token",
        client=httpx.Client(transport=httpx.MockTransport(resume)),
        batch_size=1,
        max_rate_limit_retries=0,
        now=lambda: 0,
    )
    second = ingest_path(
        fixtures / "csv" / "tweets.csv", parent_fetcher=second_fetcher, parent_cache=cache
    )
    assert "9002" not in requested
    assert "9003" in requested
    assert "9004" in requested
    records = _by_id(second)
    assert records["x:9002"].parent_text == "the post they answered"
    assert records["x:9003"].parent_text == "the other parent"
    assert records["x:9004"].parent_text == "the other parent"


def test_rate_limit_wait_uses_retry_after():
    calls = {"n": 0}
    slept: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, json={})
        return httpx.Response(200, json={"data": [{"id": "7", "text": "parent from the api"}]})

    fetcher = XApiParentFetcher(
        "test-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_rate_limit_retries=1,
        sleep=slept.append,
        now=lambda: 0,
    )
    assert fetcher.fetch(["7"]) == {"7": "parent from the api"}
    assert slept == [2.0]


def test_parentless_replies_stay_searchable_and_are_skipped_later(
    fixtures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    result = ingest_path(fixtures / "csv" / "tweets.csv")
    corpus = tmp_path / "corpus.jsonl"
    database = tmp_path / "voice.db"
    write_jsonl(corpus, result.records)
    index_corpus(corpus, database, HashEmbedder())
    connection = connect(database)
    try:
        hits = search(
            connection, HashEmbedder(), "don't think that's how it went down", kind="reply"
        )
    finally:
        connection.close()
    assert hits[0].record.id == "x:9002"
    assert hits[0].record.parent_text is None

    pairs = tmp_path / "pairs.jsonl"
    assert main(["export-pairs", "--db", str(database), "-o", str(pairs)]) == 0
    message = capsys.readouterr().out
    assert "no parent text" in message
    assert "style examples" in message
    assert pairs.read_text(encoding="utf-8") == ""

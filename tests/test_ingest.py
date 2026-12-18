"""Ingest: X archive, prose files, zip, and the optional parent fetcher."""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx
import pytest

from voice.ingest import (
    MapFetcher,
    XApiParentFetcher,
    ingest_path,
    parse_date,
)


def _by_id(result):
    return {record.id: record for record in result.records}


def test_x_archive_normalizes_replies_and_drops_retweets(fixtures: Path):
    result = ingest_path(
        fixtures / "archive", parent_fetcher=MapFetcher.from_file(fixtures / "parents.json")
    )
    records = _by_id(result)

    assert result.skipped_retweets == 2
    assert "x:101" not in records
    assert "x:111" not in records
    assert result.unresolved_parents == 1
    assert "window.YTD" not in " ".join(record.text for record in result.records)

    coffee = records["x:100"]
    assert coffee.type == "post"
    assert coffee.date.startswith("2024-01-01")
    assert coffee.source.endswith("tweets.js")
    assert coffee.length == len(coffee.text)
    assert coffee.parent_text is None

    reply = records["x:102"]
    assert reply.type == "reply"
    assert reply.parent_id == "100"
    assert reply.parent_text == coffee.text

    across_parts = records["x:120"]
    assert across_parts.parent_text == coffee.text
    assert across_parts.source.endswith("tweets-part1.js")

    external = records["x:103"]
    assert external.parent_text == "the meeting could have been an email"
    assert records["x:130"].parent_text is None
    assert records["x:130"].type == "reply"

    long_post = records["x:112"]
    assert long_post.text.startswith("the full long post")
    assert long_post.text != "short truncated"


def test_prose_types_and_html_stripping(fixtures: Path):
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    records = _by_id(result)
    prose = [record for record in result.records if record.id.startswith("file:")]
    by_source = {record.source: record for record in prose}

    note = by_source["prose/note.md"]
    assert note.type == "reply"
    assert note.parent_text == "do you actually like meetings"
    assert note.text == "only the ones that end."
    assert note.date.startswith("2024-01-15")

    essay = by_source["prose/essay.md"]
    assert essay.type == "essay"
    assert "The coat is the whole opinion." in essay.text
    assert "date:" not in essay.text

    short = by_source["prose/short.txt"]
    assert short.type == "post"
    assert short.date is None

    page = by_source["prose/page.html"]
    assert "parking meters are a toll on remembering." in page.text
    assert "alert" not in page.text
    assert "color: red" not in page.text
    assert "ignored title" not in page.text
    assert records  # corpus is non-empty


def test_single_archive_file_and_nested_tweet(tmp_path: Path):
    nested = tmp_path / "tweets.js"
    nested.write_text(
        "window.YTD.tweets.part0 = ["
        '{"tweet": {"tweet": {"retweeted": false, "id_str": "7",'
        ' "created_at": "Mon Jan 01 00:00:00 +0000 2024",'
        ' "full_text": "nested tweet text"}}}]',
        encoding="utf-8",
    )
    result = ingest_path(nested)
    assert [record.text for record in result.records] == ["nested tweet text"]
    assert result.records[0].id == "x:7"


def test_zip_matches_directory_and_rejects_zip_slip(fixtures: Path, tmp_path: Path):
    direct = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    archive = tmp_path / "writing.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in fixtures.rglob("*"):
            if path.is_file():
                handle.write(path, path.relative_to(fixtures).as_posix())
    zipped = ingest_path(archive, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    assert {record.id for record in zipped.records} == {record.id for record in direct.records}

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as handle:
        handle.writestr("../outside.txt", "nope")
    with pytest.raises(ValueError, match="unsafe path"):
        ingest_path(bad)


def test_docx_and_pdf(tmp_path: Path):
    import docx

    document = docx.Document()
    document.add_paragraph("Docx sentence about quiet trains.")
    document.save(tmp_path / "note.docx")
    _write_pdf(tmp_path / "note.pdf", "Pdf sentence about quiet trains.")

    result = ingest_path(tmp_path)
    texts = " ".join(record.text for record in result.records)
    assert "Docx sentence about quiet trains." in texts
    assert "Pdf sentence about quiet trains." in texts


def test_x_api_parent_fetcher_reads_text():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.url.params["ids"] == "999"
        return httpx.Response(
            200,
            json={
                "data": [{"id": "999", "text": "parent from the api", "note_tweet": {"text": ""}}]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = XApiParentFetcher("test-token", client=client)
    assert fetcher.fetch(["999"]) == {"999": "parent from the api"}


def test_x_api_prefers_longer_note():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "5",
                        "text": "short",
                        "note_tweet": {"text": "the longer note text from the api"},
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetcher = XApiParentFetcher("test-token", client=client)
    assert fetcher.fetch(["5"])["5"] == "the longer note text from the api"


def test_parse_date_formats():
    assert parse_date("Wed May 01 12:00:00 +0000 2024") == "2024-05-01T12:00:00+00:00"
    assert parse_date("2024-01-15") == "2024-01-15T00:00:00+00:00"
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_parse_date_normalizes_offsets_to_utc():
    earlier = parse_date("2024-01-01T04:00:00+00:00")
    later = parse_date("2024-01-01T00:30:00-05:00")
    assert earlier == "2024-01-01T04:00:00+00:00"
    assert later == "2024-01-01T05:30:00+00:00"
    assert later > earlier
    assert parse_date("2024-01-01T04:00:00Z") == earlier


def test_missing_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ingest_path(tmp_path / "nope")


def test_archive_strips_handles_and_tco_links(tmp_path: Path):
    archive = tmp_path / "tweets.js"
    archive.write_text(
        "window.YTD.tweets.part0 = ["
        '{"tweet": {"retweeted": false, "id_str": "50",'
        ' "created_at": "Mon Jan 01 12:00:00 +0000 2024",'
        ' "full_text": "@someone only the punchline https://t.co/zzzz",'
        ' "in_reply_to_status_id_str": "49"}},'
        '{"tweet": {"retweeted": false, "id_str": "51",'
        ' "created_at": "Mon Jan 01 13:00:00 +0000 2024",'
        ' "full_text": "https://t.co/onlylink"}}]',
        encoding="utf-8",
    )
    result = ingest_path(archive)
    records = _by_id(result)
    assert records["x:50"].text == "only the punchline"
    assert records["x:50"].type == "reply"
    assert "x:51" not in records
    assert result.skipped_empty == 1


def _write_pdf(path: Path, text: str) -> None:
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 24 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Length "
        + str(len(stream)).encode()
        + b" >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    blob = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(blob))
        blob.extend(obj)
    xref = len(blob)
    blob.extend(f"xref\n0 {len(offsets)}\n".encode())
    blob.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        blob.extend(f"{offset:010d} 00000 n \n".encode())
    blob.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(blob))

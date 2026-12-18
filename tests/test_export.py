"""Prompt/completion export for a later LoRA run."""

from __future__ import annotations

import json
from pathlib import Path

from voice.embed import HashEmbedder
from voice.export import export_pairs
from voice.ingest import MapFetcher, ingest_path
from voice.models import Record, write_jsonl
from voice.store import connect, index_corpus


def test_export_pairs_and_cutoff(tmp_path: Path, fixtures: Path):
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, result.records)
    database = tmp_path / "voice.db"
    index_corpus(corpus, database, HashEmbedder())
    connection = connect(database)
    try:
        all_pairs = tmp_path / "all.jsonl"
        counts = export_pairs(connection, all_pairs)
        rows = [
            json.loads(line) for line in all_pairs.read_text(encoding="utf-8").splitlines() if line
        ]
        by_id = {row["id"]: row for row in rows}
        assert counts["exported"] == len(rows)
        assert by_id["x:103"]["prompt"] == "the meeting could have been an email"
        assert by_id["x:103"]["completion"] == "the meeting could have been a sentence"
        assert "x:130" not in by_id
        assert counts["skipped_no_parent"] >= 1

        cutoff = "2024-05-01T12:00:00+00:00"
        held_out = tmp_path / "train.jsonl"
        trimmed = export_pairs(connection, held_out, before=cutoff)
        train_ids = {
            json.loads(line)["id"]
            for line in held_out.read_text(encoding="utf-8").splitlines()
            if line
        }
        assert "x:109" not in train_ids
        assert "x:110" not in train_ids
        assert "x:103" in train_ids
        assert trimmed["skipped_cutoff"] == 2
    finally:
        connection.close()


def test_export_cutoff_treats_z_and_offset_as_the_same_instant(tmp_path: Path):
    records = [
        Record(
            id="x:early",
            type="reply",
            date="2024-05-01T11:00:00+00:00",
            length=5,
            source="t",
            text="earlier",
            parent_text="parent early",
        ),
        Record(
            id="x:same",
            type="reply",
            date="2024-05-01T12:00:00+00:00",
            length=4,
            source="t",
            text="same",
            parent_text="parent same",
        ),
    ]
    corpus = tmp_path / "corpus.jsonl"
    database = tmp_path / "voice.db"
    write_jsonl(corpus, records)
    index_corpus(corpus, database, HashEmbedder())
    connection = connect(database)
    try:
        output = tmp_path / "pairs.jsonl"
        counts = export_pairs(connection, output, before="2024-05-01T12:00:00Z")
    finally:
        connection.close()
    ids = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines()}
    assert ids == {"x:early"}
    assert counts["skipped_cutoff"] == 1

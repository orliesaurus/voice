"""Style guide sampling, the never-write list, and overwrite protection."""

from __future__ import annotations

from pathlib import Path

import pytest
from guide_text import STYLE_GUIDE

from voice.ingest import MapFetcher, ingest_path
from voice.style import never_write_items, sample_records, write_style_guide


class FakeLLM:
    def __init__(self, text: str = STYLE_GUIDE) -> None:
        self.text = text
        self.calls: list[tuple[str, str, float]] = []

    def complete(self, system: str, user: str, *, temperature: float = 0.7) -> str:
        self.calls.append((system, user, temperature))
        return self.text


def _records(fixtures: Path):
    return ingest_path(
        fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json")
    ).records


def test_never_write_stops_at_the_next_heading():
    items = never_write_items(STYLE_GUIDE)
    assert items == ["hashtags", "emoji", "engagement bait"]
    assert never_write_items("no such section") == []


def test_style_command_samples_and_refuses_to_clobber(tmp_path: Path, fixtures: Path):
    records = _records(fixtures)
    sampled = sample_records(records, limit=10)
    assert sampled
    assert len(sampled) <= 10

    llm = FakeLLM()
    path = tmp_path / "style_guide.md"
    write_style_guide(records, llm, path)
    assert path.read_text(encoding="utf-8") == STYLE_GUIDE
    system, user, temperature = llm.calls[0]
    assert "orlie" in system
    assert user.startswith("Write a style guide")
    assert "## Never write" in user
    assert "coffee is a personality" in user
    assert temperature == 0.2

    with pytest.raises(FileExistsError):
        write_style_guide(records, llm, path)

    write_style_guide(records, FakeLLM("replaced\n"), path, force=True)
    assert path.read_text(encoding="utf-8") == "replaced\n"

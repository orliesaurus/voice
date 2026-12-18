"""The MCP tool is the same writer, reached through the official Python SDK."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from guide_text import STYLE_GUIDE
from mcp.server.mcpserver.exceptions import ToolError

from voice.embed import HashEmbedder
from voice.ingest import MapFetcher, ingest_path
from voice.models import write_jsonl
from voice.store import index_corpus


class FakeLLM:
    def complete(
        self,
        system: str,
        user: str = "",
        *,
        temperature: float = 0.7,
        messages: list | None = None,
        reasoning: bool | None = None,
    ) -> str:
        text = user
        if messages:
            text = "\n".join(message.get("content", "") for message in messages)
        assert text.strip()
        return "mcp draft one\n---\nmcp draft two"


def test_tool_is_registered_and_drafts(
    tmp_path: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch
):
    result = ingest_path(fixtures, parent_fetcher=MapFetcher.from_file(fixtures / "parents.json"))
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, result.records)
    database = tmp_path / "voice.db"
    index_corpus(corpus, database, HashEmbedder())
    guide = tmp_path / "style_guide.md"
    guide.write_text(STYLE_GUIDE, encoding="utf-8")
    monkeypatch.setenv("VOICE_DB", str(database))
    monkeypatch.setenv("VOICE_STYLE_GUIDE", str(guide))
    monkeypatch.setattr("voice.mcp_server.llm_from_env", lambda: FakeLLM())

    from voice.mcp_server import mcp

    tools = asyncio.run(mcp.list_tools())
    assert [tool.name for tool in tools] == ["write_like_orlie"]
    description = tools[0].description or ""
    assert "orlie" in description

    response = asyncio.run(
        mcp.call_tool(
            "write_like_orlie",
            {"text": "the meeting could have been an email", "format": "reply", "n": 2},
        )
    )
    rendered = _render(response)
    assert "mcp draft one" in rendered
    assert "mcp draft two" in rendered

    with pytest.raises(ToolError):
        asyncio.run(mcp.call_tool("write_like_orlie", {"text": "hi", "format": "sonnet", "n": 1}))


def test_voice_mcp_loads_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env"
    env_file.write_text("VOICE_LLM_MODEL=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VOICE_LLM_MODEL", raising=False)
    monkeypatch.setattr("voice.mcp_server.mcp.run", lambda *args, **kwargs: None)
    from voice.mcp_server import main

    main()
    assert os.environ["VOICE_LLM_MODEL"] == "from-dotenv"


def _render(response: object) -> str:
    content = getattr(response, "content", None) or []
    parts = [getattr(block, "text", "") for block in content]
    structured = getattr(response, "structured_content", None)
    if isinstance(structured, str):
        parts.append(structured)
    elif isinstance(structured, dict):
        parts.append(str(structured))
    return "\n".join(part for part in parts if part)

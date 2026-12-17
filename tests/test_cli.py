"""CLI end to end on the fixture corpus. The LLM is a local fake server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from guide_text import HOLDOUT_REPLIES, STYLE_GUIDE

from voice.cli import main


class Handler(BaseHTTPRequestHandler):
    prompts: list[str] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        user = body["messages"][-1]["content"]
        Handler.prompts.append(user)
        if user.startswith("Write a style guide"):
            content = STYLE_GUIDE
        else:
            import re

            match = re.search(r"Options requested: (\d+)", user)
            count = int(match.group(1)) if match else 1
            content = "\n---\n".join(
                f"drafted line {index} that nobody wrote" for index in range(1, count + 1)
            )
        payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format: str, *_args) -> None:
        return


@pytest.fixture
def llm_server(monkeypatch: pytest.MonkeyPatch):
    Handler.prompts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    monkeypatch.setenv("VOICE_LLM_BASE_URL", f"http://{host}:{port}/v1")
    monkeypatch.setenv("VOICE_LLM_API_KEY", "test-key")
    monkeypatch.setenv("VOICE_LLM_MODEL", "mock")
    try:
        yield server
    finally:
        server.shutdown()


def test_help_lists_commands():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_cli_on_the_fixture(
    tmp_path: Path, fixtures: Path, llm_server, capsys: pytest.CaptureFixture[str]
):
    corpus = tmp_path / "corpus.jsonl"
    database = tmp_path / "voice.db"
    guide = tmp_path / "style_guide.md"
    out = tmp_path / "eval"
    pairs = tmp_path / "pairs.jsonl"

    assert (
        main(
            [
                "ingest",
                str(fixtures),
                "-o",
                str(corpus),
                "--parents",
                str(fixtures / "parents.json"),
            ]
        )
        == 0
    )
    assert main(["index", str(corpus), "--db", str(database), "--embedder", "hash"]) == 0
    assert main(["style", "--db", str(database), "--style-guide", str(guide)]) == 0
    assert "Never write" in guide.read_text(encoding="utf-8")

    assert (
        main(
            [
                "write",
                "--format",
                "reply",
                "--parent",
                "what should we ship",
                "-n",
                "2",
                "--examples",
                "5",
                "--db",
                str(database),
                "--style-guide",
                str(guide),
            ]
        )
        == 0
    )
    written = capsys.readouterr().out
    assert "drafted line 1 that nobody wrote" in written
    assert "drafted line 2 that nobody wrote" in written
    assert "\n---\n" in written

    assert (
        main(
            [
                "eval",
                "--holdout",
                "2",
                "--examples",
                "5",
                "--seed",
                "1",
                "--db",
                str(database),
                "--style-guide",
                str(guide),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    comparison = (out / "comparison.md").read_text(encoding="utf-8")
    key = json.loads((out / "answer_key.json").read_text(encoding="utf-8"))
    assert key["holdout"] == 2
    assert "x:109" not in comparison
    eval_prompts = [
        prompt
        for prompt in Handler.prompts
        if "Options requested: 1" in prompt and "PARENT POST" in prompt
    ]
    assert len(eval_prompts) == 2
    for prompt in eval_prompts:
        for held in HOLDOUT_REPLIES:
            assert held not in prompt

    assert (
        main(
            [
                "export-pairs",
                "--db",
                str(database),
                "--before",
                key["cutoff"],
                "-o",
                str(pairs),
            ]
        )
        == 0
    )
    exported = [json.loads(line) for line in pairs.read_text(encoding="utf-8").splitlines()]
    completions = {row["completion"] for row in exported}
    for held in HOLDOUT_REPLIES:
        assert held not in completions
    assert exported
    assert all("prompt" in row and "completion" in row for row in exported)


def test_missing_input_is_an_error(tmp_path: Path):
    assert main(["ingest", str(tmp_path / "missing")]) == 1

"""The OpenAI-compatible client is configured from the environment and nothing else."""

from __future__ import annotations

import httpx
import pytest

from voice.llm import LLMSettings, OpenAICompatible, load_dotenv


def test_openai_host_requires_a_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VOICE_LLM_API_KEY", raising=False)
    monkeypatch.delenv("VOICE_LLM_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="VOICE_LLM_API_KEY"):
        LLMSettings.from_env()


def test_local_server_may_omit_the_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.delenv("VOICE_LLM_API_KEY", raising=False)
    settings = LLMSettings.from_env()
    assert settings.api_key == ""
    assert settings.base_url == "http://127.0.0.1:11434/v1"


def test_client_posts_chat_completions_and_skips_auth_without_a_key():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json_body(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    client = OpenAICompatible(
        LLMSettings("http://example.test/v1", "", "mock-model"),
        transport=httpx.MockTransport(handler),
    )
    assert client.complete("system text", "user text", temperature=0.2) == "hello"
    assert seen["auth"] is None
    assert seen["body"]["model"] == "mock-model"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "system text"}
    assert seen["body"]["temperature"] == 0.2


def test_client_reports_http_errors():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="nope")

    client = OpenAICompatible(
        LLMSettings("http://example.test/v1", "secret", "mock"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match="401"):
        client.complete("s", "u")


def test_dotenv_does_not_override_the_environment(tmp_path, monkeypatch: pytest.MonkeyPatch):
    env = tmp_path / ".env"
    env.write_text("VOICE_LLM_MODEL=from-file\nVOICE_LLM_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("VOICE_LLM_MODEL", "from-env")
    monkeypatch.delenv("VOICE_LLM_API_KEY", raising=False)
    load_dotenv(env)
    assert __import__("os").environ["VOICE_LLM_MODEL"] == "from-env"
    assert __import__("os").environ["VOICE_LLM_API_KEY"] == "from-file"


def json_body(request: httpx.Request) -> dict:
    import json

    return json.loads(request.content)

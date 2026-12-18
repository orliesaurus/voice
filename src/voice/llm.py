"""OpenAI-compatible chat client. The endpoint, key, and model come from the environment."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

import httpx

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
# OpenRouter's flash model. Reasoning is off unless a caller turns it on.
DEEPSEEK_FLASH = DEFAULT_MODEL
_KEYED_HOSTS = ("api.openai.com", "openrouter.ai")


class LLM(Protocol):
    def complete(
        self,
        system: str,
        user: str = "",
        *,
        temperature: float = 0.7,
        messages: list[dict[str, str]] | None = None,
        reasoning: bool | None = None,
    ) -> str:
        """Return the assistant message text."""


@dataclass(slots=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> "LLMSettings":
        base_url = os.environ.get("VOICE_LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        api_key = os.environ.get("VOICE_LLM_API_KEY", "")
        model = os.environ.get("VOICE_LLM_MODEL", DEFAULT_MODEL)
        if not api_key and any(host in base_url for host in _KEYED_HOSTS):
            raise RuntimeError(
                "VOICE_LLM_API_KEY is not set. Copy .env.example to .env and add a key, "
                "or point VOICE_LLM_BASE_URL at a local OpenAI-compatible server."
            )
        return cls(base_url=base_url, api_key=api_key, model=model)


class OpenAICompatible:
    """POST {base_url}/chat/completions and read choices[0].message.content."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.timeout = timeout
        self.transport = transport

    def complete(
        self,
        system: str,
        user: str = "",
        *,
        temperature: float = 0.7,
        messages: list[dict[str, str]] | None = None,
        reasoning: bool | None = None,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        payload: dict = {
            "model": self.settings.model,
            "temperature": temperature,
            "messages": messages
            if messages is not None
            else [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        enabled = reasoning
        if enabled is None and self.settings.model == DEEPSEEK_FLASH:
            enabled = False
        if enabled is not None:
            payload["reasoning"] = {"enabled": enabled}
        url = f"{self.settings.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            response = client.post(url, headers=headers, json=payload)
        if response.status_code >= 400:
            detail = response.text[:500]
            raise RuntimeError(f"LLM request failed ({response.status_code}): {detail}")
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected LLM response: {response.text[:500]}") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM returned an empty message")
        return content


def load_dotenv(path: str | os.PathLike[str] = ".env") -> None:
    """Load KEY=VALUE lines. Existing environment variables are left alone."""
    file = os.fspath(path)
    if not os.path.exists(file):
        return
    with open(file, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def llm_from_env() -> OpenAICompatible:
    return OpenAICompatible(LLMSettings.from_env())

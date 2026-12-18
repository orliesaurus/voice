"""Winning reply setup: DeepSeek Flash, multi-turn pairs, and depolish."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from voice.cli import build_parser
from voice.embed import HashEmbedder
from voice.fewshot import select_multiturn_examples, stratified_prefix
from voice.generate import build_multiturn_messages
from voice.llm import DEEPSEEK_FLASH, LLMSettings, OpenAICompatible
from voice.models import Record, write_jsonl
from voice.polish import depolish_regex
from voice.store import connect, index_corpus


def _pair(index: int, text: str, *, date: str = "2024-01-01T00:00:00+00:00") -> Record:
    return Record(
        id=f"x:{index}",
        type="reply",
        date=date,
        length=len(text),
        source="synthetic",
        text=text,
        parent_text=f"parent post {index} about harbor lights",
        parent_id=str(1000 + index),
    )


def test_stratified_prefix_keeps_length_mix_and_is_stable():
    records = []
    number = 1
    for _ in range(6):
        records.append(_pair(number, "yes"))
        number += 1
    for _ in range(3):
        records.append(_pair(number, "one two three four five six"))
        number += 1
    for _ in range(3):
        records.append(_pair(number, " ".join(f"w{i}" for i in range(13))))
        number += 1
    first = stratified_prefix(records, 6)
    second = stratified_prefix(records, 6)
    assert [record.id for record in first] == [record.id for record in second]

    def bucket(text: str) -> str:
        words = len(text.split())
        if words <= 4:
            return "short"
        if words <= 12:
            return "mid"
        return "long"

    counts = {"short": 0, "mid": 0, "long": 0}
    for record in first:
        counts[bucket(record.text)] += 1
    # 6/12 short, 3/12 mid, 3/12 long, size 6 -> 3, 1, 2 after the leftover goes to long.
    assert counts == {"short": 3, "mid": 1, "long": 2}
    assert len(first) == 6


def test_prefix_scales_down_when_the_corpus_is_small():
    records = [
        _pair(index, "ok", date=f"2024-01-{index:02d}T00:00:00+00:00") for index in range(1, 6)
    ]
    assert [record.id for record in stratified_prefix(records, 144)] == [
        "x:1",
        "x:2",
        "x:3",
        "x:4",
        "x:5",
    ]


def test_multiturn_messages_do_not_reuse_the_prefix(tmp_path: Path):
    records = [
        _pair(index, f"{'short ' * (1 if index % 3 == 0 else 6)}reply {index}".strip())
        for index in range(1, 13)
    ]
    corpus = tmp_path / "corpus.jsonl"
    database = tmp_path / "voice.db"
    write_jsonl(corpus, records)
    index_corpus(corpus, database, HashEmbedder())
    connection = connect(database)
    try:
        prefix, tail = select_multiturn_examples(
            connection,
            HashEmbedder(),
            "harbor lights",
            prefix_size=4,
            retrieved=3,
        )
        small_prefix, small_tail = select_multiturn_examples(
            connection,
            HashEmbedder(),
            "harbor lights",
            prefix_size=144,
            retrieved=6,
            exclude_ids={record.id for record in records[:10]},
        )
        cutoff = select_multiturn_examples(
            connection,
            HashEmbedder(),
            "harbor lights",
            prefix_size=144,
            retrieved=0,
            before="2024-01-01T00:00:00+00:00",
        )
    finally:
        connection.close()
    assert len(prefix) == 4
    assert tail
    assert {record.id for record in prefix}.isdisjoint({record.id for record in tail})
    assert len(small_prefix) == 2
    assert small_tail == []
    assert cutoff == ([], [])
    messages = build_multiturn_messages(prefix, tail, "the target harbor post", 1)
    assert messages[0]["role"] == "system"
    assert messages[0]["content"].count(".") == 3
    body = messages[1:-1]
    assert body
    assert [message["role"] for message in body] == ["user", "assistant"] * (len(body) // 2)
    assert messages[-1] == {"role": "user", "content": "the target harbor post"}
    assert "Options requested:" not in messages[-1]["content"]
    many = build_multiturn_messages(prefix, tail, "the target harbor post", 2)
    assert "Options requested: 2" in many[-1]["content"]


def test_depolish_regex_rules():
    assert depolish_regex('"at the time yes"') == "at the time yes"
    assert depolish_regex("at the time yes\n\nAt the time yes?") == "at the time yes"
    assert depolish_regex("left—right") == "left - right"
    assert depolish_regex("left – right") == "left - right"
    assert depolish_regex("this is a real take lol") == "this is a real take"
    assert depolish_regex("this is a real take lol.") == "this is a real take"
    assert depolish_regex("yes lol") == "yes lol"
    assert depolish_regex("ok sure lol") == "ok sure lol"
    assert depolish_regex("this is funny lmao") == "this is funny lmao"
    assert depolish_regex("this is funny lmaooo") == "this is funny lmaooo"
    assert depolish_regex("hello.") == "hello"
    assert depolish_regex("hello...") == "hello..."
    assert depolish_regex("hello. world.") == "hello. world."
    assert depolish_regex("one line\n\nanother line") == "one line\n\nanother line"


def test_openrouter_flash_disables_reasoning_unless_asked():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = OpenAICompatible(
        LLMSettings("https://openrouter.ai/api/v1", "test-key", DEEPSEEK_FLASH),
        transport=httpx.MockTransport(handler),
    )
    assert client.complete("system", "user") == "ok"
    assert seen["body"]["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert seen["body"]["reasoning"] == {"enabled": False}
    client.complete("system", "user", reasoning=True)
    assert seen["body"]["reasoning"] == {"enabled": True}

    other = {}

    def other_handler(request: httpx.Request) -> httpx.Response:
        other["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    plain = OpenAICompatible(
        LLMSettings("https://api.openai.com/v1", "test-key", "gpt-4o-mini"),
        transport=httpx.MockTransport(other_handler),
    )
    plain.complete("system", "user")
    assert "reasoning" not in other["body"]


def test_reasoning_and_mode_flags_parse():
    parser = build_parser()
    defaults = parser.parse_args(["write", "--format", "reply", "--parent", "hi"])
    assert defaults.mode == "multiturn"
    assert defaults.prefix == 144
    assert defaults.retrieved == 6
    assert defaults.reasoning is None
    assert defaults.depolish is True
    chosen = parser.parse_args(
        [
            "write",
            "--format",
            "post",
            "--topic",
            "hi",
            "--mode",
            "single",
            "--no-reasoning",
            "--no-depolish",
        ]
    )
    assert chosen.mode == "single"
    assert chosen.reasoning is False
    assert chosen.depolish is False

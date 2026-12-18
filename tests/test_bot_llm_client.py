"""Тесты асинхронного клиента llama-server."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from huefy_bot.config import BotSettings
from huefy_bot.llm_client import LLMClient, LLMError


def make_client(transport: httpx.AsyncBaseTransport) -> LLMClient:
    settings = BotSettings(
        _env_file=None,
        bot_token="123:test",
        llm_base_url="http://llm.test/v1",
        llm_api_key="secret",
        llm_model="huefy-test",
    )
    return LLMClient(settings, transport=transport)


async def test_chat_sends_openai_request_and_returns_content() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  хуицца  "}}]},
        )

    client = make_client(httpx.MockTransport(handler))
    try:
        answer = await client.chat("пицца")
    finally:
        await client.aclose()

    assert answer == "хуицца"
    assert captured["url"] == "http://llm.test/v1/chat/completions"
    assert captured["auth"] == "Bearer secret"
    assert captured["body"] == {
        "model": "huefy-test",
        "messages": [{"role": "user", "content": "пицца"}],
        "temperature": 0.0,
        "max_tokens": 48,
    }


async def test_chat_raises_on_http_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = make_client(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMError, match="не удалось получить ответ"):
            await client.chat("пицца")
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": "   "}}]},
    ],
)
async def test_chat_raises_on_malformed_payload(payload: dict[str, Any]) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = make_client(httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMError, match="некорректный ответ"):
            await client.chat("пицца")
    finally:
        await client.aclose()

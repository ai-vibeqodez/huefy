"""Тесты настроек huefy_bot (pydantic-settings)."""

from __future__ import annotations

import pytest

from huefy_bot.config import BotSettings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    settings = BotSettings(_env_file=None, bot_token="123:abc")

    assert settings.bot_token.get_secret_value() == "123:abc"
    assert settings.llm_base_url == "http://llama-server:8080/v1"
    assert settings.llm_api_key.get_secret_value() == ""
    assert settings.llm_model == "huefy"


def test_settings_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_TOKEN", "42:token")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm:9000/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_MODEL", "huefy-test")

    settings = BotSettings(_env_file=None)

    assert settings.bot_token.get_secret_value() == "42:token"
    assert settings.llm_base_url == "http://llm:9000/v1"
    assert settings.llm_api_key.get_secret_value() == "secret"
    assert settings.llm_model == "huefy-test"

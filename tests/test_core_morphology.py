"""Тесты морфологического фильтра has_juicy_word."""

from __future__ import annotations

import pytest

from huefy_core import has_juicy_word


@pytest.mark.parametrize(
    "text",
    [
        "молоко",
        "красивый",
        "разговаривать",
        "гуляет",
        "Привет, как дела?",
    ],
)
def test_has_juicy_word_accepts_significant_parts_of_speech(text: str) -> None:
    assert has_juicy_word(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "кот",
        "и",
        "12345",
        "hello world",
        "хорошо",
        "быстро",
    ],
)
def test_has_juicy_word_rejects_short_or_non_significant_words(text: str) -> None:
    assert has_juicy_word(text) is False


def test_has_juicy_word_respects_min_word_len() -> None:
    assert has_juicy_word("кот", min_word_len=3) is True
    assert has_juicy_word("кот", min_word_len=4) is False
    assert has_juicy_word("молоко", min_word_len=6) is True
    assert has_juicy_word("молоко", min_word_len=7) is False


@pytest.mark.parametrize(
    "text",
    [
        "Владимир",
        "Иванов",
        "Александрович",
    ],
)
def test_has_juicy_word_excludes_proper_names(text: str) -> None:
    assert has_juicy_word(text, min_word_len=3) is False


def test_has_juicy_word_tokenizes_cyrillic_words_only() -> None:
    assert has_juicy_word("12345-молоко-67890") is True

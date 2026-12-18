"""Тесты фонетической редупликации."""

from __future__ import annotations

import pytest

from huefy_core.phonetics import huefy


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("пицца", "хуицца"),
        ("молоко", "хуёлоко"),
        ("арбуз", "хуярбуз"),
        ("компьютер", "хуёмпьютер"),
        ("Хм", "хуехм"),  # слово без гласных
        ("мяч", "хуяч"),  # я после согласной остаётся без изменений
        ("по-русски", "хуё-русски"),  # дефис сохраняется в остатке слова
        ("Молоко", "хуёлоко"),  # регистр приводится к нижнему
        ("test", "хуеtest"),  # латиница/транслит без русских гласных
    ],
)
def test_huefy(word: str, expected: str) -> None:
    assert huefy(word) == expected

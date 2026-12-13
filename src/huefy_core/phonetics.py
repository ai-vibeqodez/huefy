"""Фонетическая редупликация русских слов."""

from __future__ import annotations

import re
from typing import Final

VOWEL_RE: Final[re.Pattern[str]] = re.compile(r"[аеёиоуыэюя]")

YOT_MAP: Final[dict[str, str]] = {
    "а": "я",
    "о": "ё",
    "у": "ю",
    "э": "е",
    "ы": "и",
}


def huefy(word: str) -> str:
    """Выполняет фонетическую редупликацию слова по первой гласной.

    Слово приводится к нижнему регистру; в начало добавляется «ху» и
    йотированная версия первой гласной (``а→я, о→ё, у→ю, э→е, ы→и``).
    Если гласных нет, добавляется префикс ``хуе``.

    Args:
        word: Исходное слово.

    Returns:
        Преобразованное слово, например ``пицца -> хуицца``.
    """
    normalized = word.lower().strip()
    match = VOWEL_RE.search(normalized)
    if not match:
        return f"хуе{normalized}"

    idx = match.start()
    first_vowel = YOT_MAP.get(normalized[idx], normalized[idx])
    return f"ху{first_vowel}{normalized[idx + 1:]}"

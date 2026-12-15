"""Морфологический фильтр русских слов для ограничения ответов бота."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Final

from pymorphy3 import MorphAnalyzer

CYRILLIC_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[а-яё]+", re.IGNORECASE)
JUICY_POS: Final[frozenset[str]] = frozenset({"NOUN", "ADJF", "VERB", "INFN"})
PROPER_NAME_TAGS: Final[tuple[str, ...]] = ("Name", "Surn", "Patr")


@lru_cache(maxsize=1)
def _morph() -> MorphAnalyzer:
    """Лениво создаёт и переиспользует один анализатор pymorphy3."""
    return MorphAnalyzer()


def has_juicy_word(text: str, min_word_len: int = 6) -> bool:
    """Проверяет, есть ли в тексте знаменательное русское слово нужной длины.

    Слово считается подходящим, если его длина не меньше ``min_word_len``,
    pymorphy3 разбирает его как существительное (``NOUN``), полное
    прилагательное (``ADJF``) или глагол/инфинитив (``VERB``, ``INFN``),
    и при этом это не имя собственное, фамилия или отчество.
    """
    morph = _morph()
    for match in CYRILLIC_WORD_RE.finditer(text):
        word = match.group(0)
        if len(word) < min_word_len:
            continue

        parsed = morph.parse(word)[0]
        if parsed.tag.POS not in JUICY_POS:
            continue
        if any(tag in parsed.tag for tag in PROPER_NAME_TAGS):
            continue
        return True

    return False

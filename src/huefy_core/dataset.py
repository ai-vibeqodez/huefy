"""Генератор синтетического датасета для фонетической редупликации (huefy)."""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Literal, TypedDict

from pymorphy3 import MorphAnalyzer
from pymorphy3.analyzer import Parse

from huefy_core.config import DatasetConfig
from huefy_core.lexicon import ADJECTIVES, ADVERBS, NOUNS, VERBS
from huefy_core.phonetics import huefy

logger = logging.getLogger(__name__)

type Role = Literal["user", "assistant"]
"""Роль участника диалога."""

type WordPair = tuple[str, str]
"""Пара (оригинальное слово или фраза, преобразованное ядро)."""


class ChatMessage(TypedDict):
    """Одно сообщение диалога в ChatML-совместимом формате."""

    role: Role
    content: str


class ChatSample(TypedDict):
    """Один пример датасета: диалог из пользовательского запроса и ответа."""

    messages: list[ChatMessage]


class PhraseGenerator:
    """Морфологически согласованный генератор слов и фраз для SFT-датасета."""

    def __init__(
        self,
        morph: MorphAnalyzer | None = None,
        rng: random.Random | None = None,
    ) -> None:
        """Инициализирует генератор.

        Args:
            morph: Экземпляр ``MorphAnalyzer``; создаётся по умолчанию.
            rng: Генератор случайных чисел; создаётся по умолчанию.
        """
        self._morph = morph if morph is not None else MorphAnalyzer()
        self._rng = rng if rng is not None else random.Random()
        self._all_words: tuple[str, ...] = NOUNS + VERBS + ADJECTIVES

    def _parse(self, word: str) -> Parse | None:
        """Возвращает первый анализ слова по pymorphy3 или ``None``."""
        parses = self._morph.parse(word)
        return parses[0] if parses else None

    def _inflect(self, word: str, grammemes: set[str]) -> str:
        """Склоняет слово к указанным граммемам; при неудаче возвращает исходное."""
        parsed = self._parse(word)
        if not parsed:
            return word
        inflected = parsed.inflect(grammemes)
        return inflected.word if inflected else word

    @staticmethod
    def _build_grammemes(
        case: str,
        number: str,
        gender: str | None,
        animacy: str | None,
    ) -> set[str]:
        """Собирает набор граммем для склонения с учётом ограничений OpenCorpora.

        В OpenCorpora одушевлённость (``anim``/``inan``) применяется в винительном
        падеже (``accs``) только для мужского рода и множественного числа,
        поэтому для других комбинаций она исключается.
        """
        grammemes = {case, number}
        if number == "sing" and gender:
            grammemes.add(gender)
        if case == "accs" and (gender == "masc" or number == "plur") and animacy:
            grammemes.add(animacy)
        return grammemes

    def sample_word_pair(self) -> WordPair:
        """Возвращает пару (одиночное слово, хуефицированное слово)."""
        word = self._rng.choice(self._all_words)
        if self._rng.random() > 0.4 and (parsed := self._parse(word)):
            forms = [f.word for f in parsed.lexeme if "Fixd" not in f.tag]
            if forms:
                word = self._rng.choice(forms)
        return word, huefy(word)

    def sample_phrase_pair(self) -> WordPair:
        """Возвращает пару (согласованная фраза, хуефицированное ядро фразы)."""
        noun = self._rng.choice(NOUNS)
        parsed_noun = self._parse(noun)

        gender = parsed_noun.tag.gender if parsed_noun else None
        number = (parsed_noun.tag.number or "sing") if parsed_noun else "sing"
        animacy = parsed_noun.tag.animacy if parsed_noun else None

        adj = self._rng.choice(ADJECTIVES)
        verb = self._rng.choice(VERBS)
        adv = self._rng.choice(ADVERBS)

        nom_or_acc = self._rng.choice(("nomn", "accs"))
        g_free = self._build_grammemes(nom_or_acc, number, gender, animacy)
        g_acc = self._build_grammemes("accs", number, gender, animacy)

        templates: tuple[tuple[str, str], ...] = (
            (
                f"{self._inflect(adj, g_free)} {self._inflect(noun, g_free)}",
                self._inflect(noun, g_free),
            ),
            (
                f"{verb} {self._inflect(noun, g_acc)}",
                self._inflect(noun, g_acc),
            ),
            (
                f"{adv} {verb} {self._inflect(adj, g_acc)} {self._inflect(noun, g_acc)}",
                self._inflect(noun, g_acc),
            ),
            (
                f"{adv} {self._inflect(adj, g_free)} {self._inflect(noun, g_free)}",
                self._inflect(noun, g_free),
            ),
        )

        phrase, target_noun = self._rng.choice(templates)
        return phrase, huefy(target_noun)

    def build_dataset(self, samples_per_task: int) -> list[ChatSample]:
        """Формирует сбалансированный список диалогов в ChatML-совместимом формате.

        Args:
            samples_per_task: Количество примеров на каждую из двух задач.

        Returns:
            Список примеров датасета, перемешанный общим rng.
        """
        pairs = [self.sample_word_pair() for _ in range(samples_per_task)] + [
            self.sample_phrase_pair() for _ in range(samples_per_task)
        ]
        self._rng.shuffle(pairs)

        return [
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ]
            }
            for prompt, answer in pairs
        ]


def dataset_meta_path(output_path: Path) -> Path:
    """Возвращает путь к sidecar-файлу с метаданными датасета.

    Args:
        output_path: Путь к JSONL-файлу датасета.

    Returns:
        Путь вида ``train.meta.json`` рядом с ``train.jsonl``.
    """
    return output_path.with_suffix(".meta.json")


def generate_dataset(config: DatasetConfig) -> Path:
    """Генерирует датасет и сохраняет его в JSONL-файл с sidecar-метаданными.

    Рядом с JSONL пишется ``<stem>.meta.json`` с версией ``huefy_core``,
    seed, ``samples_per_task``, числом примеров и sha256 JSONL-файла.
    Сам JSONL остаётся построчным форматом ChatML без служебных строк.

    Args:
        config: Параметры генерации.

    Returns:
        Путь к сохранённому файлу.
    """
    from huefy_core import __version__ as core_version

    generator = PhraseGenerator(rng=random.Random(config.seed))
    samples = generator.build_dataset(config.samples_per_task)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    meta = {
        "huefy_core_version": core_version,
        "seed": config.seed,
        "samples_per_task": config.samples_per_task,
        "samples": len(samples),
        "sha256": hashlib.sha256(config.output_path.read_bytes()).hexdigest(),
    }
    meta_path = dataset_meta_path(config.output_path)
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info("Сгенерировано %d примеров -> %s", len(samples), config.output_path)
    logger.info("Метаданные датасета -> %s", meta_path)
    return config.output_path

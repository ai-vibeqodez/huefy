"""Тесты фонетической редупликации и генератора фраз."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from huefy.config import DatasetConfig
from huefy.dataset import PhraseGenerator, generate_dataset
from huefy.phonetics import huefy


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("пицца", "хуицца"),
        ("молоко", "хуёлоко"),
        ("арбуз", "хуярбуз"),
        ("компьютер", "хуёмпьютер"),
        ("Хм", "хуехм"),  # слово без гласных
    ],
)
def test_huefy(word: str, expected: str) -> None:
    assert huefy(word) == expected


@pytest.fixture(scope="module")
def generator() -> PhraseGenerator:
    return PhraseGenerator(rng=random.Random(42))


def test_accusative_agreement_masc_anim(generator: PhraseGenerator) -> None:
    """Одушевлённый мужской род в accs Takes anim-граммему: кот -> кота."""
    assert generator._inflect("кот", {"accs", "sing", "masc", "anim"}) == "кота"
    assert generator._inflect("стол", {"accs", "sing", "masc"}) == "стол"


def test_build_grammemes_omits_animacy_outside_accs_masc_plur() -> None:
    """Animacy сохраняется только при accs + masc/plur."""
    assert PhraseGenerator._build_grammemes("accs", "sing", "femn", "anim") == {
        "accs",
        "sing",
        "femn",
    }
    assert PhraseGenerator._build_grammemes("nomn", "sing", "masc", "anim") == {
        "nomn",
        "sing",
        "masc",
    }
    assert PhraseGenerator._build_grammemes("accs", "plur", None, "anim") == {
        "accs",
        "plur",
        "anim",
    }


def test_sample_phrase_pair_format(generator: PhraseGenerator) -> None:
    phrase, answer = generator.sample_phrase_pair()
    assert phrase and answer
    assert answer.startswith("ху")


def test_generate_dataset_chatml_format(tmp_path: Path) -> None:
    path = generate_dataset(
        DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=42)
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10
    for row in rows:
        assert set(row) == {"messages"}
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
        assert all(isinstance(m["content"], str) and m["content"] for m in row["messages"])


def test_generate_dataset_deterministic(tmp_path: Path) -> None:
    config = DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=7)
    first = generate_dataset(config).read_text(encoding="utf-8")
    second = generate_dataset(config).read_text(encoding="utf-8")
    assert first == second
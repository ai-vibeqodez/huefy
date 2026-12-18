"""Тесты генератора фраз и датасета huefy_core."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from huefy_core import __version__
from huefy_core.config import DatasetConfig
from huefy_core.dataset import PhraseGenerator, dataset_meta_path, generate_dataset


@pytest.fixture(scope="module")
def generator() -> PhraseGenerator:
    return PhraseGenerator(rng=random.Random(42))


def test_accusative_agreement_masc_anim(generator: PhraseGenerator) -> None:
    """Одушевлённый мужской род в accs берёт anim-граммему: кот -> кота."""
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
    assert phrase
    assert answer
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


def test_generate_dataset_writes_sidecar_metadata(tmp_path: Path) -> None:
    path = generate_dataset(
        DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=42)
    )
    meta_path = dataset_meta_path(path)
    assert meta_path == tmp_path / "train.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["huefy_core_version"] == __version__
    assert meta["seed"] == 42
    assert meta["samples_per_task"] == 5
    assert meta["samples"] == 10
    assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10
    assert all(set(row) == {"messages"} for row in rows)


def test_generate_dataset_deterministic(tmp_path: Path) -> None:
    config = DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=7)
    first = generate_dataset(config).read_text(encoding="utf-8")
    second = generate_dataset(config).read_text(encoding="utf-8")
    assert first == second

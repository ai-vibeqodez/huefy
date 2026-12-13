"""Конфигурация генерации датасета."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Параметры генерации синтетического датасета.

    Attributes:
        output_path: Путь к выходному JSONL-файлу.
        samples_per_task: Количество примеров на каждую из двух задач.
        seed: Seed для генератора случайных чисел.
    """

    output_path: Path = Path("huefy.dataset/train.jsonl")
    samples_per_task: int = 750
    seed: int = 42

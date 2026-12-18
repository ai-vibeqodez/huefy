"""Тесты метаданных датасета и загрузки выборки в huefy_ml.trainer."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from huefy_core import __version__
from huefy_core.config import DatasetConfig
from huefy_core.dataset import generate_dataset
from huefy_ml.config import TrainConfig
from huefy_ml.trainer import load_dataset_meta, prepare_dataset


def test_load_dataset_meta_logs_core_version(
    tmp_path: Path,
    caplog: Any,
) -> None:
    data_path = generate_dataset(
        DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=42)
    )
    with caplog.at_level(logging.INFO):
        meta = load_dataset_meta(data_path)

    assert meta is not None
    assert meta["huefy_core_version"] == __version__
    assert __version__ in caplog.text


def test_prepare_dataset_does_not_include_metadata(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    data_path = generate_dataset(
        DatasetConfig(output_path=tmp_path / "train.jsonl", samples_per_task=5, seed=42)
    )

    class FakeDataset:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def map(self, fn: Any) -> FakeDataset:
            return FakeDataset([fn(row) for row in self.rows])

    def fake_load_dataset(
        path: str,
        *,
        data_files: str,
        split: str,
    ) -> FakeDataset:
        assert path == "json"
        assert split == "train"
        lines = Path(data_files).read_text(encoding="utf-8").splitlines()
        return FakeDataset([json.loads(line) for line in lines])

    module = ModuleType("datasets")
    module.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, tokenize: json.dumps(
            messages, ensure_ascii=False
        )
    )
    dataset = prepare_dataset(
        TrainConfig(data_path=data_path),
        tokenizer,  # type: ignore[arg-type]
    )

    assert len(dataset.rows) == 10
    assert all(set(row) == {"text"} for row in dataset.rows)
    assert all("huefy_core_version" not in row["text"] for row in dataset.rows)

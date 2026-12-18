"""Тест CLI huefy-ml: подкоманда dataset с дефолтами из slots-датаклассов."""

from __future__ import annotations

import json
from pathlib import Path

from huefy_core.config import DatasetConfig
from huefy_ml.cli import build_parser, main


def test_cli_dataset_command(tmp_path: Path) -> None:
    out = tmp_path / "train.jsonl"
    assert main(["dataset", "-o", str(out), "-n", "2", "--seed", "1"]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    meta = json.loads((tmp_path / "train.meta.json").read_text(encoding="utf-8"))
    assert meta["samples"] == 4
    assert meta["seed"] == 1


def test_cli_dataset_defaults_parse() -> None:
    """Регрессия: default'ы argparse берутся из инстанса, а не class-атрибута slots."""
    args = build_parser().parse_args(["dataset"])
    defaults = DatasetConfig()
    assert args.output == defaults.output_path
    assert args.samples_per_task == defaults.samples_per_task
    assert args.seed == defaults.seed

"""Тест CLI: подкоманда dataset с дефолтами из slots-датаклассов."""

from __future__ import annotations

import json
from pathlib import Path

from huefy.cli import main


def test_cli_dataset_command(tmp_path: Path) -> None:
    out = tmp_path / "train.jsonl"
    assert main(["dataset", "-o", str(out), "-n", "2", "--seed", "1"]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4


def test_cli_dataset_defaults_parse(tmp_path: Path) -> None:
    """Регрессия: default'ы argparse берутся из инстанса, а не class-атрибута slots."""
    from huefy.cli import build_parser
    from huefy.config import DatasetConfig

    args = build_parser().parse_args(["dataset"])
    defaults = DatasetConfig()
    assert args.output == defaults.output_path
    assert args.samples_per_task == defaults.samples_per_task
    assert args.seed == defaults.seed
"""Единый CLI пакета huefy-ml: подкоманды ``dataset`` и ``train``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from huefy_core.config import DatasetConfig
from huefy_ml.config import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    """Собирает парсер аргументов с подкомандами."""
    # У slots-датаклассов нет class-level default'ов, берём их из инстанса.
    dataset_defaults = DatasetConfig()
    train_defaults = TrainConfig()

    parser = argparse.ArgumentParser(prog="huefy-ml", description="huefy: датасет и обучение.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dataset = subparsers.add_parser("dataset", help="Сгенерировать датасет.")
    dataset.add_argument(
        "-o",
        "--output",
        type=Path,
        default=dataset_defaults.output_path,
        help="Путь к выходному JSONL-файлу.",
    )
    dataset.add_argument(
        "-n",
        "--samples-per-task",
        type=int,
        default=dataset_defaults.samples_per_task,
        help="Количество примеров на каждую из двух задач.",
    )
    dataset.add_argument(
        "--seed",
        type=int,
        default=dataset_defaults.seed,
        help="Seed для генератора случайных чисел.",
    )

    train = subparsers.add_parser("train", help="Обучить LoRA и экспортировать GGUF.")
    train.add_argument(
        "--data",
        type=Path,
        default=train_defaults.data_path,
        help="Путь к обучающему JSONL-датасету.",
    )
    train.add_argument(
        "--output-dir",
        type=Path,
        default=train_defaults.output_dir,
        help="Каталог для сохранения GGUF-модели.",
    )
    train.add_argument(
        "--base-model",
        default=train_defaults.base_model,
        help="Идентификатор базовой модели на Hugging Face Hub.",
    )
    train.add_argument(
        "--epochs",
        type=int,
        default=train_defaults.num_train_epochs,
        help="Количество эпох обучения.",
    )
    train.add_argument(
        "--seed",
        type=int,
        default=train_defaults.seed,
        help="Seed для воспроизводимости обучения.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI.

    Args:
        argv: Аргументы командной строки; по умолчанию ``sys.argv[1:]``.

    Returns:
        Код завершения процесса.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "dataset":
        from huefy_core.dataset import generate_dataset

        generate_dataset(
            DatasetConfig(
                output_path=args.output,
                samples_per_task=args.samples_per_task,
                seed=args.seed,
            )
        )
    elif args.command == "train":
        from huefy_ml.trainer import run_training

        run_training(
            TrainConfig(
                data_path=args.data,
                output_dir=args.output_dir,
                base_model=args.base_model,
                num_train_epochs=args.epochs,
                seed=args.seed,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

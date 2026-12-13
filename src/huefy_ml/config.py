"""Конфигурация SFT + LoRA обучения и экспорта в GGUF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Параметры SFT + LoRA обучения и экспорта в GGUF.

    Attributes:
        data_path: Путь к обучающему JSONL-датасету.
        output_dir: Каталог для сохранения финальной GGUF-модели.
        base_model: Идентификатор базовой модели на Hugging Face Hub.
        max_seq_length: Максимальная длина последовательности.
        per_device_train_batch_size: Размер батча на устройство.
        gradient_accumulation_steps: Шагов накопления градиента.
        num_train_epochs: Количество эпох обучения.
        learning_rate: Начальное значение learning rate.
        lora_r: Ранг LoRA-адаптеров.
        lora_alpha: Alpha LoRA-адаптеров.
        seed: Seed для воспроизводимости обучения.
    """

    data_path: Path = Path("huefy.dataset/train.jsonl")
    output_dir: Path = Path("huefy.model")
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_seq_length: int = 256
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_train_epochs: int = 3
    learning_rate: float = 2e-4
    lora_r: int = 32
    lora_alpha: int = 64
    seed: int = 42

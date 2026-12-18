"""SFT + LoRA обучение и экспорт модели в GGUF.

Тяжёлые зависимости (``unsloth``, ``trl``, ``transformers``, ``datasets``)
импортируются лениво внутри функций, чтобы CLI и тесты не требовали CUDA.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from huefy_ml.config import TrainConfig

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def load_dataset_meta(data_path: Path) -> dict[str, Any] | None:
    """Читает sidecar-метаданные датасета и логирует версию ``huefy_core``.

    Args:
        data_path: Путь к обучающему JSONL-файлу.

    Returns:
        Содержимое ``<stem>.meta.json`` или ``None``, если файл отсутствует
        либо имеет неожиданный формат.
    """
    meta_path = data_path.with_suffix(".meta.json")
    if not meta_path.exists():
        logger.warning("Метаданные датасета не найдены: %s", meta_path)
        return None

    try:
        raw: Any = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Не удалось прочитать метаданные датасета %s: %s", meta_path, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("Метаданные датасета %s имеют неожиданный формат", meta_path)
        return None

    meta: dict[str, Any] = raw
    logger.info(
        "Датасет %s сгенерирован huefy_core %s",
        data_path,
        meta.get("huefy_core_version", "неизвестно"),
    )
    return meta


def prepare_dataset(
    config: TrainConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> Any:  # noqa: ANN401 — datasets.Dataset не типизируется без тяжёлых зависимостей
    """Загружает JSONL-датасет и форматирует его чат-шаблоном токенизатора.

    Args:
        config: Параметры обучения (используется ``data_path``).
        tokenizer: Токенизатор базовой модели.

    Returns:
        Разметченный датасет ``datasets`` с полем ``text``.
    """
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=str(config.data_path), split="train")

    def format_example(example: dict[str, Any]) -> dict[str, str]:
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    return dataset.map(format_example)


def export_gguf(
    model: Any,  # noqa: ANN401 — PEFT-модель unsloth не имеет публичных стабов
    tokenizer: PreTrainedTokenizerBase,
    config: TrainConfig,
) -> Path:
    """Экспортирует дообученную модель в GGUF (q4_k_m) и возвращает путь к файлу.

    Учитывает поведение свежих версий ``unsloth``, которые сохраняют квантованный
    артефакт в соседнюю директорию ``<output_dir>_gguf/``.

    Args:
        model: PEFT-модель с методом ``save_pretrained_gguf``.
        tokenizer: Токенизатор базовой модели.
        config: Параметры обучения (используется ``output_dir``).

    Returns:
        Путь к файлу ``huefy.q4_k_m.gguf``.
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(str(config.output_dir), tokenizer, quantization_method="q4_k_m")

    target = config.output_dir / "huefy.q4_k_m.gguf"
    gguf_dir = config.output_dir.with_name(f"{config.output_dir.name}_gguf")

    for search_dir in (gguf_dir, config.output_dir):
        if not search_dir.exists():
            continue
        for f in search_dir.glob("*.gguf"):
            if f.resolve() != target.resolve():
                shutil.move(str(f), str(target))
                if search_dir == gguf_dir:
                    shutil.rmtree(gguf_dir, ignore_errors=True)
                return target

    return target


def run_training(config: TrainConfig) -> Path:
    """Полный цикл обучения: LoRA SFT -> экспорт в GGUF.

    Args:
        config: Параметры обучения.

    Returns:
        Путь к сохранённому GGUF-файлу.
    """
    load_dataset_meta(config.data_path)

    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.base_model,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
    )

    dataset = prepare_dataset(config, tokenizer)

    args = SFTConfig(
        output_dir=str(config.output_dir / "lora"),
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=10,
        logging_steps=10,
        save_strategy="no",
        optim="adamw_8bit",
        bf16=True,
        dataset_text_field="text",
        seed=config.seed,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=args,
    )
    trainer.train()

    path = export_gguf(model, tokenizer, config)
    logger.info("Готово! Модель сохранена в %s", path)
    return path

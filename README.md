# huefy

Учебно-исследовательский пет-проект: фонетическая редупликация русских слов и выделение главного слова из фраз.
Датасет генерируется, модель дообучается через SFT + LoRA и конвертируется в GGUF (q4_k_m).

## Правила преобразования

1. Слово приводится к нижнему регистру.
2. Находится первая гласная (`аеёиоуыэюя`).
3. В начало добавляется «ху», после неё — йотированная версия первой гласной (`а→я, о→ё, у→ю, э→е, ы→и`; `я, ё, ю, е, и` остаются без изменений).
4. Остаток слова сохраняется без изменений (если гласных нет — добавляется префикс `хуе`).
5. Если на вход подана фраза из нескольких слов — выделяется смысловое ядро (главное слово) и возвращается только оно в преобразованном виде.

Примеры: `пицца` → `хуицца`, `молоко` → `хуёлоко`, `компьютер` → `хуёмпьютер`, `вкусная горячая пицца` → `хуицца`.

## Структура проекта

```
src/huefy/
├── __init__.py    # реэкспорт huefy, __version__
├── config.py      # DatasetConfig, TrainConfig (frozen dataclasses)
├── lexicon.py     # словари NOUNS, VERBS, ADJECTIVES, ADVERBS
├── phonetics.py   # функция huefy()
├── dataset.py     # PhraseGenerator, generate_dataset()
├── trainer.py     # prepare_dataset, export_gguf, run_training
└── cli.py         # argparse CLI: huefy dataset / huefy train
tests/
└── test_phonetics.py
```

## Установка и запуск

Требуется Python 3.12+.

```bash
pip install -e ".[dev]"

huefy dataset   # сгенерировать датасет в huefy.dataset/train.jsonl
huefy train     # обучить LoRA и сохранить huefy.model/huefy.q4_k_m.gguf
```

Подкоманда `huefy dataset` поддерживает флаги `-o/--output`, `-n/--samples-per-task`, `--seed`;
`huefy train` — `--data`, `--output-dir`, `--base-model`, `--epochs`, `--seed`.
Смотрите `huefy <команда> --help`.

### Тесты и линтеры

```bash
ruff check src tests
pytest
```

### Запуск в Docker (NVIDIA GPU)

Требуется установленный [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose up --build
```

Контейнер последовательно выполнит `huefy dataset` и `huefy train`. Результаты сохраняются на хост: `huefy.dataset/`, `huefy.model/`, `outputs/`; кэш моделей Hugging Face хранится в томе `hf_cache`.
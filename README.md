<div align="center">
  <img src="logo.svg" alt="huefy logo" width="140" height="140" />
  <h1>huefy</h1>
  <p><strong>Нейросетевой фонетический редупликатор русских слов и фраз</strong></p>
  <p>
    <img src="https://shields.io/badge/Python-3.10+-F59E0B?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://shields.io/badge/Fine--tuning-SFT%20%2B%20LoRA-EC4899?style=flat-square" alt="SFT + LoRA" />
    <img src="https://shields.io/badge/Format-GGUF%20(q4__k__m)-8B5CF6?style=flat-square" alt="GGUF" />
    <img src="https://shields.io/badge/Hardware-NVIDIA%20GPU-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA GPU" />
  </p>
</div>

---

> Учебно-исследовательский пет-проект: генерация синтетического датасета, дообучение LLM через **SFT + LoRA** на выделение смыслового ядра из фраз и экспорт в формат **GGUF (`q4_k_m`)**.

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
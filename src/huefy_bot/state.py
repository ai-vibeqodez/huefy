"""Персистентное runtime-состояние бота в JSON side-car-файле.

Переопределения ``/settings``, мут и отметки кулдауна хранятся рядом с
приложением, чтобы переживать рестарты процесса и контейнера. Формат — один
JSON-объект; при чтении повреждённый или чужой файл молча заменяется
значениями по умолчанию, а просроченные записи отбрасываются.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Final

from huefy_bot.config import BotSettings
from huefy_bot.settings import ChatSettings, chat_settings, get_chat_settings

logger = logging.getLogger(__name__)

DEFAULT_STATE_PATH: Final[str] = "outputs/state.json"
STATE_VERSION: Final[int] = 1

# Момент (time.time) последнего ответа бота: chat_id -> timestamp.
last_reply_at: dict[int, float] = {}

# До какого момента (time.time) бот молчит в чате: chat_id -> timestamp.
muted_until: dict[int, float] = {}

_state_path: Path = Path(DEFAULT_STATE_PATH)


def configure_state(path: str | Path) -> None:
    """Запоминает путь к файлу состояния для последующих вызовов ``save_state``."""
    global _state_path
    _state_path = Path(path)


def get_state_path() -> Path:
    """Возвращает текущий путь к файлу состояния."""
    return _state_path


def _resolve_path(path: str | Path | None) -> Path:
    return _state_path if path is None else Path(path)


def _coerce_chat_id(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def _coerce_timestamp(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if not math.isfinite(value):
        return None
    return value


def _coerce_chat_settings(raw: object) -> ChatSettings | None:
    """Превращает словарь из файла в ``ChatSettings`` или ``None`` при ошибке."""
    if not isinstance(raw, dict):
        return None

    probability = raw.get("group_reply_prob")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        return None
    probability = float(probability)
    if not math.isfinite(probability):
        return None

    def as_int(key: str) -> int | None:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    cooldown = as_int("group_cooldown_sec")
    min_text_len = as_int("group_min_text_len")
    max_text_len = as_int("group_max_text_len")
    min_word_len = as_int("group_min_word_len")
    if (
        cooldown is None
        or min_text_len is None
        or max_text_len is None
        or min_word_len is None
    ):
        return None

    return ChatSettings(
        group_reply_prob=probability,
        group_cooldown_sec=cooldown,
        group_min_text_len=min_text_len,
        group_max_text_len=max_text_len,
        group_min_word_len=min_word_len,
    )


def _build_payload() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "chat_settings": {
            str(chat_id): value.as_dict()
            for chat_id, value in chat_settings.items()
        },
        "muted_until": {
            str(chat_id): until for chat_id, until in muted_until.items()
        },
        "last_reply_at": {
            str(chat_id): at for chat_id, at in last_reply_at.items()
        },
    }


def save_state(path: str | Path | None = None) -> None:
    """Атомарно сохраняет состояние в JSON; ошибки записи не пробрасываются."""
    if path is not None:
        configure_state(path)
    destination = _state_path
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(_build_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(destination)
    except OSError:
        logger.warning(
            "Не удалось сохранить состояние бота в %s", destination, exc_info=True
        )


def load_state(
    path: str | Path | None = None,
    *,
    defaults: BotSettings | None = None,
    now: float | None = None,
) -> None:
    """Загружает состояние из файла, откатываясь к дефолтам при любой ошибке.

    ``defaults`` нужны, чтобы вычислить актуальный кулдаун для отбрасывания
    устаревших отметок ``last_reply_at``; без них используются дефолты
    ``BotSettings``. Записи с истёкшим мутом и неактуальным кулдауном
    отбрасываются, чтобы словари не росли бесконечно.
    """
    if path is not None:
        configure_state(path)
    destination = _state_path

    chat_settings.clear()
    muted_until.clear()
    last_reply_at.clear()

    if not destination.exists():
        return

    try:
        payload = json.loads(destination.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning(
            "Не удалось прочитать состояние бота из %s, использую значения по умолчанию",
            destination,
            exc_info=True,
        )
        return

    if not isinstance(payload, dict):
        logger.warning(
            "Файл состояния %s имеет неожидаемый формат, использую значения по умолчанию",
            destination,
        )
        return

    current_time = time.time() if now is None else now

    raw_chat_settings = payload.get("chat_settings")
    if isinstance(raw_chat_settings, dict):
        for raw_chat_id, raw_values in raw_chat_settings.items():
            chat_id = _coerce_chat_id(raw_chat_id)
            parsed = _coerce_chat_settings(raw_values)
            if chat_id is None or parsed is None:
                logger.warning(
                    "Пропускаю повреждённые настройки чата %r из %s",
                    raw_chat_id,
                    destination,
                )
                continue
            chat_settings[chat_id] = parsed

    raw_muted = payload.get("muted_until")
    if isinstance(raw_muted, dict):
        for raw_chat_id, raw_until in raw_muted.items():
            chat_id = _coerce_chat_id(raw_chat_id)
            until = _coerce_timestamp(raw_until)
            if chat_id is None or until is None:
                logger.warning(
                    "Пропускаю повреждённый мут чата %r из %s",
                    raw_chat_id,
                    destination,
                )
                continue
            if until > current_time:
                muted_until[chat_id] = until

    raw_last_reply = payload.get("last_reply_at")
    if isinstance(raw_last_reply, dict):
        for raw_chat_id, raw_at in raw_last_reply.items():
            chat_id = _coerce_chat_id(raw_chat_id)
            at = _coerce_timestamp(raw_at)
            if chat_id is None or at is None:
                logger.warning(
                    "Пропускаю повреждённую отметку ответа чата %r из %s",
                    raw_chat_id,
                    destination,
                )
                continue
            cooldown = get_chat_settings(chat_id, defaults).group_cooldown_sec
            if current_time - at < cooldown:
                last_reply_at[chat_id] = at

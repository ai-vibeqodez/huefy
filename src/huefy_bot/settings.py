"""Runtime-настройки группового чата поверх дефолтов ``BotSettings``."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Final

from pydantic import SecretStr

from huefy_bot.config import BotSettings

# Ключи, которые можно менять командой /settings.
SETTING_KEYS: Final[tuple[str, ...]] = (
    "group_reply_prob",
    "group_cooldown_sec",
    "group_min_text_len",
    "group_max_text_len",
    "group_min_word_len",
)

# Короткие псевдонимы для удобства; chance сохраняет старую семантику процентов.
_KEY_ALIASES: Final[dict[str, str]] = {
    "reply_prob": "group_reply_prob",
    "prob": "group_reply_prob",
    "chance": "group_reply_prob",
    "cooldown": "group_cooldown_sec",
    "cooldown_sec": "group_cooldown_sec",
    "min_text_len": "group_min_text_len",
    "max_text_len": "group_max_text_len",
    "min_word_len": "group_min_word_len",
}

_INT_SETTING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "group_cooldown_sec",
        "group_min_text_len",
        "group_max_text_len",
        "group_min_word_len",
    }
)


class SettingsError(ValueError):
    """Ошибка разбора или валидации настройки чата."""

    @classmethod
    def unknown_key(cls, key: str) -> SettingsError:
        available = ", ".join(SETTING_KEYS)
        return cls(f"Неизвестная настройка «{key}». Доступные ключи: {available}.")

    @classmethod
    def invalid_percent(cls, raw: str) -> SettingsError:
        return cls(f"Для вероятности ожидается число от 0 до 100, получено «{raw}».")

    @classmethod
    def invalid_probability(cls, raw: str) -> SettingsError:
        return cls(f"Для вероятности ожидается число от 0 до 1, получено «{raw}».")

    @classmethod
    def invalid_int(cls, key: str, raw: str) -> SettingsError:
        return cls(
            f"Для {key} ожидается целое число не меньше 0, получено «{raw}»."
        )

    @classmethod
    def min_greater_than_max(cls, min_value: int, max_value: int) -> SettingsError:
        return cls(
            "Минимальная длина сообщения не может быть больше максимальной "
            f"({min_value} > {max_value})."
        )


@dataclass(frozen=True)
class ChatSettings:
    """Эффективные настройки одного группового чата."""

    group_reply_prob: float = 0.15
    group_cooldown_sec: int = 60
    group_min_text_len: int = 5
    group_max_text_len: int = 120
    group_min_word_len: int = 6

    @classmethod
    def from_bot_settings(cls, settings: BotSettings) -> ChatSettings:
        """Создаёт настройки чата из значений ``BotSettings``."""
        return cls(
            group_reply_prob=settings.group_reply_prob,
            group_cooldown_sec=settings.group_cooldown_sec,
            group_min_text_len=settings.group_min_text_len,
            group_max_text_len=settings.group_max_text_len,
            group_min_word_len=settings.group_min_word_len,
        )

    def as_dict(self) -> dict[str, float | int]:
        """Возвращает настройки в виде словаря ``ключ -> значение``."""
        return asdict(self)


# Переопределения настроек по chat_id. Отсутствие записи означает дефолты BotSettings.
chat_settings: dict[int, ChatSettings] = {}


def _default_bot_settings() -> BotSettings:
    """Настройки с дефолтами на случай вызова без контекста ``BotSettings``."""
    return BotSettings(
        _env_file=None,  # type: ignore[call-arg]
        bot_token=SecretStr(""),
    )


def get_chat_settings(chat_id: int, defaults: BotSettings | None = None) -> ChatSettings:
    """Возвращает настройки чата: переопределение или дефолты ``BotSettings``."""
    stored = chat_settings.get(chat_id)
    if stored is not None:
        return stored
    if defaults is None:
        defaults = _default_bot_settings()
    return ChatSettings.from_bot_settings(defaults)


def reset_chat_settings(chat_id: int) -> None:
    """Удаляет переопределения чата, возвращая настройки к дефолтам."""
    chat_settings.pop(chat_id, None)


def resolve_setting_key(key: str) -> str:
    """Приводит псевдоним к каноническому ключу настройки."""
    normalized = key.strip().lower()
    canonical = _KEY_ALIASES.get(normalized, normalized)
    if canonical not in SETTING_KEYS:
        raise SettingsError.unknown_key(key)
    return canonical


def _parse_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_percent(raw: str) -> float:
    value = _parse_float(raw)
    if value is None or not 0.0 <= value <= 100.0:
        raise SettingsError.invalid_percent(raw)
    return value / 100


def _parse_probability(raw: str) -> float:
    value = _parse_float(raw)
    if value is None or not 0.0 <= value <= 1.0:
        raise SettingsError.invalid_probability(raw)
    return value


def _parse_non_negative_int(key: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise SettingsError.invalid_int(key, raw) from exc
    if value < 0:
        raise SettingsError.invalid_int(key, raw)
    return value


def parse_setting_value(key: str, raw: str) -> tuple[str, float | int]:
    """Разбирает и проверяет одно значение настройки.

    Возвращает канонический ключ и нормализованное значение. Для ``chance``
    (и для значения с суффиксом ``%``) вероятность задаётся в процентах.
    """
    canonical = resolve_setting_key(key)

    if canonical == "group_reply_prob":
        normalized_raw = raw.strip()
        if key.strip().lower() == "chance" or normalized_raw.endswith("%"):
            return canonical, _parse_percent(normalized_raw.removesuffix("%"))
        return canonical, _parse_probability(normalized_raw)

    if canonical in _INT_SETTING_KEYS:
        return canonical, _parse_non_negative_int(canonical, raw.strip())

    raise SettingsError.unknown_key(key)


def validate_chat_settings(settings: ChatSettings) -> None:
    """Проверяет межпараметрические ограничения настроек."""
    if settings.group_min_text_len > settings.group_max_text_len:
        raise SettingsError.min_greater_than_max(
            settings.group_min_text_len,
            settings.group_max_text_len,
        )


def update_chat_setting(
    chat_id: int,
    key: str,
    raw_value: str,
    defaults: BotSettings | None = None,
) -> ChatSettings:
    """Меняет одну настройку чата и возвращает новое состояние."""
    canonical, value = parse_setting_value(key, raw_value)
    current = get_chat_settings(chat_id, defaults)

    if canonical == "group_reply_prob":
        candidate = replace(current, group_reply_prob=float(value))
    elif canonical == "group_cooldown_sec":
        candidate = replace(current, group_cooldown_sec=int(value))
    elif canonical == "group_min_text_len":
        candidate = replace(current, group_min_text_len=int(value))
    elif canonical == "group_max_text_len":
        candidate = replace(current, group_max_text_len=int(value))
    elif canonical == "group_min_word_len":
        candidate = replace(current, group_min_word_len=int(value))
    else:
        raise SettingsError.unknown_key(canonical)

    validate_chat_settings(candidate)
    chat_settings[chat_id] = candidate
    return candidate


# Псевдоним для читаемости в хендлерах и тестах.
set_chat_setting = update_chat_setting

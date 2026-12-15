"""Хендлеры Telegram-бота: команды и хуефикация любого текста."""

from __future__ import annotations

import logging
import math
import random
import re
import time
from functools import lru_cache
from typing import Final

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from pydantic import SecretStr

from huefy_bot.config import BotSettings
from huefy_bot.llm_client import LLMClient, LLMError
from huefy_core import has_juicy_word, huefy

logger = logging.getLogger(__name__)

router = Router(name="huefy")

last_reply_at: dict[int, float] = {}

# Переопределения вероятности ответа по chat_id (диапазон 0.0..1.0).
chat_reply_prob: dict[int, float] = {}

# До какого момента (time.monotonic) бот молчит в чате: chat_id -> monotonic.
muted_until: dict[int, float] = {}

MUTE_DEFAULT_MINUTES: Final[int] = 30
MUTE_MIN_MINUTES: Final[int] = 1
MUTE_MAX_MINUTES: Final[int] = 1440

LINK_MARKERS: Final[tuple[str, ...]] = ("http://", "https://", "t.me/")

START_TEXT: Final[str] = (
    "Привет! Я huefy-бот.\n\n"
    "Отправь мне слово или фразу — верну хуефицированный вариант. "
    "Работаю в личных и групповых чатах без упоминания и реплая.\n\n"
    "Подробнее: /help"
)

HELP_TEXT: Final[str] = (
    "huefy превращает русское слово или фразу в шуточную форму по первой гласной: "
    "«пицца» → «хуицца», «молоко» → «хуёлоко».\n\n"
    "Просто отправь любой текст в личный или групповой чат — отвечу без тега и реплая. "
    "Команды: /start, /help, /chance [0..100], /mute [минуты], /unmute.\n\n"
    "В группах /chance 25 задаёт вероятность случайного ответа (25%), "
    "/chance без аргумента покажет текущее значение.\n"
    "/mute [минуты] усыпляет бота в этом чате (без аргумента — на 30 минут), "
    "/unmute возвращает его досрочно."
)

CHANCE_CURRENT_TEXT: Final[str] = "Текущий шанс ответа: {percent}%"
CHANCE_SET_TEXT: Final[str] = "Шанс ответа в этом чате: {percent}%"
CHANCE_USAGE_TEXT: Final[str] = "Укажи число от 0 до 100, например: /chance 15."
CHANCE_PRIVATE_TEXT: Final[str] = "Команда /chance работает только в группах."

MUTE_SET_TEXT: Final[str] = "Молчу на {minutes} мин. Вернуть меня — /unmute."
MUTE_USAGE_TEXT: Final[str] = "Укажи количество минут от 1 до 1440, например: /mute 15."
MUTE_PRIVATE_TEXT: Final[str] = "Команда /mute работает только в группах."
UNMUTE_TEXT: Final[str] = "Снова в строю."
UNMUTE_PRIVATE_TEXT: Final[str] = "Команда /unmute работает только в группах."


def _local_huefy(text: str) -> str:
    """Резервное преобразование без LLM: хуефицирует последнее слово фразы."""
    words = text.split()
    return huefy(words[-1] if words else text)


def _default_settings() -> BotSettings:
    """Настройки с дефолтами на случай прямого вызова хендлера без контекста."""
    return BotSettings(
        _env_file=None,  # type: ignore[call-arg]
        bot_token=SecretStr(""),
    )


@lru_cache(maxsize=8)
def _mention_re(username: str) -> re.Pattern[str]:
    """Компилирует regex упоминания бота (кэшируется по username)."""
    return re.compile(rf"@{re.escape(username)}(?![A-Za-z0-9_])", re.IGNORECASE)


def _is_group(message: Message) -> bool:
    """Возвращает True для групповых и супергрупповых чатов."""
    chat = getattr(message, "chat", None)
    return getattr(chat, "type", None) in {"group", "supergroup"}


def _reply_prob(message: Message, settings: BotSettings) -> float:
    """Возвращает вероятность ответа для чата: переопределение или дефолт."""
    return chat_reply_prob.get(message.chat.id, settings.group_reply_prob)


def _format_percent(prob: float) -> str:
    """Форматирует вероятность 0.0..1.0 как процент без лишних нулей."""
    return f"{round(prob * 100, 2):g}"


def _parse_percent(raw: str) -> float | None:
    """Разбирает процент из аргумента команды; None, если значение невалидно."""
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        return None
    return value


def _command_argument(text: str) -> str | None:
    """Возвращает аргумент команды после первого пробела (или None)."""
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        return None
    argument = parts[1].strip()
    return argument or None


def _parse_mute_minutes(raw: str) -> int | None:
    """Разбирает количество минут; None, если значение невалидно или вне диапазона."""
    try:
        minutes = int(raw)
    except ValueError:
        return None
    if not MUTE_MIN_MINUTES <= minutes <= MUTE_MAX_MINUTES:
        return None
    return minutes


def _is_muted(message: Message) -> bool:
    """Возвращает True, если бот ещё молчит в этом чате."""
    return time.monotonic() < muted_until.get(message.chat.id, 0.0)


async def _direct_address(message: Message, bot: Bot | None, text: str) -> tuple[bool, str]:
    """Проверяет reply на бота или упоминание ``@username`` и вырезает упоминание."""
    if bot is None:
        return False, text

    bot_id = getattr(bot, "id", None)
    reply = getattr(message, "reply_to_message", None)
    reply_from = getattr(reply, "from_user", None) if reply is not None else None
    reply_from_id = getattr(reply_from, "id", None) if reply_from is not None else None
    direct = bot_id is not None and reply_from_id == bot_id

    username: str | None = None
    try:
        me = await bot.me()
        username = getattr(me, "username", None)
    except Exception:
        logger.warning("Не удалось получить username бота", exc_info=True)

    if isinstance(username, str) and username:
        mention_re = _mention_re(username.lstrip("@"))
        if mention_re.search(text):
            direct = True
            text = mention_re.sub("", text).strip()

    return direct, text


def _should_answer_in_group(message: Message, text: str, settings: BotSettings) -> bool:
    """Применяет базовые фильтры, морфологический отбор, кулдаун и вероятность."""
    if len(text) < settings.group_min_text_len or len(text) > settings.group_max_text_len:
        return False

    lowered = text.lower()
    if any(marker in lowered for marker in LINK_MARKERS):
        return False

    if not has_juicy_word(text, min_word_len=settings.group_min_word_len):
        return False

    chat_id = message.chat.id
    now = time.monotonic()
    previous = last_reply_at.get(chat_id)
    if previous is not None and now - previous < settings.group_cooldown_sec:
        return False

    if random.random() >= _reply_prob(message, settings):
        return False

    last_reply_at[chat_id] = now
    return True


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Отвечает на ``/start`` приветствием."""
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Отвечает на ``/help`` кратким описанием бота."""
    await message.answer(HELP_TEXT)


@router.message(Command("chance"))
async def cmd_chance(message: Message, settings: BotSettings | None = None) -> None:
    """Показывает или меняет вероятность случайного ответа в групповом чате."""
    if not _is_group(message):
        await message.answer(CHANCE_PRIVATE_TEXT)
        return

    if settings is None:
        settings = _default_settings()

    chat_id = message.chat.id
    argument = _command_argument(message.text or "")

    if argument is None:
        current = chat_reply_prob.get(chat_id, settings.group_reply_prob)
        await message.answer(CHANCE_CURRENT_TEXT.format(percent=_format_percent(current)))
        return

    percent = _parse_percent(argument)
    if percent is None:
        await message.answer(CHANCE_USAGE_TEXT)
        return

    chat_reply_prob[chat_id] = percent / 100
    await message.answer(CHANCE_SET_TEXT.format(percent=_format_percent(percent / 100)))


@router.message(Command("mute"))
async def cmd_mute(message: Message) -> None:
    """Усыпляет бота в групповом чате на указанное число минут."""
    if not _is_group(message):
        await message.answer(MUTE_PRIVATE_TEXT)
        return

    argument = _command_argument(message.text or "")
    if argument is None:
        minutes = MUTE_DEFAULT_MINUTES
    else:
        parsed = _parse_mute_minutes(argument)
        if parsed is None:
            await message.answer(MUTE_USAGE_TEXT)
            return
        minutes = parsed

    muted_until[message.chat.id] = time.monotonic() + minutes * 60
    await message.answer(MUTE_SET_TEXT.format(minutes=minutes))


@router.message(Command("unmute"))
async def cmd_unmute(message: Message) -> None:
    """Досрочно снимает мут в групповом чате."""
    if not _is_group(message):
        await message.answer(UNMUTE_PRIVATE_TEXT)
        return

    muted_until.pop(message.chat.id, None)
    await message.answer(UNMUTE_TEXT)


@router.message(
    F.text & ~F.text.startswith("/"),
    F.chat.type.in_({"private", "group", "supergroup"}),
)
async def handle_text(
    message: Message,
    llm: LLMClient,
    settings: BotSettings | None = None,
    bot: Bot | None = None,
) -> None:
    """Хуефицирует любое личное сообщение или подходящее сообщение в группе."""
    text = (message.text or "").strip()
    if not text:
        return

    if settings is None:
        settings = _default_settings()

    if _is_group(message):
        if _is_muted(message):
            return
        direct, text = await _direct_address(message, bot, text)
        if not direct and not _should_answer_in_group(message, text, settings):
            return

    try:
        answer = await llm.chat(text)
    except LLMError:
        logger.warning("LLM недоступен, использую локальное преобразование", exc_info=True)
        answer = _local_huefy(text)

    await message.answer(answer)

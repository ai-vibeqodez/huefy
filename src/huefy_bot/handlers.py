"""Хендлеры Telegram-бота: команды и хуефикация любого текста."""

from __future__ import annotations

import logging
import random
import re
import time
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
    "Команды: /start, /help."
)


def _local_huefy(text: str) -> str:
    """Резервное преобразование без LLM: хуефицирует последнее слово фразы."""
    words = text.split()
    return huefy(words[-1] if words else text)


def _default_settings() -> BotSettings:
    """Настройки с дефолтами на случай прямого вызова хендлера без контекста."""
    return BotSettings(
        _env_file=None,  # type: ignore[call-arg]
        bot_token=SecretStr(""),
        group_reply_prob=0.2,
        group_cooldown_sec=60,
        group_min_text_len=5,
        group_max_text_len=120,
        group_min_word_len=6,
    )


def _is_group(message: Message) -> bool:
    """Возвращает True для групповых и супергрупповых чатов."""
    chat = getattr(message, "chat", None)
    return getattr(chat, "type", None) in {"group", "supergroup"}


def _direct_address(message: Message, bot: Bot | None, text: str) -> tuple[bool, str]:
    """Проверяет reply на бота или упоминание ``@username`` и вырезает упоминание."""
    if bot is None:
        return False, text

    bot_id = getattr(bot, "id", None)
    reply = getattr(message, "reply_to_message", None)
    reply_from = getattr(reply, "from_user", None) if reply is not None else None
    reply_from_id = getattr(reply_from, "id", None) if reply_from is not None else None
    direct = bot_id is not None and reply_from_id == bot_id

    username = getattr(bot, "username", None)
    if isinstance(username, str) and username:
        mention_re = re.compile(
            rf"@{re.escape(username.lstrip('@'))}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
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

    if random.random() >= settings.group_reply_prob:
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
        effective_bot: Bot | None = bot
        if effective_bot is None:
            effective_bot = getattr(message, "bot", None)
        direct, text = _direct_address(message, effective_bot, text)
        if not direct and not _should_answer_in_group(message, text, settings):
            return

    try:
        answer = await llm.chat(text)
    except LLMError:
        logger.warning("LLM недоступен, использую локальное преобразование", exc_info=True)
        answer = _local_huefy(text)

    await message.answer(answer)

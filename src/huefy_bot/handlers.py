"""Хендлеры Telegram-бота: команды и хуефикация любого текста."""

from __future__ import annotations

import logging
from typing import Final

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from huefy_bot.llm_client import LLMClient, LLMError
from huefy_core import huefy

logger = logging.getLogger(__name__)

router = Router(name="huefy")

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
async def handle_text(message: Message, llm: LLMClient) -> None:
    """Хуефицирует любое текстовое сообщение в личном или групповом чате."""
    text = (message.text or "").strip()
    if not text:
        return

    try:
        answer = await llm.chat(text)
    except LLMError:
        logger.warning("LLM недоступен, использую локальное преобразование", exc_info=True)
        answer = _local_huefy(text)

    await message.answer(answer)

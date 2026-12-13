"""Тесты хендлеров huefy_bot и фильтра текстовых сообщений."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from aiogram.types import Chat, Message

from huefy_bot.handlers import HELP_TEXT, START_TEXT, cmd_help, cmd_start, handle_text, router
from huefy_bot.llm_client import LLMClient, LLMError


def make_message(text: str) -> MagicMock:
    message = MagicMock(spec=Message)
    message.text = text
    message.answer = AsyncMock()
    return message


def make_llm(answer: str) -> MagicMock:
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(return_value=answer)
    return llm


def make_real_message(text: str, chat_type: str) -> Message:
    return Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=-100, type=chat_type),  # type: ignore[arg-type]
        text=text,
    )


def text_handler() -> object:
    return next(h for h in router.message.handlers if h.callback is handle_text)


async def test_start_and_help_answer() -> None:
    start_message = make_message("/start")
    help_message = make_message("/help")

    await cmd_start(start_message)
    await cmd_help(help_message)

    start_message.answer.assert_awaited_once_with(START_TEXT)
    help_message.answer.assert_awaited_once_with(HELP_TEXT)


async def test_handle_text_returns_llm_answer() -> None:
    message = make_message("вкусная горячая пицца")
    llm = make_llm("хуицца")

    await handle_text(message, llm)

    llm.chat.assert_awaited_once_with("вкусная горячая пицца")
    message.answer.assert_awaited_once_with("хуицца")


async def test_handle_text_falls_back_to_local_huefy() -> None:
    message = make_message("вкусная горячая пицца")
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(side_effect=LLMError("down"))

    await handle_text(message, llm)

    message.answer.assert_awaited_once_with("хуицца")


async def test_handle_text_ignores_empty_text() -> None:
    message = make_message("   ")
    llm = make_llm("хуицца")

    await handle_text(message, llm)

    llm.chat.assert_not_awaited()
    message.answer.assert_not_awaited()


async def test_text_filter_accepts_text_in_all_supported_chats() -> None:
    handler = text_handler()
    for chat_type in ("private", "group", "supergroup"):
        message = make_real_message("пицца", chat_type)
        results = [await filter_object.call(message) for filter_object in handler.filters]  # type: ignore[attr-defined]
        assert results == [True, True]


async def test_text_filter_rejects_commands() -> None:
    handler = text_handler()
    message = make_real_message("/start", "group")

    first_filter = handler.filters[0]  # type: ignore[attr-defined]
    assert await first_filter.call(message) is False

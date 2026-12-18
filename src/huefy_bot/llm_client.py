"""Асинхронный клиент OpenAI-совместимого ``/v1/chat/completions``."""

from __future__ import annotations

from typing import Final

import httpx

from huefy_bot.config import BotSettings

REQUEST_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(30.0, connect=5.0)


class LLMError(RuntimeError):
    """Ошибка запроса к LLM или некорректный ответ сервера."""


class LLMClient:
    """Минимальный клиент llama-server с таймаутами и обработкой ошибок."""

    def __init__(
        self,
        settings: BotSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Создаёт HTTP-клиент; ``transport`` нужен для подмены в тестах.

        Args:
            settings: Настройки подключения и модели.
            transport: Альтернативный httpx-транспорт (например, MockTransport).
        """
        self._model = settings.llm_model
        self._api_key = settings.llm_api_key.get_secret_value()
        self._client = httpx.AsyncClient(
            base_url=f"{settings.llm_base_url.rstrip('/')}/",
            timeout=REQUEST_TIMEOUT,
            transport=transport,
        )

    async def chat(self, text: str) -> str:
        """Отправляет сообщение модели и возвращает текст ответа.

        Args:
            text: Пользовательский текст.

        Returns:
            Ответ модели без окружающих пробелов.

        Raises:
            LLMError: Сервер недоступен, вернул ошибку или некорректный JSON.
        """
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "max_tokens": 48,
        }

        try:
            response = await self._client.post(
                "chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError("не удалось получить ответ от LLM") from exc  # noqa: TRY003

        return _extract_content(response.json())

    async def aclose(self) -> None:
        """Закрывает нижележащий HTTP-клиент."""
        await self._client.aclose()


def _extract_content(payload: object) -> str:
    """Достаёт ``choices[0].message.content`` из ответа или поднимает ``LLMError``."""
    if not isinstance(payload, dict):
        raise LLMError("некорректный ответ LLM: ожидался JSON-объект")  # noqa: TRY003

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("некорректный ответ LLM: нет choices")  # noqa: TRY003

    choice = choices[0]
    if not isinstance(choice, dict):
        raise LLMError("некорректный ответ LLM: choice не объект")  # noqa: TRY003

    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMError("некорректный ответ LLM: нет message")  # noqa: TRY003

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMError("некорректный ответ LLM: пустой content")  # noqa: TRY003

    return content.strip()

"""Публичный доступ к персистентному состоянию бота."""

from huefy_bot.settings import (
    DEFAULT_STATE_PATH,
    STATE_VERSION,
    load_state,
    save_state,
)

__all__ = [
    "DEFAULT_STATE_PATH",
    "STATE_VERSION",
    "load_state",
    "save_state",
]

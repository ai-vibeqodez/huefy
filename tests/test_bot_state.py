"""Тесты персистентного состояния huefy_bot (JSON side-car)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from huefy_bot.config import BotSettings
from huefy_bot.settings import ChatSettings, chat_settings
from huefy_bot.state import (
    DEFAULT_STATE_PATH,
    configure_state,
    get_state_path,
    last_reply_at,
    load_state,
    muted_until,
    save_state,
)


def make_settings(**overrides: object) -> BotSettings:
    values: dict[str, object] = {
        "bot_token": "123:abc",
        "state_path": "outputs/state.json",
    }
    values.update(overrides)
    return BotSettings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _clear_state(tmp_path: Path) -> None:
    configure_state(tmp_path / "state.json")
    chat_settings.clear()
    muted_until.clear()
    last_reply_at.clear()


def test_state_path_default() -> None:
    assert make_settings().state_path == "outputs/state.json"
    assert DEFAULT_STATE_PATH == "outputs/state.json"


def test_save_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "state.json"

    save_state(path)

    assert path.exists()
    assert get_state_path() == path


def test_save_load_roundtrip_settings_and_mute(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    override = ChatSettings(
        group_reply_prob=0.5,
        group_cooldown_sec=15,
        group_min_text_len=3,
        group_max_text_len=80,
        group_min_word_len=4,
    )
    chat_settings[-100] = override
    muted_until[-100] = 2_000_000_000.0

    save_state(path)

    chat_settings.clear()
    muted_until.clear()
    last_reply_at.clear()
    load_state(path, now=1_000_000_000.0)

    assert chat_settings == {-100: override}
    assert muted_until == {-100: 2_000_000_000.0}


def test_load_drops_expired_mutes(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    muted_until[-100] = 900.0
    muted_until[-200] = 2_000.0
    save_state(path)

    muted_until.clear()
    load_state(path, now=1_000.0)

    assert muted_until == {-200: 2_000.0}


def test_load_drops_stale_last_reply(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    last_reply_at[-100] = 500.0
    last_reply_at[-200] = 950.0
    save_state(path)

    last_reply_at.clear()
    load_state(path, defaults=make_settings(group_cooldown_sec=60), now=1_000.0)

    # Для -100 прошло 500 секунд (> 60), для -200 — 50 (< 60).
    assert last_reply_at == {-200: 950.0}


def test_load_corrupted_json_falls_back_to_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "state.json"
    path.write_text("{not-json", encoding="utf-8")
    chat_settings[-100] = ChatSettings(group_reply_prob=0.5)
    muted_until[-100] = 2_000_000_000.0

    with caplog.at_level("WARNING", logger="huefy_bot.state"):
        load_state(path)

    assert chat_settings == {}
    assert muted_until == {}
    assert any(record.levelname == "WARNING" for record in caplog.records)


def test_load_non_object_payload_falls_back_to_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    with caplog.at_level("WARNING", logger="huefy_bot.state"):
        load_state(path)

    assert chat_settings == {}
    assert muted_until == {}
    assert caplog.records


def test_load_skips_foreign_entries_without_failing(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "chat_settings": {
                    "not-a-chat": {"group_reply_prob": 0.5},
                    "-100": {"group_reply_prob": "oops"},
                    "-200": ChatSettings(group_reply_prob=0.25).as_dict(),
                },
                "muted_until": {"-100": "soon", "-200": 2_000_000_000.0},
                "last_reply_at": "unexpected",
            }
        ),
        encoding="utf-8",
    )

    load_state(path, now=1_000.0)

    assert chat_settings == {-200: ChatSettings(group_reply_prob=0.25)}
    assert muted_until == {-200: 2_000_000_000.0}
    assert last_reply_at == {}


def test_load_missing_file_keeps_defaults(tmp_path: Path) -> None:
    load_state(tmp_path / "missing.json")

    assert chat_settings == {}
    assert muted_until == {}
    assert last_reply_at == {}

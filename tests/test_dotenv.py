"""Tests for the optional local ``.env`` loader in ``src/config.py``.

The loader exists so a developer can keep API keys out of git without
installing ``python-dotenv``. Its safety rules are what matter:

* a shell environment variable always wins over the file,
* empty values never mask a key configured elsewhere,
* a missing or unreadable file is a silent no-op.
"""

from __future__ import annotations

import os

from src import config


def _write(path, text: str):
    path.write_text(text, encoding="utf-8")
    return path


def test_shell_variable_wins_over_file(tmp_path, monkeypatch):
    env_file = _write(tmp_path / ".env", "PP_TEST_KEY=from_file\n")
    monkeypatch.setenv("PP_TEST_KEY", "from_shell")
    monkeypatch.delenv("PP_TEST_KEY", raising=False)
    monkeypatch.setenv("PP_TEST_KEY", "from_shell")

    config._load_dotenv(env_file)

    assert os.environ["PP_TEST_KEY"] == "from_shell"


def test_unset_variable_is_loaded(tmp_path, monkeypatch):
    env_file = _write(tmp_path / ".env", "PP_TEST_KEY=from_file\n")
    monkeypatch.delenv("PP_TEST_KEY", raising=False)

    config._load_dotenv(env_file)

    assert os.environ["PP_TEST_KEY"] == "from_file"
    monkeypatch.delenv("PP_TEST_KEY", raising=False)


def test_empty_value_is_skipped(tmp_path, monkeypatch):
    """A placeholder ``KEY=`` must not mask a key set elsewhere."""
    monkeypatch.delenv("PP_EMPTY_KEY", raising=False)
    env_file = _write(tmp_path / ".env", "PP_EMPTY_KEY=\n")

    config._load_dotenv(env_file)

    assert "PP_EMPTY_KEY" not in os.environ


def test_quotes_and_comments(tmp_path, monkeypatch):
    env_file = _write(
        tmp_path / ".env",
        '# a comment\nPP_QUOTED="quoted value"\nNOT_A_KEY_LINE\n\n',
    )
    monkeypatch.delenv("PP_QUOTED", raising=False)

    config._load_dotenv(env_file)

    assert os.environ["PP_QUOTED"] == "quoted value"
    assert "NOT_A_KEY_LINE" not in os.environ
    monkeypatch.delenv("PP_QUOTED", raising=False)


def test_missing_file_is_noop(tmp_path):
    # Must not raise.
    config._load_dotenv(tmp_path / "does_not_exist.env")

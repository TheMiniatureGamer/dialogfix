"""
Unit tests for the CLI entry point (app_cli.main).

Only argument handling and early exits are tested - no engine init,
no FFmpeg runs.
"""
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import app_cli


def test_cli_missing_input_exits_with_argparse_error(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app_cli.py"])
    with pytest.raises(SystemExit) as exc:
        app_cli.main()
    assert exc.value.code == 2  # argparse usage error


def test_cli_nonexistent_path_exits_with_error(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv",
                        ["app_cli.py", "-i", str(tmp_path / "does_not_exist.mp4")])
    with pytest.raises(SystemExit) as exc:
        app_cli.main()
    assert exc.value.code == 1


def test_cli_empty_folder_exits_cleanly(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["app_cli.py", "-i", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        app_cli.main()
    assert exc.value.code == 0

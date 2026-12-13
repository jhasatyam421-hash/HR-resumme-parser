"""Tests for bundled resource and per-user application paths."""

from pathlib import Path
import sys

import pytest

from src import paths


def test_resource_path_uses_pyinstaller_bundle_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resolve bundled resources relative to PyInstaller's extraction directory."""
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert paths.resource_path("models/model.bin") == tmp_path / "models" / "model.bin"


def test_resource_path_uses_project_root_in_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve development resources relative to the project root."""
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    project_root = Path(paths.__file__).resolve().parent.parent

    assert paths.resource_path("models/model.bin") == project_root / "models" / "model.bin"


def test_get_user_data_dir_uses_local_app_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Create the application directory below Windows LocalAppData."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    data_directory = paths.get_user_data_dir()

    assert data_directory == tmp_path / "HRAssistant"
    assert data_directory.is_dir()

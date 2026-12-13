"""Resolve bundled resources and writable per-user application data paths."""

import os
from pathlib import Path
import sys


def resource_path(relative_path: str | Path) -> Path:
    """Return a resource path from the PyInstaller bundle or project directory."""
    bundle_directory = getattr(sys, "_MEIPASS", None)
    if bundle_directory is None:
        bundle_directory = Path(__file__).resolve().parent.parent
    return Path(bundle_directory) / relative_path


def get_user_data_dir(app_name: str = "HRAssistant") -> Path:
    """Create and return the platform-appropriate writable application directory."""
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        base_directory = Path(local_app_data)
    elif sys.platform == "win32":
        base_directory = Path.home() / "AppData" / "Local"
    else:
        base_directory = Path.home() / ".local" / "share"

    data_directory = base_directory / app_name
    data_directory.mkdir(parents=True, exist_ok=True)
    return data_directory

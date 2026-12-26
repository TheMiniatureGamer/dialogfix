"""Shared constants for the GUI package.

Kept in a separate module so that the main window and the mixins can
import them without creating circular imports.
"""
import os
import tempfile
from pathlib import Path

from core.settings import (
    AUDIO_CODECS,
    AUDIO_SAMPLE_RATES,
    BACKGROUND_FILTERS,
    DENOISE_MODES,
    MIX_MODES,
    normalize_background_filter,
    normalize_denoise_mode,
    normalize_mix_mode,
)

# Project root (two levels up: gui/constants.py -> project root)
BASE_DIR = Path(__file__).resolve().parent.parent

# Redirect temp files to local temp_audio to avoid cluttering C:
TEMP_DIR = BASE_DIR / "temp_audio"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
tempfile.tempdir = str(TEMP_DIR)

# User configuration file (gitignored; see config.example.json)
CONFIG_FILE = BASE_DIR / "config.json"
LOGO_PATH = BASE_DIR / "gui" / "Logo.png"

MEDIA_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".wav", ".mp3", ".flac")
DEFAULT_MDX_MODEL = BASE_DIR / "models" / "UVR-MDX-NET-Inst_HQ_3.onnx"

__all__ = [
    "AUDIO_CODECS",
    "AUDIO_SAMPLE_RATES",
    "BACKGROUND_FILTERS",
    "BASE_DIR",
    "CONFIG_FILE",
    "DEFAULT_MDX_MODEL",
    "DENOISE_MODES",
    "LOGO_PATH",
    "MEDIA_EXTENSIONS",
    "MIX_MODES",
    "TEMP_DIR",
    "normalize_background_filter",
    "normalize_denoise_mode",
    "normalize_mix_mode",
]

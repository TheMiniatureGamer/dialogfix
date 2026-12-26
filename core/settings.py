"""Shared processing settings, explicit DSP mode Enums, and legacy config migration.

Pure Python standard-library module with zero GUI dependencies so both
``core/`` DSP code, ``app_cli.py``, and ``app_gui.py`` can share identical
validation, defaults, and option lists.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

# Output audio format options: display name -> (ffmpeg codec, bitrates, default bitrate)
AUDIO_CODECS: dict[str, tuple[str, list[str], str]] = {
    "AAC":  ("aac",        ["96k", "128k", "160k", "192k", "224k", "256k", "320k"], "192k"),
    "AC-3": ("ac3",        ["384k", "448k", "512k", "640k"], "512k"),
    "MP3":  ("libmp3lame", ["128k", "160k", "192k", "224k", "256k", "320k"], "192k"),
    "Opus": ("libopus",    ["96k", "128k", "160k", "192k", "256k"], "160k"),
}
AUDIO_SAMPLE_RATES: list[str] = ["48000", "44100", "32000", "96000"]


class DenoiseMode(str, Enum):
    """Supported vocal de-noise algorithms."""

    OFF = "Off"
    MILD_DSP = "Mild DSP (6 dB)"
    MEDIUM_DSP = "Medium DSP (10 dB)"
    STRONG_DSP = "Strong DSP (14 dB)"
    DPDFNET_12 = "AI DPDFNet-HR (12 dB - Natural)"
    DPDFNET_18 = "AI DPDFNet-HR (18 dB - Strong)"
    DPDFNET_UNCAPPED = "AI DPDFNet-HR (Uncapped - Deep)"
    DPDFNET_BIDIRECTIONAL = "AI DPDFNet-HR (Bidirectional - Zero Tail)"
    GTCRN = "AI GTCRN (Complex STFT)"

    @property
    def is_ai(self) -> bool:
        """Return True if this mode runs an ONNX speech-enhancement model."""
        return self in (
            DenoiseMode.DPDFNET_12,
            DenoiseMode.DPDFNET_18,
            DenoiseMode.DPDFNET_UNCAPPED,
            DenoiseMode.DPDFNET_BIDIRECTIONAL,
            DenoiseMode.GTCRN,
        )

    @property
    def is_dsp(self) -> bool:
        """Return True if this mode uses an FFmpeg FFT denoiser."""
        return self in (
            DenoiseMode.MILD_DSP,
            DenoiseMode.MEDIUM_DSP,
            DenoiseMode.STRONG_DSP,
        )

    @classmethod
    def from_value(cls, raw: Any) -> "DenoiseMode":
        """Parse canonical values, bools, or legacy config strings into a DenoiseMode."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, bool):
            return cls.MEDIUM_DSP if raw else cls.OFF
        if not isinstance(raw, str):
            return cls.OFF
        s = raw.strip()
        if not s:
            return cls.OFF
        try:
            return cls(s)
        except ValueError:
            pass

        if s in ("Mild (6 dB)", "Mild DSP (6 dB)"):
            return cls.MILD_DSP
        if s in ("Medium (10 dB)", "Medium DSP (10 dB)", "Medium"):
            return cls.MEDIUM_DSP
        if s in ("Strong (14 dB)", "Strong DSP (14 dB)"):
            return cls.STRONG_DSP
        if "Bidirectional" in s or "Zero Tail" in s:
            return cls.DPDFNET_BIDIRECTIONAL
        if "Uncapped" in s or "Deep" in s:
            return cls.DPDFNET_UNCAPPED
        if "18" in s:
            return cls.DPDFNET_18
        if "GTCRN" in s:
            return cls.GTCRN
        if "DPDFNet" in s or "AI" in s or "RNNoise" in s:
            return cls.DPDFNET_12
        if "6" in s:
            return cls.MILD_DSP
        if "14" in s:
            return cls.STRONG_DSP
        if "10" in s:
            return cls.MEDIUM_DSP
        return cls.OFF


class BackgroundFilter(str, Enum):
    """Supported background (instrumental) stem filters."""

    OFF = "Off"
    CINEMA_BANDPASS = "Cinema Bandpass"
    GENTLE_EXPANDER = "Gentle Expander"
    SPECTRAL_SUBTRACTION = "Spectral Subtraction"
    HYBRID_CLEAN_1 = "Hybrid Clean 1 (FFmpeg)"
    HYBRID_CLEAN_2 = "Hybrid Clean 2 (STFT)"
    MUTED = "Muted (0%)"

    @property
    def is_stft(self) -> bool:
        """Return True if this filter runs Python/SciPy STFT cleanup before FFmpeg."""
        return self in (
            BackgroundFilter.SPECTRAL_SUBTRACTION,
            BackgroundFilter.HYBRID_CLEAN_2,
        )

    @classmethod
    def from_value(cls, raw: Any) -> "BackgroundFilter":
        """Parse canonical values or legacy config strings into a BackgroundFilter."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, str):
            return cls.OFF
        s = raw.strip()
        if not s:
            return cls.OFF
        try:
            return cls(s)
        except ValueError:
            pass

        if s in ("Hybrid Clean", "Hybrid", "Hybrid Clean 2"):
            return cls.HYBRID_CLEAN_2
        if s == "Hybrid Clean 1":
            return cls.HYBRID_CLEAN_1
        if s == "Spectral Clean":
            return cls.SPECTRAL_SUBTRACTION
        return cls.OFF


class MixMode(str, Enum):
    """Final mix mastering / loudness modes."""

    STANDARD = "Off (Standard)"
    FLOAT_GATE = "FLOAT + Gate (Loudnorm)"
    FLOAT_GATE_CAP = "FLOAT + Gate + Cap (+28 dB)"

    @property
    def use_float_and_gate(self) -> bool:
        """Return True if 32-bit float stems + vocal silence gating are active."""
        return self != MixMode.STANDARD

    @property
    def use_gain_cap(self) -> bool:
        """Return True if bounded +28 dB gain + limiter replaces EBU loudnorm."""
        return self == MixMode.FLOAT_GATE_CAP

    @classmethod
    def from_value(cls, raw: Any) -> "MixMode":
        """Parse canonical values or legacy strings into a MixMode."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, str):
            return cls.STANDARD
        s = raw.strip()
        if not s or s in ("Off", "Standard"):
            return cls.STANDARD
        try:
            return cls(s)
        except ValueError:
            pass

        if "Cap" in s or "28" in s:
            return cls.FLOAT_GATE_CAP
        if "FLOAT" in s or "Gate" in s:
            return cls.FLOAT_GATE
        return cls.STANDARD


DENOISE_MODES: list[str] = [m.value for m in DenoiseMode]
BACKGROUND_FILTERS: list[str] = [m.value for m in BackgroundFilter]
MIX_MODES: list[str] = [m.value for m in MixMode]


def normalize_denoise_mode(value: Any) -> str:
    """Map legacy or invalid denoise mode names to current UI options."""
    return DenoiseMode.from_value(value).value


def normalize_background_filter(value: Any) -> str:
    """Map legacy background filter names to current UI options."""
    return BackgroundFilter.from_value(value).value


def normalize_mix_mode(value: Any) -> str:
    """Map legacy or invalid mix mode names to current UI options."""
    return MixMode.from_value(value).value


def _normalize_compressor(raw: Any, default: str = "-25:4:0.2:500:8") -> str:
    if not isinstance(raw, str):
        return default
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) != 5:
        return default
    try:
        for p in parts:
            float(p)
    except ValueError:
        return default
    return ":".join(parts)


@dataclass
class ProcessingSettings:
    """Validated audio reconstruction and output format settings shared by GUI and CLI."""

    bg_vol: float = 0.15
    lufs: float = -14.7
    compressor: str = "-25:4:0.2:500:8"
    keep_original: bool = True
    dehum: bool = True
    declick: bool = False
    soft_expander: bool = False
    denoise_level: DenoiseMode = DenoiseMode.DPDFNET_12
    background_filter: BackgroundFilter = BackgroundFilter.HYBRID_CLEAN_1
    mix_mode: MixMode = MixMode.STANDARD
    audio_codec: str = "AAC"
    audio_sample_rate: int = 48000
    audio_bitrate: str = "192k"

    @property
    def ffmpeg_audio_codec(self) -> str:
        """Return the FFmpeg encoder name corresponding to ``audio_codec``."""
        entry = AUDIO_CODECS.get(self.audio_codec)
        return entry[0] if entry is not None else "aac"

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        *,
        default_lufs: float = -14.7,
        default_soft_expander: bool = False,
    ) -> "ProcessingSettings":
        """Construct validated settings from a config/CLI dict, migrating legacy values."""
        cfg = data if isinstance(data, dict) else {}

        try:
            bg_vol = max(0.0, min(1.0, float(cfg.get("bg_vol", 0.15))))
        except (TypeError, ValueError):
            bg_vol = 0.15

        try:
            lufs = max(-36.0, min(-5.0, float(cfg.get("lufs", default_lufs))))
        except (TypeError, ValueError):
            lufs = default_lufs

        compressor = _normalize_compressor(cfg.get("compressor"))

        raw_codec = cfg.get("audio_codec", "AAC")
        if raw_codec not in AUDIO_CODECS and isinstance(raw_codec, str):
            # Also accept an FFmpeg codec id (e.g. "aac", "ac3", "libmp3lame", "libopus")
            raw_low = raw_codec.strip().lower()
            raw_codec = next(
                (k for k, (ff_name, _, _) in AUDIO_CODECS.items() if ff_name == raw_low),
                "AAC",
            )
        audio_codec = raw_codec if raw_codec in AUDIO_CODECS else "AAC"

        try:
            sample_rate = int(cfg.get("audio_sample_rate", 48000))
        except (TypeError, ValueError):
            sample_rate = 48000
        if str(sample_rate) not in AUDIO_SAMPLE_RATES:
            sample_rate = 48000

        valid_bitrates, default_bitrate = AUDIO_CODECS[audio_codec][1], AUDIO_CODECS[audio_codec][2]
        raw_bitrate = cfg.get("audio_bitrate", default_bitrate)
        audio_bitrate = raw_bitrate if raw_bitrate in valid_bitrates else default_bitrate

        if "denoise_level" in cfg and cfg["denoise_level"] is not None:
            denoise_mode = DenoiseMode.from_value(cfg["denoise_level"])
        elif "denoise" in cfg and cfg["denoise"] is not None:
            denoise_mode = DenoiseMode.from_value(cfg["denoise"])
        else:
            denoise_mode = DenoiseMode.DPDFNET_12

        bg_filter = BackgroundFilter.from_value(
            cfg.get("background_filter", BackgroundFilter.HYBRID_CLEAN_1.value)
        )
        mix_mode = MixMode.from_value(cfg.get("mix_mode", MixMode.STANDARD.value))

        return cls(
            bg_vol=bg_vol,
            lufs=lufs,
            compressor=compressor,
            keep_original=bool(cfg.get("keep_original", True)),
            dehum=bool(cfg.get("dehum", True)),
            declick=bool(cfg.get("declick", False)),
            soft_expander=bool(cfg.get("soft_expander", default_soft_expander)),
            denoise_level=denoise_mode,
            background_filter=bg_filter,
            mix_mode=mix_mode,
            audio_codec=audio_codec,
            audio_sample_rate=sample_rate,
            audio_bitrate=audio_bitrate,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings to a JSON-compatible dictionary."""
        return {
            "bg_vol": round(float(self.bg_vol), 3),
            "lufs": round(float(self.lufs), 2),
            "compressor": self.compressor,
            "keep_original": bool(self.keep_original),
            "dehum": bool(self.dehum),
            "declick": bool(self.declick),
            "soft_expander": bool(self.soft_expander),
            "denoise": self.denoise_level != DenoiseMode.OFF,
            "denoise_level": self.denoise_level.value,
            "background_filter": self.background_filter.value,
            "mix_mode": self.mix_mode.value,
            "audio_codec": self.audio_codec,
            "audio_sample_rate": int(self.audio_sample_rate),
            "audio_bitrate": self.audio_bitrate,
        }

    def to_mix_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for ``AudioProcessor.mix_and_process``."""
        return {
            "vocal_params": self.compressor,
            "background_volume": float(self.bg_vol),
            "target_lufs": float(self.lufs),
            "keep_original_audio": bool(self.keep_original),
            "audio_codec": self.ffmpeg_audio_codec,
            "audio_bitrate": self.audio_bitrate,
            "sample_rate": int(self.audio_sample_rate),
            "dehum": bool(self.dehum),
            "denoise": self.denoise_level.value,
            "soft_expander": bool(self.soft_expander),
            "background_filter": self.background_filter.value,
            "mix_mode": self.mix_mode.value,
        }

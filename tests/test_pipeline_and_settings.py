"""Tests for core.settings (Enums, ProcessingSettings) and core.pipeline.process_file."""
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.pipeline import process_file  # noqa: E402
from core.settings import (  # noqa: E402
    BACKGROUND_FILTERS,
    DENOISE_MODES,
    MIX_MODES,
    BackgroundFilter,
    DenoiseMode,
    MixMode,
    ProcessingSettings,
)


def test_denoise_mode_enum_and_legacy_migration():
    assert DenoiseMode.from_value(None) == DenoiseMode.OFF
    assert DenoiseMode.from_value(False) == DenoiseMode.OFF
    assert DenoiseMode.from_value(True) == DenoiseMode.MEDIUM_DSP
    assert DenoiseMode.from_value("Mild (6 dB)") == DenoiseMode.MILD_DSP
    assert DenoiseMode.from_value("Strong (14 dB)") == DenoiseMode.STRONG_DSP
    assert DenoiseMode.from_value("AI DPDFNet (Uncapped)") == DenoiseMode.DPDFNET_UNCAPPED
    assert DenoiseMode.from_value("Zero Tail") == DenoiseMode.DPDFNET_BIDIRECTIONAL
    assert DenoiseMode.from_value("DPDFNet 18 dB") == DenoiseMode.DPDFNET_18
    assert DenoiseMode.from_value("AI GTCRN") == DenoiseMode.GTCRN
    assert DenoiseMode.from_value("RNNoise") == DenoiseMode.DPDFNET_12
    assert DenoiseMode.from_value("Unknown") == DenoiseMode.OFF

    assert DenoiseMode.GTCRN.is_ai is True
    assert DenoiseMode.DPDFNET_12.is_ai is True
    assert DenoiseMode.MILD_DSP.is_ai is False
    assert DenoiseMode.MILD_DSP.is_dsp is True
    assert [m.value for m in DenoiseMode] == DENOISE_MODES


def test_background_filter_and_mix_mode_enums():
    assert BackgroundFilter.from_value("Hybrid Clean") == BackgroundFilter.HYBRID_CLEAN_2
    assert BackgroundFilter.from_value("Hybrid") == BackgroundFilter.HYBRID_CLEAN_2
    assert BackgroundFilter.from_value("Hybrid Clean 1") == BackgroundFilter.HYBRID_CLEAN_1
    assert BackgroundFilter.from_value("Spectral Clean") == BackgroundFilter.SPECTRAL_SUBTRACTION
    assert BackgroundFilter.HYBRID_CLEAN_2.is_stft is True
    assert BackgroundFilter.SPECTRAL_SUBTRACTION.is_stft is True
    assert BackgroundFilter.HYBRID_CLEAN_1.is_stft is False
    assert [m.value for m in BackgroundFilter] == BACKGROUND_FILTERS

    assert MixMode.from_value("Off") == MixMode.STANDARD
    assert MixMode.from_value("FLOAT + Gate") == MixMode.FLOAT_GATE
    assert MixMode.from_value("Cap +28 dB") == MixMode.FLOAT_GATE_CAP
    assert MixMode.STANDARD.use_float_and_gate is False
    assert MixMode.FLOAT_GATE.use_float_and_gate is True
    assert MixMode.FLOAT_GATE.use_gain_cap is False
    assert MixMode.FLOAT_GATE_CAP.use_float_and_gate is True
    assert MixMode.FLOAT_GATE_CAP.use_gain_cap is True
    assert [m.value for m in MixMode] == MIX_MODES


def test_processing_settings_roundtrip_validation_and_mix_kwargs():
    raw = {
        "bg_vol": 0.15,
        "lufs": -14.7,
        "compressor": "-25:4:0.2:500:8",
        "keep_original": False,
        "dehum": True,
        "declick": True,
        "soft_expander": False,
        "denoise_level": "DPDFNet 18",
        "background_filter": "Hybrid Clean",
        "mix_mode": "FLOAT + Gate + Cap (+28 dB)",
        "audio_codec": "AC-3",
        "audio_sample_rate": 44100,
        "audio_bitrate": "512k",
    }
    s = ProcessingSettings.from_dict(raw)
    assert s.denoise_level == DenoiseMode.DPDFNET_18
    assert s.background_filter == BackgroundFilter.HYBRID_CLEAN_2
    assert s.mix_mode == MixMode.FLOAT_GATE_CAP
    assert s.ffmpeg_audio_codec == "ac3"

    d = s.to_dict()
    assert ProcessingSettings.from_dict(d) == s

    kw = s.to_mix_kwargs()
    assert kw["audio_codec"] == "ac3"
    assert kw["audio_bitrate"] == "512k"
    assert kw["sample_rate"] == 44100
    assert kw["denoise"] == DenoiseMode.DPDFNET_18.value
    assert kw["background_filter"] == BackgroundFilter.HYBRID_CLEAN_2.value
    assert kw["mix_mode"] == MixMode.FLOAT_GATE_CAP.value

    # Invalid inputs fall back safely
    bad = ProcessingSettings.from_dict(
        {
            "bg_vol": 99.0,
            "lufs": "bad",
            "compressor": "invalid",
            "audio_codec": "UNKNOWN",
            "audio_sample_rate": 12345,
            "audio_bitrate": "9999k",
        }
    )
    assert bad.bg_vol == 1.0
    assert bad.lufs == -14.7
    assert bad.compressor == "-25:4:0.2:500:8"
    assert bad.audio_codec == "AAC"
    assert bad.audio_sample_rate == 48000
    assert bad.audio_bitrate == "192k"

    fresh = ProcessingSettings.from_dict({})
    assert fresh == ProcessingSettings()
    assert fresh.bg_vol == 0.15
    assert fresh.lufs == -14.7
    assert fresh.dehum is True
    assert fresh.declick is False
    assert fresh.soft_expander is False
    assert fresh.denoise_level == DenoiseMode.DPDFNET_12
    assert fresh.background_filter == BackgroundFilter.HYBRID_CLEAN_1
    assert fresh.mix_mode == MixMode.STANDARD
    assert fresh.keep_original is True

    explicit_off = ProcessingSettings.from_dict(
        {"dehum": False, "denoise_level": "Off", "background_filter": "Off"}
    )
    assert explicit_off.dehum is False
    assert explicit_off.denoise_level == DenoiseMode.OFF
    assert explicit_off.background_filter == BackgroundFilter.OFF


def test_process_file_runs_declick_tracks_progress_and_cleans_temp(tmp_path):
    temp_root = tmp_path / "temp_audio"
    temp_root.mkdir()
    inp = tmp_path / "movie.mp4"
    inp.write_bytes(b"video")
    out = tmp_path / "movie_FIXED.mp4"

    calls = []
    stages = []
    progress_vals = []
    logs = []

    class FakeProcessor:
        def extract_audio_from_video(self, src, dst):
            calls.append(("extract", Path(dst).parent))
            Path(dst).write_bytes(b"wav")

        def apply_declick_ar24_wav(self, src, dst, progress_callback=None, cancel_check=None):
            calls.append(("declick", Path(dst).parent))
            if progress_callback:
                progress_callback(1.0)
            Path(dst).write_bytes(b"declicked")
            return Path(dst), 4, 12.5

        def mix_and_process(self, video_file, vocal_wav, instrumental_wav, output_file, **kwargs):
            calls.append(("mix", kwargs["audio_codec"], kwargs["audio_bitrate"], kwargs["sample_rate"]))
            Path(output_file).write_bytes(b"fixed-mp4")

    class FakeEngine:
        active_provider = "CUDAExecutionProvider"

        def separate_audio(self, inp_wav, output_dir, progress_callback=None, cancel_check=None):
            calls.append(("separate", Path(inp_wav).name, Path(output_dir)))
            if progress_callback:
                progress_callback(0.5)
            v = Path(output_dir) / "v.wav"
            i = Path(output_dir) / "i.wav"
            v.write_bytes(b"v")
            i.write_bytes(b"i")
            return v, i

    settings = ProcessingSettings.from_dict({"declick": True, "audio_codec": "Opus", "audio_bitrate": "160k"})
    res = process_file(
        inp,
        out,
        settings,
        FakeProcessor(),
        FakeEngine(),
        temp_root,
        job_prefix="_test_job_",
        on_stage=stages.append,
        on_progress=progress_vals.append,
        on_log=logs.append,
        cancel_check=lambda: False,
    )

    assert res == out
    assert out.exists() and out.read_bytes() == b"fixed-mp4"
    assert [c[0] for c in calls] == ["extract", "declick", "separate", "mix"]
    assert calls[2][1] == "declick.wav"
    assert calls[3][1:] == ("libopus", "160k", 48000)
    assert any("Pre-MDX AR-24 repaired 4 click(s)" in m for m in logs)
    assert any("CUDAExecutionProvider" in s for s in stages)
    assert progress_vals[0] == pytest.approx(0.15)
    assert progress_vals[-1] == pytest.approx(0.90)
    assert list(temp_root.glob("_test_job_*")) == []


def test_process_file_removes_partial_output_and_temp_on_cancel_or_error(tmp_path):
    temp_root = tmp_path / "temp_audio"
    temp_root.mkdir()
    inp = tmp_path / "movie.mp4"
    inp.write_bytes(b"video")
    out = tmp_path / "movie_FIXED.mp4"

    class CancelProcessor:
        def extract_audio_from_video(self, src, dst):
            Path(dst).write_bytes(b"wav")
            Path(out).write_bytes(b"partial")

    with pytest.raises(InterruptedError):
        process_file(
            inp,
            out,
            ProcessingSettings(),
            CancelProcessor(),
            object(),
            temp_root,
            cancel_check=lambda: True,
        )

    assert not out.exists()
    assert list(temp_root.glob("_job_*")) == []

    class BoomProcessor:
        def extract_audio_from_video(self, src, dst):
            Path(out).write_bytes(b"partial")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        process_file(inp, out, ProcessingSettings(), BoomProcessor(), object(), temp_root)

    assert not out.exists()
    assert list(temp_root.glob("_job_*")) == []

"""
Unit tests for core.mdx_engine.MDXEngine.

No ONNX model is loaded: the inference path is exercised with a fake
session, and the STFT/ISTFT math is validated with round-trips.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.mdx_engine import MDXEngine

# ---------------- Construction & providers ----------------

def test_init_defaults_without_model():
    e = MDXEngine()
    assert e.session is None
    assert e.dim_f == 3072
    assert e.dim_t == 256
    assert e.n_fft == 6144
    assert e.hop_length == 1024
    assert e.sample_rate == 44100
    assert e.window.shape == (6144,)
    assert e.active_provider == "CPU"


def test_setup_providers_auto_always_ends_with_cpu():
    e = MDXEngine()
    e._setup_providers("auto")
    assert e.providers[-1] == "CPUExecutionProvider"
    assert len(e.providers) >= 1


def test_setup_providers_cuda_unavailable_falls_back_to_cpu(monkeypatch):
    """Without a CUDA build the preference must degrade to CPU, not crash."""
    import onnxruntime as ort
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    e = MDXEngine()
    e._setup_providers("cuda")
    assert e.providers == ["CPUExecutionProvider"]


def test_setup_providers_directml_unavailable_falls_back_to_cpu():
    e = MDXEngine()
    e._setup_providers("directml")
    assert "CPUExecutionProvider" in e.providers


def test_load_model_missing_file_raises(tmp_path):
    e = MDXEngine()
    with pytest.raises(FileNotFoundError):
        e.load_model(str(tmp_path / "does_not_exist.onnx"))


# ---------------- STFT / ISTFT math ----------------

def _stereo_signal(seconds: float = 1.0, sr: int = 44100) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.5 * np.sin(2 * np.pi * 660 * t)
    return np.column_stack((left, right)).astype(np.float32)


def test_stft_output_shape():
    e = MDXEngine()
    audio = _stereo_signal(1.0).T  # (channels, samples)
    spec = e._stft(audio)
    # (4, dim_f, num_frames): [L_real, L_imag, R_real, R_imag]
    assert spec.shape[0] == 4
    assert spec.shape[1] == e.dim_f
    assert spec.shape[2] > 0
    assert spec.dtype == np.float32


def test_stft_zeroes_first_three_low_bins():
    """A pure 31 Hz tone must leave almost no energy in bins 0-2 (they are hard-zeroed)."""
    e = MDXEngine()
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = (0.8 * np.sin(2 * np.pi * 31 * t)).astype(np.float32)
    audio = np.column_stack((tone, tone)).T  # (channels, samples)
    spec = e._stft(audio)
    # bins 0..2 are zeroed for both channels (real+imag)
    assert np.all(spec[:, :3, :] == 0.0)


def test_istft_stft_roundtrip_preserves_signal():
    """Overlap-add ISTFT must invert the windowed STFT in the interior region."""
    e = MDXEngine()
    audio = _stereo_signal(2.0).T  # _stft expects (channels, samples)
    spec = e._stft(audio)
    restored = e._istft(spec, audio.shape[1])
    # edges lose energy to padding; compare the interior
    margin = e.n_fft
    diff = np.abs(restored[:, margin:-margin] - audio[:, margin:-margin])
    assert diff.max() < 0.05


# ---------------- separate_audio ----------------

def test_separate_audio_requires_loaded_model(tmp_path):
    e = MDXEngine()
    wav = tmp_path / "mix.wav"
    sf.write(str(wav), _stereo_signal(0.5), 44100)
    with pytest.raises(RuntimeError):
        e.separate_audio(str(wav))


class _FakeSession:
    """Stands in for an ONNX session: predicts a zero instrumental stem."""

    def __init__(self):
        self.calls = 0

    def run(self, outputs, inputs):
        self.calls += 1
        spec = inputs["input"]
        zeros = np.zeros_like(spec)
        return [zeros]

    def get_providers(self):
        return ["CPUExecutionProvider"]


def test_separate_audio_with_fake_session(tmp_path):
    """Zero instrumental prediction => vocals == mix, instrumental == 0."""
    e = MDXEngine()
    e.session = _FakeSession()
    e.active_provider = "CPU"

    wav = tmp_path / "mix.wav"
    audio = _stereo_signal(0.5)
    sf.write(str(wav), audio, 44100)

    progress = []
    vocal_path, inst_path = e.separate_audio(
        str(wav), output_dir=str(tmp_path), progress_callback=progress.append)

    assert Path(vocal_path).name == "mix_(Vocals).wav"
    assert Path(inst_path).name == "mix_(Instrumental).wav"
    assert Path(vocal_path).is_file()
    assert Path(inst_path).is_file()

    vocal, sr_v = sf.read(str(vocal_path), dtype="float32")
    inst, _ = sf.read(str(inst_path), dtype="float32")
    assert sr_v == 44100
    assert vocal.shape == audio.shape
    # instrumental is (near) zero
    assert np.abs(inst).max() < 1e-3
    # vocals = mix - instrumental * compensate ~= mix
    assert np.abs(vocal - audio).max() < 0.05
    # progress callback ran and ended at 1.0
    assert progress and progress[-1] == 1.0


def test_separate_audio_normalizes_peak_above_one(tmp_path):
    """Inputs peaking above 1.0 are normalized before inference and restored after.

    The output is written as PCM_16, so a restored >1.0 peak shows up as
    clipping at the 16-bit ceiling (a wide flat top). If the scale were
    NOT restored, the sine would peak at exactly 1.0 with no flat top.
    """
    e = MDXEngine()
    e.session = _FakeSession()
    e.active_provider = "CPU"

    audio = _stereo_signal(0.5) * 2.4  # amplitude 0.5 * 2.4 = 1.2 > 1.0
    wav = tmp_path / "loud.wav"
    sf.write(str(wav), audio, 44100)

    vocal_path, _ = e.separate_audio(str(wav), output_dir=str(tmp_path))
    vocal, _ = sf.read(str(vocal_path), dtype="float32")
    # ~37% of a 1.2-amplitude sine sits at the PCM_16 ceiling after clipping;
    # an unrestored (amplitude 1.0) sine would have <3% there.
    at_ceiling = (np.abs(vocal) > 0.999).sum()
    assert at_ceiling > 0.10 * vocal.size

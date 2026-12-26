"""
Unit tests for core.audio_processor.

Pure-math paths (de-hum filters) are always tested. FFmpeg-dependent
paths are skipped when no FFmpeg binary is available on the machine.
"""
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.audio_processor import AudioProcessor, find_ffmpeg, find_ffprobe
from gui.constants import BACKGROUND_FILTERS, normalize_background_filter

HAS_FFMPEG = shutil.which("ffmpeg") is not None


# ---------------- Binary discovery ----------------

def test_find_ffmpeg_returns_existing_binary():
    path = find_ffmpeg()
    assert isinstance(path, str)
    assert Path(path).is_file()


def test_find_ffmpeg_raises_when_unavailable(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    fake = types.ModuleType("imageio_ffmpeg")

    def _raise():
        raise ImportError("no bundled ffmpeg")
    fake.get_ffmpeg_exe = _raise
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    with pytest.raises(FileNotFoundError):
        find_ffmpeg()


def test_find_ffprobe_does_not_crash_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    # No sibling next to a (nonexistent) ffmpeg, none on PATH:
    assert find_ffprobe() is None


# ---------------- AudioProcessor basics ----------------

def test_constructor_accepts_explicit_bins():
    p = AudioProcessor(ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    assert p.ffmpeg_bin == "ffmpeg"
    assert p.ffprobe_bin == "ffprobe"


def test_get_media_duration_without_ffprobe_returns_zero(tmp_path):
    p = AudioProcessor(ffmpeg_bin="ffmpeg", ffprobe_bin=None)
    assert p.get_media_duration(tmp_path / "x.mp4") == 0.0


def test_get_media_duration_falls_back_to_ffmpeg_when_ffprobe_missing(monkeypatch, tmp_path):
    import core.audio_processor as ap_mod

    p = AudioProcessor(ffmpeg_bin="ffmpeg", ffprobe_bin=None)
    p.ffprobe_bin = None

    def _fake_run(cmd, **_kw):
        assert cmd[0] == "ffmpeg"
        return types.SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="  Duration: 01:23:45.67, start: 0.000000, bitrate: 1200 kb/s\n",
        )

    monkeypatch.setattr(ap_mod.subprocess, "run", _fake_run)
    assert p.get_media_duration(tmp_path / "movie.mp4") == pytest.approx(5025.67)


# ---------------- De-hum DSP ----------------

def _fft_amplitude(signal: np.ndarray, sr: int, freq: float) -> float:
    spec = np.abs(np.fft.rfft(signal))
    bin_idx = int(round(freq / (sr / len(signal))))
    return float(spec[bin_idx]) / len(signal)


def test_apply_dehum_filters_attenuates_50hz_and_harmonics():
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 50 Hz hum + harmonics plus a 1 kHz voice-like tone
    hum = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 100 * t)
    voice = 0.8 * np.sin(2 * np.pi * 1000 * t)
    signal = (hum + voice).astype(np.float32)

    out = AudioProcessor.apply_dehum_filters(signal, sr)

    assert out.shape == signal.shape
    assert out.dtype == np.float32

    hum_before = _fft_amplitude(signal, sr, 50) + _fft_amplitude(signal, sr, 100)
    hum_after = _fft_amplitude(out, sr, 50) + _fft_amplitude(out, sr, 100)
    voice_before = _fft_amplitude(signal, sr, 1000)
    voice_after = _fft_amplitude(out, sr, 1000)

    assert hum_after < 0.15 * hum_before      # hum strongly attenuated
    assert voice_after > 0.7 * voice_before   # voice band preserved


def test_declick_ar24_removes_impulse_and_preserves_clean_speech():
    sr = 44100
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    voice = 0.08 * np.sin(2 * np.pi * 220 * t) + 0.04 * np.sin(2 * np.pi * 660 * t)
    sig = voice.copy()
    # Inject a sharp optical-splice click impulse (< 1 ms) at t=0.50s
    c0 = int(0.50 * sr)
    sig[c0 : c0 + 10] += 0.65 * np.hanning(10)

    for arr in (sig.astype(np.float32), np.column_stack((sig, sig)).astype(np.float32)):
        cleaned, n_ev, rep_ms = AudioProcessor.declick_ar24_samples(arr, sr)
        assert cleaned.shape == arr.shape
        assert not np.isnan(cleaned).any()
        assert n_ev >= 1
        assert rep_ms > 0.0

        c_mono = cleaned if cleaned.ndim == 1 else cleaned[:, 0]
        raw_peak = float(np.max(np.abs(sig[c0 - 44 : c0 + 88])))
        clean_peak = float(np.max(np.abs(c_mono[c0 - 44 : c0 + 88])))
        assert clean_peak < 0.4 * raw_peak

        # Untouched speech away from click must remain virtually identical (< 0.1 dB delta)
        ref_rms = float(np.sqrt(np.mean(voice[int(0.9 * sr) : int(1.3 * sr)] ** 2)))
        out_rms = float(np.sqrt(np.mean(c_mono[int(0.9 * sr) : int(1.3 * sr)] ** 2)))
        delta_db = abs(20.0 * np.log10((out_rms + 1e-12) / (ref_rms + 1e-12)))
        assert delta_db < 0.1


def test_apply_declick_ar24_wav_chunked_matches_monolithic_and_cancels(tmp_path):
    sr = 44100
    n = int(3.0 * sr)
    t = np.linspace(0, 3.0, n, endpoint=False)
    base = 0.06 * np.sin(2 * np.pi * 260 * t) + 0.03 * np.sin(2 * np.pi * 780 * t)
    sig = np.column_stack((base, base)).copy()
    # Sharp optical clicks inside chunk 1, near chunk 1/2 boundary (~1.0s), and in chunk 3
    for sec in (0.40, 0.995, 2.20):
        idx = int(sec * sr)
        sig[idx : idx + 10, :] += 0.55 * np.hanning(10)[:, None]

    in_wav = tmp_path / "clicks_3s.wav"
    out_mono_path = tmp_path / "out_monolithic.wav"
    out_chunk_path = tmp_path / "out_chunked.wav"
    sf.write(str(in_wav), np.clip(sig, -0.99, 0.99), sr, subtype="PCM_16")

    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    _, ev_m, _ = p.apply_declick_ar24_wav(in_wav, out_mono_path, chunk_sec=10.0)
    _, ev_c, _ = p.apply_declick_ar24_wav(in_wav, out_chunk_path, chunk_sec=1.0, overlap_sec=0.3)
    assert ev_m >= 3 and ev_c >= 3

    d_mono, sr_m = sf.read(str(out_mono_path), dtype="float64")
    d_chunk, sr_c = sf.read(str(out_chunk_path), dtype="float64")
    assert sr_m == sr and sr_c == sr
    assert d_mono.shape == d_chunk.shape
    assert np.allclose(d_mono, d_chunk, atol=1e-4)

    out_cancel_path = tmp_path / "out_cancelled.wav"
    with pytest.raises(InterruptedError):
        p.apply_declick_ar24_wav(in_wav, out_cancel_path, cancel_check=lambda: True)
    assert not out_cancel_path.exists()


def test_declick_ar24_safe_ignores_speech_plosive_and_aac_tail():
    sr = 44100
    n = int(1.0 * sr)
    t = np.linspace(0, 1.0, n, endpoint=False)
    voice = (0.08 * np.sin(2 * np.pi * 300 * t) + 0.04 * np.sin(2 * np.pi * 900 * t)).astype(np.float64)

    # 1. Quiet pause followed by smooth speech-like plosive (44 samples = ~1 ms wide low-HF bump)
    sig_plosive = voice.copy()
    sig_plosive[int(0.20 * sr) : int(0.35 * sr)] = 0.0
    p0 = int(0.36 * sr)
    sig_plosive[p0 : p0 + 44] += 0.65 * np.hanning(44)
    _, ev_plosive, _ = AudioProcessor.declick_ar24_samples(sig_plosive, sr)
    assert ev_plosive == 0

    # 2. Abrupt drop to 20 ms of trailing digital zeros (AAC end-of-segment cutoff artifact)
    sig_tail = voice.copy()
    cut = len(sig_tail) - int(0.020 * sr)
    sig_tail[cut - int(0.002 * sr) : cut] = 0.12
    sig_tail[cut:] = 0.0
    _, ev_tail, _ = AudioProcessor.declick_ar24_samples(sig_tail, sr)
    assert ev_tail == 0


# ---------------- Background filter chain ----------------

def test_background_filter_chain_combinations():
    assert AudioProcessor._background_filter_chain("Off", False) == []
    dehum_chain = AudioProcessor._background_filter_chain("Off", True)
    assert any("equalizer=f=50" in f for f in dehum_chain)

    cinema = AudioProcessor._background_filter_chain("Cinema Bandpass", False)
    assert any("lowpass=f=5200" in f for f in cinema)
    assert any("afftdn=nr=8" in f for f in cinema)

    expander = AudioProcessor._background_filter_chain("Gentle Expander", False)
    assert any("agate=" in f for f in expander)
    assert any("lowpass=f=6000" in f for f in expander)

    spectral = AudioProcessor._background_filter_chain("Spectral Subtraction", False)
    assert any("afftdn=nr=10" in f for f in spectral)
    assert not any("agate=" in f for f in spectral)

    hybrid = AudioProcessor._background_filter_chain("Hybrid Clean", False)
    assert any("lowpass=f=4500" in f for f in hybrid)
    assert any("afftdn=nr=8" in f for f in hybrid)
    assert not any("agate=" in f for f in hybrid)

    muted = AudioProcessor._background_filter_chain("Muted (0%)", False)
    assert muted == ["volume=0"]


def test_process_background_stft_spectral_and_hybrid(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 50 Hz mains hum + 250 Hz room tone + 1600 Hz optical hiss
    hum = 0.4 * np.sin(2 * np.pi * 50 * t)
    room = 0.2 * np.sin(2 * np.pi * 250 * t)
    hiss = 0.2 * np.sin(2 * np.pi * 1600 * t)
    sig = np.column_stack((hum + room + hiss, hum + room + hiss)).astype(np.float32)

    in_wav = tmp_path / "bg_in.wav"
    out_spec = tmp_path / "bg_spec.wav"
    out_hyb = tmp_path / "bg_hyb.wav"
    sf.write(str(in_wav), sig, sr)

    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    p.process_background_stft(in_wav, out_spec, mode="Spectral Subtraction")
    p.process_background_stft(in_wav, out_hyb, mode="Hybrid Clean")

    assert out_spec.is_file()
    assert out_hyb.is_file()
    d_spec, _ = sf.read(str(out_spec))
    d_hyb, _ = sf.read(str(out_hyb))
    assert d_spec.shape == sig.shape
    assert d_hyb.shape == sig.shape
    # 50 Hz hum must be heavily attenuated in both STFT background modes
    assert _fft_amplitude(d_spec[:, 0], sr, 50) < 0.05 * _fft_amplitude(sig[:, 0], sr, 50)
    # Hybrid Clean (Variant 3 Optical Mid-Scoop) must attenuate 1600 Hz more than Spectral Subtraction
    assert _fft_amplitude(d_hyb[:, 0], sr, 1600) < _fft_amplitude(d_spec[:, 0], sr, 1600)


def test_process_background_stft_respects_apply_dehum_flag(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 200 Hz (4th harmonic of 50 Hz) + 350 Hz non-harmonic tone, both inside 90-4500 Hz bandpass
    hum_200 = 0.45 * np.sin(2 * np.pi * 200 * t)
    tone_350 = 0.25 * np.sin(2 * np.pi * 350 * t)
    sig = np.column_stack((hum_200 + tone_350, hum_200 + tone_350)).astype(np.float32)

    in_wav = tmp_path / "stft_dehum_in.wav"
    out_on = tmp_path / "stft_dehum_on.wav"
    out_off = tmp_path / "stft_dehum_off.wav"
    sf.write(str(in_wav), sig, sr)

    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    p.process_background_stft(in_wav, out_on, mode="Spectral Subtraction", apply_dehum=True)
    p.process_background_stft(in_wav, out_off, mode="Spectral Subtraction", apply_dehum=False)

    d_on, _ = sf.read(str(out_on))
    d_off, _ = sf.read(str(out_off))
    assert _fft_amplitude(d_on[:, 0], sr, 200) < 0.25 * _fft_amplitude(d_off[:, 0], sr, 200)


# ---------------- Full stream pre-separation filtering ----------------

def test_cleanup_filter_chain_combinations():
    assert AudioProcessor._cleanup_filter_chain(False, "Off", False) == []
    chain = AudioProcessor._cleanup_filter_chain(True, "Off", False)
    assert any("highpass" in f for f in chain)
    assert any("equalizer=f=50" in f for f in chain)
    assert AudioProcessor._cleanup_filter_chain(False, "Mild DSP (6 dB)", False) == ["afftdn=nr=6:nf=-50:tn=1"]
    assert AudioProcessor._cleanup_filter_chain(False, "Medium DSP (10 dB)", False) == ["afftdn=nr=10:nf=-45:tn=1"]
    assert AudioProcessor._cleanup_filter_chain(False, "Strong DSP (14 dB)", False) == ["afftdn=nr=14:nf=-40:tn=1"]
    assert AudioProcessor._cleanup_filter_chain(False, "Off", True) == [
        "agate=threshold=0.008:ratio=1.6:range=0.25:attack=15:release=400"]


def test_filter_stream_noop_returns_input(tmp_path):
    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFF")
    assert p.filter_stream(wav, tmp_path / "y.wav") == wav


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available")
def test_filter_stream_dehum_attenuates_50hz(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    hum = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 100 * t)
    voice = 0.8 * np.sin(2 * np.pi * 1000 * t)
    signal = np.column_stack((hum + voice, hum + voice)).astype(np.float32)
    inp = tmp_path / "in.wav"
    out = tmp_path / "out.wav"
    sf.write(str(inp), signal, sr)

    p = AudioProcessor()
    result = p.filter_stream(inp, out, dehum=True)
    assert result == out and out.is_file()

    filtered, _ = sf.read(str(out), dtype="float32")
    hum_before = _fft_amplitude(signal[:, 0], sr, 50) + _fft_amplitude(signal[:, 0], sr, 100)
    hum_after = _fft_amplitude(filtered[:, 0], sr, 50) + _fft_amplitude(filtered[:, 0], sr, 100)
    voice_before = _fft_amplitude(signal[:, 0], sr, 1000)
    voice_after = _fft_amplitude(filtered[:, 0], sr, 1000)

    assert hum_after < 0.2 * hum_before      # hum strongly attenuated
    assert voice_after > 0.6 * voice_before  # voice band preserved


# ---------------- End-to-end mix (needs FFmpeg) ----------------

@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available")
def test_mix_and_process_end_to_end(tmp_path):
    """Audio-only 'video' + stems -> remuxed MP4 with the processed track."""
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    vocal = (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    instrumental = (0.3 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
    vocal_stereo = np.column_stack((vocal, vocal))
    inst_stereo = np.column_stack((instrumental, instrumental))

    video_wav = tmp_path / "video.wav"   # audio-only input (no video stream)
    vocal_wav = tmp_path / "vocal.wav"
    inst_wav = tmp_path / "inst.wav"
    sf.write(str(video_wav), vocal_stereo, sr)
    sf.write(str(vocal_wav), vocal_stereo, sr)
    sf.write(str(inst_wav), inst_stereo, sr)

    out_file = tmp_path / "out.mp4"
    p = AudioProcessor()
    p.mix_and_process(
        video_file=video_wav,
        vocal_wav=vocal_wav,
        instrumental_wav=inst_wav,
        output_file=out_file,
        background_volume=0.2,
        target_lufs=-16.0,
        keep_original_audio=False,
    )

    assert out_file.is_file()
    assert out_file.stat().st_size > 0


def test_vocal_silence_gate_mutes_floor_preserves_speech():
    sr = 48000
    t_quiet = np.linspace(0, 0.4, int(0.4 * sr), endpoint=False)
    t_loud = np.linspace(0, 0.4, int(0.4 * sr), endpoint=False)
    # -80 dB quiet floor followed by -20 dB speech-band tone followed by -80 dB tail
    quiet = 1e-4 * np.sin(2 * np.pi * 6000 * t_quiet)
    loud = 0.1 * np.sin(2 * np.pi * 500 * t_loud)
    sig = np.concatenate([quiet, loud, quiet]).astype(np.float32)

    gated = AudioProcessor._apply_vocal_silence_gate(sig, sr)
    assert gated.shape == sig.shape
    quiet_head_rms = float(np.sqrt(np.mean(gated[: int(0.25 * sr)] ** 2) + 1e-24))
    loud_mid_rms = float(np.sqrt(np.mean(gated[int(0.45 * sr) : int(0.75 * sr)] ** 2) + 1e-24))
    assert quiet_head_rms < 1e-5  # < -100 dB
    assert loud_mid_rms > 0.9 * float(np.sqrt(np.mean(loud ** 2)))


def test_process_background_stft_float_output_flag(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = np.column_stack((0.2 * np.sin(2 * np.pi * 300 * t), 0.2 * np.sin(2 * np.pi * 300 * t))).astype(np.float32)

    in_wav = tmp_path / "bg_in.wav"
    out_pcm = tmp_path / "bg_pcm.wav"
    out_flt = tmp_path / "bg_flt.wav"
    sf.write(str(in_wav), sig, sr)

    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    p.process_background_stft(in_wav, out_pcm, mode="Hybrid Clean")
    p.process_background_stft(in_wav, out_flt, mode="Hybrid Clean", float_output=True)

    assert sf.info(str(out_pcm)).subtype == "PCM_16"
    assert sf.info(str(out_flt)).subtype == "FLOAT"


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available")
def test_mix_and_process_mix_modes(tmp_path):
    """All three mix modes render cleanly and +28 dB cap prevents -60 dB floor pumping."""
    sr = 48000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    # Very quiet -60 dBFS signal (would be boosted ~+44 dB by uncapped loudnorm)
    quiet_voc = (0.001 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
    quiet_inst = (0.002 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    voc_st = np.column_stack((quiet_voc, quiet_voc))
    inst_st = np.column_stack((quiet_inst, quiet_inst))

    vid_wav = tmp_path / "vid.wav"
    voc_wav = tmp_path / "voc.wav"
    inst_wav = tmp_path / "inst.wav"
    sf.write(str(vid_wav), voc_st, sr, subtype="FLOAT")
    sf.write(str(voc_wav), voc_st, sr, subtype="FLOAT")
    sf.write(str(inst_wav), inst_st, sr, subtype="FLOAT")

    p = AudioProcessor()
    out_std = tmp_path / "out_std.mp4"
    out_gate = tmp_path / "out_gate.mp4"
    out_cap = tmp_path / "out_cap.mp4"

    for out_p, mode in (
        (out_std, "Off (Standard)"),
        (out_gate, "FLOAT + Gate (Loudnorm)"),
        (out_cap, "FLOAT + Gate + Cap (+28 dB)"),
    ):
        p.mix_and_process(
            video_file=vid_wav,
            vocal_wav=voc_wav,
            instrumental_wav=inst_wav,
            output_file=out_p,
            background_volume=0.10,
            target_lufs=-16.0,
            keep_original_audio=False,
            mix_mode=mode,
        )
        assert out_p.is_file() and out_p.stat().st_size > 0

    def _rms_db(mp4_path):
        import subprocess

        pcm = tmp_path / f"{mp4_path.stem}.pcm.wav"
        subprocess.run([p.ffmpeg_bin, "-y", "-i", str(mp4_path), "-vn", "-acodec", "pcm_f32le", str(pcm)], capture_output=True, check=True)
        arr, _ = sf.read(str(pcm), dtype="float64")
        return float(20.0 * np.log10(np.sqrt(np.mean(arr ** 2) + 1e-18)))

    assert _rms_db(out_cap) < _rms_db(out_std) - 6.0


def test_hybrid_clean_1_and_2_routing_and_filters():
    assert AudioProcessor.is_stft_background_filter("Hybrid Clean 1 (FFmpeg)") is False
    assert AudioProcessor.is_stft_background_filter("Hybrid Clean 1") is False
    assert AudioProcessor.is_stft_background_filter("Hybrid Clean 2 (STFT)") is True
    assert AudioProcessor.is_stft_background_filter("Hybrid Clean 2") is True
    assert AudioProcessor.is_stft_background_filter("Hybrid Clean") is True

    hc1 = AudioProcessor._background_filter_chain("Hybrid Clean 1 (FFmpeg)", False)
    assert hc1 == [
        "highpass=f=80:poles=2",
        "lowpass=f=5500:poles=2",
        "afftdn=nr=10:nf=-45:tn=1",
        "agate=threshold=0.0020:ratio=1.3:range=0.4:attack=15:release=250",
    ]
    assert AudioProcessor._background_filter_chain("Hybrid Clean 1", False) == hc1

    hc2 = AudioProcessor._background_filter_chain("Hybrid Clean 2 (STFT)", False)
    assert any("lowpass=f=4500" in f for f in hc2)
    assert any("afftdn=nr=8" in f for f in hc2)
    assert not any("agate=" in f for f in hc2)


def test_process_background_stft_hybrid_clean_2_matches_legacy(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = np.column_stack(
        (
            0.2 * np.sin(2 * np.pi * 250 * t) + 0.2 * np.sin(2 * np.pi * 1600 * t),
            0.2 * np.sin(2 * np.pi * 250 * t) + 0.2 * np.sin(2 * np.pi * 1600 * t),
        )
    ).astype(np.float32)

    in_wav = tmp_path / "hc2_in.wav"
    out_legacy = tmp_path / "hc_legacy.wav"
    out_hc2 = tmp_path / "hc2.wav"
    sf.write(str(in_wav), sig, sr)

    p = AudioProcessor(ffmpeg_bin="ffmpeg")
    p.process_background_stft(in_wav, out_legacy, mode="Hybrid Clean")
    p.process_background_stft(in_wav, out_hc2, mode="Hybrid Clean 2 (STFT)")

    d_legacy, _ = sf.read(str(out_legacy))
    d_hc2, _ = sf.read(str(out_hc2))
    assert np.allclose(d_hc2, d_legacy)


def test_normalize_background_filter_migrates_legacy_names():
    assert "Hybrid Clean 1 (FFmpeg)" in BACKGROUND_FILTERS
    assert "Hybrid Clean 2 (STFT)" in BACKGROUND_FILTERS
    assert normalize_background_filter("Hybrid Clean") == "Hybrid Clean 2 (STFT)"
    assert normalize_background_filter("Hybrid") == "Hybrid Clean 2 (STFT)"
    assert normalize_background_filter("Hybrid Clean 2") == "Hybrid Clean 2 (STFT)"
    assert normalize_background_filter("Hybrid Clean 1") == "Hybrid Clean 1 (FFmpeg)"
    assert normalize_background_filter("Hybrid Clean 1 (FFmpeg)") == "Hybrid Clean 1 (FFmpeg)"
    assert normalize_background_filter("Hybrid Clean 2 (STFT)") == "Hybrid Clean 2 (STFT)"
    assert normalize_background_filter("UnknownMode") == "Off"


def test_compute_bg_solo_gain_db_targets_rms_and_clamps(tmp_path):
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)

    # Quiet stem (~ -63.9 dBFS RMS): gain should bring RMS to ~ -18 dBFS (<= +48 dB clamp)
    quiet = (0.0009 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    quiet_wav = tmp_path / "quiet.wav"
    sf.write(str(quiet_wav), np.column_stack((quiet, quiet)), sr, subtype="FLOAT")
    gain_quiet = AudioProcessor.compute_bg_solo_gain_db(quiet_wav)
    # 0.0009 / sqrt(2) -> -63.92 dBFS, -18 - (-63.92) = +45.92 dB
    assert 45.7 <= gain_quiet <= 46.1
    # Calling twice on the same raw stem returns the identical fixed monitor gain
    assert AudioProcessor.compute_bg_solo_gain_db(quiet_wav) == gain_quiet

    # Very quiet stem (< -70 dBFS): clamped at +48.0 dB
    ultra_quiet = (1e-4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    ultra_wav = tmp_path / "ultra.wav"
    sf.write(str(ultra_wav), np.column_stack((ultra_quiet, ultra_quiet)), sr, subtype="FLOAT")
    assert AudioProcessor.compute_bg_solo_gain_db(ultra_wav) == 48.0

    # Loud stem (~ -3 dBFS RMS): clamped at -12.0 dB
    loud = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    loud_wav = tmp_path / "loud.wav"
    sf.write(str(loud_wav), np.column_stack((loud, loud)), sr, subtype="FLOAT")
    assert AudioProcessor.compute_bg_solo_gain_db(loud_wav) == -12.0

    # Digital silence: returns 0.0 dB
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros((sr, 2), dtype=np.float32), sr)
    assert AudioProcessor.compute_bg_solo_gain_db(silent_wav) == 0.0

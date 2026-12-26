"""FFmpeg-backed audio processing for DialogFix.

Provides binary discovery (ffmpeg/ffprobe), media probing, segment
extraction, DSP cleanup, and the final mix pipeline: dialogue compression,
background ducking, optional de-hum / DSP denoise / AI denoise, soft
expander and EBU R128 loudness normalization, remuxed into the output
video.
"""
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

from .settings import BackgroundFilter, DenoiseMode, MixMode

logger = logging.getLogger(__name__)

def find_ffmpeg() -> str:
    """
    Locates the FFmpeg binary.
    Priority:
    1. Local ffmpeg.exe in the project folder
    2. System PATH (e.g. Scoop, Chocolatey, or manually added)
    3. imageio-ffmpeg bundled binary (if package installed)
    """
    # 1. Local project folder
    base_dir = Path(__file__).resolve().parent.parent
    local_ffmpeg = base_dir / "ffmpeg.exe"
    if local_ffmpeg.is_file():
        return str(local_ffmpeg)

    # 2. System PATH
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg

    # 3. imageio_ffmpeg fallback
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    raise FileNotFoundError(
        "FFmpeg binary not found!\n"
        "Please install FFmpeg on your system (e.g. scoop install ffmpeg, choco install ffmpeg)\n"
        "or place ffmpeg.exe directly into the application folder."
    )

def find_ffprobe() -> str:
    """
    Locates the ffprobe binary for media duration analysis.
    """
    try:
        ffmpeg = find_ffmpeg()
        sibling = Path(ffmpeg).parent / "ffprobe.exe"
        if sibling.is_file():
            return str(sibling)
    except Exception:
        pass
    return shutil.which("ffprobe")

class AudioProcessor:
    """Wraps FFmpeg/ffprobe for extraction, DSP filtering, and final mixing.

    Binaries are discovered once at construction time (local folder,
    system PATH, imageio-ffmpeg fallback) and reused by all methods.
    """

    def __init__(self, ffmpeg_bin: str = None, ffprobe_bin: str = None):
        self.ffmpeg_bin = ffmpeg_bin or find_ffmpeg()
        self.ffprobe_bin = ffprobe_bin or find_ffprobe()
        self.active_ffmpeg_proc = None
        self._cancel_flag = False
        logger.info(f"Using FFmpeg: {self.ffmpeg_bin}")
        if self.ffprobe_bin:
            logger.info(f"Using FFprobe: {self.ffprobe_bin}")

    def get_media_duration(self, media_path: Path) -> float:
        """Returns media duration in seconds via ffprobe, with ffmpeg fallback."""
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if self.ffprobe_bin:
            try:
                cmd = [
                    self.ffprobe_bin, "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(media_path),
                ]
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                    creationflags=no_window,
                )
                dur = float(res.stdout.strip())
                if dur > 0:
                    return dur
            except Exception as e:
                logger.warning(f"Failed to get duration via ffprobe for {media_path}: {e}")

        if self.ffmpeg_bin:
            try:
                cmd = [self.ffmpeg_bin, "-hide_banner", "-i", str(media_path)]
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    creationflags=no_window,
                )
                m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
                if m:
                    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            except Exception as e:
                logger.warning(f"Failed to get duration via ffmpeg for {media_path}: {e}")

        return 0.0

    def extract_thumbnail_frame(self, video_path: Path, timestamp: float, output_image: Path, width: int = 320) -> Path:
        """Extracts a single frame thumbnail at timestamp."""
        cmd = [
            self.ffmpeg_bin, "-y",
            "-ss", str(max(0.0, timestamp)),
            "-i", str(video_path),
            "-vframes", "1",
            "-vf", f"scale={width}:-1",
            str(output_image)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_image

    def extract_preview_segment(self, input_video: Path, start_time: str, duration: int, output_cut_video: Path, output_cut_wav: Path):
        """
        Extracts a short segment (e.g. 15s) of video and audio for preview testing.

        start_time is a fractional timeline position (e.g. "12.5") - the cut is
        frame-accurate (re-encode), so the rendered clip starts exactly at the
        marker: no keyframe drift, no leading black frames.
        """
        cmd_v = [
            self.ffmpeg_bin, "-y",
            "-ss", str(start_time),
            "-i", str(input_video),
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "veryfast",
            "-c:a", "aac",
            str(output_cut_video)
        ]
        subprocess.run(cmd_v, check=True, capture_output=True, text=True)

        # Extract 44.1kHz stereo WAV for separation
        cmd_a = [
            self.ffmpeg_bin, "-y",
            "-i", str(output_cut_video),
            "-vn",
            "-ar", "44100",
            "-ac", "2",
            "-acodec", "pcm_s16le",
            str(output_cut_wav)
        ]
        subprocess.run(cmd_a, check=True, capture_output=True, text=True)

    def reset_cancel(self):
        """Clear cancellation flag before starting a new batch run."""
        self._cancel_flag = False

    def cancel_processing(self):
        """Immediately cancel any running FFmpeg processing subprocess."""
        self._cancel_flag = True
        proc = self.active_ffmpeg_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.active_ffmpeg_proc = None

    def _run_ffmpeg(self, cmd: list, error_prefix: str = "FFmpeg error", check: bool = True) -> str:
        """Run an FFmpeg command via Popen so cancel_processing() can abort it immediately."""
        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.active_ffmpeg_proc = proc
        try:
            _, stderr = proc.communicate()
        finally:
            if self.active_ffmpeg_proc is proc:
                self.active_ffmpeg_proc = None
        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")
        if check and proc.returncode != 0:
            raise RuntimeError(f"{error_prefix}:\n{stderr}")
        return stderr or ""

    def extract_audio_from_video(self, video_path: Path, output_wav: Path) -> Path:
        """
        Extracts high quality 44.1kHz stereo WAV from input video/audio.
        """
        cmd = [
            self.ffmpeg_bin, "-y",
            "-i", str(video_path),
            "-vn",
            "-ar", "44100",
            "-ac", "2",
            "-acodec", "pcm_s16le",
            str(output_wav)
        ]
        self._run_ffmpeg(cmd, error_prefix="FFmpeg audio extraction error")
        return output_wav

    @staticmethod
    def apply_dehum_filters(samples, sample_rate: int):
        """
        Applies 80 Hz 2nd-order highpass and multi-harmonic notch filters
        (50, 100, 150, 200, 250, 300, 400 Hz with Q=10) directly to numpy audio array.
        Runs in ~80ms for 30s audio.
        """
        import numpy as np
        import scipy.signal

        # 80 Hz 2nd-order Butterworth highpass
        sos_hp = scipy.signal.butter(2, 80, btype='highpass', fs=sample_rate, output='sos')
        out = scipy.signal.sosfilt(sos_hp, samples)
        # Narrow notch filters for 50 Hz and harmonics up to 400 Hz
        for freq in [50, 100, 150, 200, 250, 300, 400]:
            if freq < sample_rate / 2:
                b, a = scipy.signal.iirnotch(freq, Q=10, fs=sample_rate)
                out = scipy.signal.lfilter(b, a, out)
        return out.astype(np.float32)

    @staticmethod
    def _ar_inpaint_gap(
        sig,
        s: int,
        e: int,
        sr: int = 44100,
        order: int = 24,
        ctx: int = 240,
        pole_damp: float = 0.96,
        sig_right=None,
    ):
        """Bidirectional Ridge-regularized AR linear prediction across [s, e)."""
        import numpy as np

        gap_len = e - s
        if gap_len <= 0:
            return sig[s:e]

        right_src = sig if sig_right is None else sig_right
        eff_ctx = max(order + 16, 120) if gap_len > int(0.015 * sr) else ctx
        c_left = sig[max(0, s - eff_ctx) : s]
        c_right = right_src[e : min(len(right_src), e + eff_ctx)]

        if len(c_left) < order + 8 or len(c_right) < order + 8:
            v0 = sig[max(0, s - 1)]
            v1 = right_src[min(len(right_src) - 1, e)]
            return np.linspace(v0, v1, gap_len, dtype=np.float64)

        def fit_ar(seg, p: int):
            windows = np.lib.stride_tricks.sliding_window_view(seg, p)[:-1][:, ::-1]
            target = seg[p:]
            reg = (1e-4 * float(np.mean(seg ** 2)) + 1e-8) * np.eye(p, dtype=np.float64)
            coeffs = np.linalg.solve(windows.T @ windows + reg, windows.T @ target)
            return coeffs * (pole_damp ** np.arange(1, p + 1, dtype=np.float64))

        a_fwd = fit_ar(c_left, order)
        a_bwd = fit_ar(c_right[::-1], order)

        env_cap = min(
            1.0,
            max(1e-5, 1.5 * max(float(np.max(np.abs(c_left))), float(np.max(np.abs(c_right))))),
        )

        buf_f = np.concatenate([c_left[-order:], np.zeros(gap_len, dtype=np.float64)])
        for k in range(gap_len):
            prev_vals = buf_f[k : k + order][::-1]
            buf_f[order + k] = np.clip(float(np.dot(a_fwd, prev_vals)), -env_cap, env_cap)
        pred_f = buf_f[order:]

        buf_b = np.concatenate([c_right[:order][::-1], np.zeros(gap_len, dtype=np.float64)])
        for k in range(gap_len):
            prev_vals = buf_b[k : k + order][::-1]
            buf_b[order + k] = np.clip(float(np.dot(a_bwd, prev_vals)), -env_cap, env_cap)
        pred_b = buf_b[order:][::-1]

        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, gap_len)))
        return (1.0 - w) * pred_f + w * pred_b

    @staticmethod
    def _detect_ar24_safe_spans(
        mid,
        sample_rate: int,
        amp_floor: float = 0.045,
        pre_ms: int = 1,
        post_ms: int = 3,
        max_raw_ms: int = 6,
        max_gap_ms: int = 8,
        ctx: int = 240,
    ) -> list:
        """Detect synchronized optical-splice impulse spans using HF + multi-scale floored medians."""
        import numpy as np
        import scipy.ndimage
        import scipy.signal

        n_samples = len(mid)
        win = max(1, int(round(0.001 * sample_rate)))
        n_frames = n_samples // win
        if n_frames < 100 or sample_rate <= 0:
            return []

        usable = n_frames * win
        dx = np.abs(np.diff(mid[:usable], prepend=mid[0]))
        hp_hz = min(3500.0, 0.45 * sample_rate)
        sos_hf = scipy.signal.butter(4, hp_hz / (0.5 * sample_rate), btype="high", output="sos")
        hf = np.abs(scipy.signal.sosfiltfilt(sos_hf, mid[:usable]))

        edx = dx.reshape(n_frames, win).max(axis=1)
        ehf = hf.reshape(n_frames, win).max(axis=1)
        eamp = np.abs(mid[:usable]).reshape(n_frames, win).max(axis=1)

        # Mask by active audio amplitude (not ehf) so HF impulses on low-pass audio don't raise floor_hf
        act = eamp > 1e-3
        floor_dx = max(0.0020, 0.50 * float(np.median(edx[act])) if np.any(act) else 0.0020)
        floor_hf = max(0.0015, 0.50 * float(np.median(ehf[act])) if np.any(act) else 0.0015)

        mdx17 = np.maximum(scipy.ndimage.median_filter(edx, size=17, mode="reflect"), floor_dx)
        mdx81 = np.maximum(scipy.ndimage.median_filter(edx, size=81, mode="reflect"), floor_dx)
        mhf17 = np.maximum(scipy.ndimage.median_filter(ehf, size=17, mode="reflect"), floor_hf)
        mhf81 = np.maximum(scipy.ndimage.median_filter(ehf, size=81, mode="reflect"), floor_hf)

        nz_amp = np.flatnonzero(eamp > 1e-4)
        if len(nz_amp) == 0:
            return []
        first_nz = int(nz_amp[0])
        last_nz = int(nz_amp[-1]) + 1

        det = (
            (edx / mdx17 > 3.5)
            & (ehf / mhf17 > 3.2)
            & (edx / mdx81 > 6.0)
            & (ehf / mhf81 > 3.8)
            & (eamp > amp_floor)
        )

        guard = 15
        lo_bound = min(n_frames, first_nz + guard)
        hi_bound = max(lo_bound, last_nz - guard)
        det[:lo_bound] = False
        det[hi_bound:] = False

        # Reject wide raw bursts (> max_raw_ms) typical of speech transients/plosives
        raw_spans = []
        in_run = False
        r_start = 0
        for i, flag in enumerate(det):
            if flag and not in_run:
                in_run = True
                r_start = i
            elif not flag and in_run:
                in_run = False
                if (i - r_start) <= max_raw_ms:
                    raw_spans.append((r_start, i))
        if in_run and (n_frames - r_start) <= max_raw_ms:
            raw_spans.append((r_start, n_frames))

        if not raw_spans:
            return []

        expanded = []
        for rs, re_idx in raw_spans:
            es = max(lo_bound, rs - pre_ms)
            ee = min(hi_bound, re_idx + post_ms)
            if not expanded:
                expanded.append((es, ee))
            else:
                ps, pe = expanded[-1]
                if es <= pe + 1 and (max(pe, ee) - ps) <= max_gap_ms:
                    expanded[-1] = (ps, max(pe, ee))
                else:
                    if es < pe:
                        es = pe
                    if es < ee:
                        expanded.append((es, ee))

        sample_spans = []
        for es, ee in expanded:
            if ee - es > max_gap_ms:
                ee = es + max_gap_ms
            s_idx = max(ctx, es * win)
            e_idx = min(n_samples - ctx, ee * win)
            if e_idx > s_idx:
                sample_spans.append((s_idx, e_idx))
        return sample_spans

    @staticmethod
    def declick_ar24_samples(
        samples,
        sample_rate: int,
        amp_floor: float = 0.045,
        pre_ms: int = 1,
        post_ms: int = 3,
        max_raw_ms: int = 6,
        max_gap_ms: int = 8,
        order: int = 24,
        cancel_check=None,
    ) -> tuple:
        """Apply synchronized Pre-MDX AR-24 Safe de-click to mono (N,) or multi-channel (N, C) samples."""
        import numpy as np

        arr = np.asarray(samples, dtype=np.float64)
        orig_1d = arr.ndim == 1
        work = np.array(arr[:, None] if orig_1d else arr, dtype=np.float64, copy=True)

        ctx = 240
        mid = np.mean(work, axis=1)
        sample_spans = AudioProcessor._detect_ar24_safe_spans(
            mid,
            sample_rate,
            amp_floor=amp_floor,
            pre_ms=pre_ms,
            post_ms=post_ms,
            max_raw_ms=max_raw_ms,
            max_gap_ms=max_gap_ms,
            ctx=ctx,
        )
        if not sample_spans:
            return (work[:, 0] if orig_1d else work), 0, 0.0

        n_samples, n_ch = work.shape
        for ch in range(n_ch):
            col_orig = work[:, ch]
            sig_clean_ctx = col_orig.copy()
            for s_idx, e_idx in sample_spans:
                v0 = sig_clean_ctx[max(0, s_idx - 1)]
                v1 = sig_clean_ctx[min(n_samples - 1, e_idx)]
                sig_clean_ctx[s_idx:e_idx] = np.linspace(v0, v1, e_idx - s_idx)

            y = col_orig.copy()
            for ev_idx, (s_idx, e_idx) in enumerate(sample_spans):
                if cancel_check and (ev_idx & 63) == 0 and cancel_check():
                    raise InterruptedError("De-click cancelled by user.")
                y[s_idx:e_idx] = AudioProcessor._ar_inpaint_gap(
                    y,
                    s_idx,
                    e_idx,
                    sr=sample_rate,
                    order=order,
                    ctx=ctx,
                    pole_damp=0.96,
                    sig_right=sig_clean_ctx,
                )
            work[:, ch] = y

        repaired_samples = sum(e_idx - s_idx for s_idx, e_idx in sample_spans)
        out = work[:, 0] if orig_1d else work
        return out, len(sample_spans), (repaired_samples / sample_rate) * 1000.0

    def apply_declick_ar24_wav(
        self,
        input_wav: Path,
        output_wav: Path,
        chunk_sec: float = 60.0,
        overlap_sec: float = 0.5,
        progress_callback=None,
        cancel_check=None,
    ) -> tuple[Path, int, float]:
        """
        Apply Pre-MDX AR-24 optical-film de-click to a WAV file using chunked streaming
        with overlap context so full-length movies run with constant memory and support cancellation.
        """
        import numpy as np
        import soundfile as sf

        in_path = Path(input_wav)
        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        completed_ok = False
        total_events = 0
        total_repaired_ms = 0.0

        try:
            with sf.SoundFile(str(in_path), mode="r") as f_in:
                sr = f_in.samplerate
                n_total = f_in.frames
                channels = f_in.channels
                out_subtype = (
                    f_in.subtype
                    if f_in.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
                    else "PCM_16"
                )
                step1ms = max(1, sr // 1000)
                chunk_frames = max(step1ms * 1000, ((int(round(chunk_sec * sr)) + step1ms - 1) // step1ms) * step1ms)
                pad_frames = max(0, (int(round(overlap_sec * sr)) // step1ms) * step1ms)

                if cancel_check and cancel_check():
                    raise InterruptedError("De-click cancelled by user.")

                with sf.SoundFile(
                    str(out_path),
                    mode="w",
                    samplerate=sr,
                    channels=channels,
                    subtype=out_subtype,
                ) as f_out:
                    if n_total <= chunk_frames:
                        raw = f_in.read(frames=-1, dtype="float64", always_2d=False)
                        cleaned, n_ev, rep_ms = self.declick_ar24_samples(
                            raw, sr, cancel_check=cancel_check
                        )
                        f_out.write(np.clip(cleaned, -1.0, 1.0))
                        total_events = n_ev
                        total_repaired_ms = rep_ms
                        if progress_callback:
                            progress_callback(1.0)
                    else:
                        start = 0
                        while start < n_total:
                            if cancel_check and cancel_check():
                                raise InterruptedError("De-click cancelled by user.")
                            core_end = min(n_total, start + chunk_frames)
                            core_len = core_end - start
                            win_start = max(0, start - pad_frames)
                            win_end = min(n_total, core_end + pad_frames)
                            left_trim = start - win_start

                            f_in.seek(win_start)
                            chunk_data = f_in.read(
                                win_end - win_start, dtype="float64", always_2d=False
                            )
                            cleaned, n_ev, rep_ms = self.declick_ar24_samples(
                                chunk_data, sr, cancel_check=cancel_check
                            )
                            core_out = np.clip(cleaned[left_trim : left_trim + core_len], -1.0, 1.0)
                            f_out.write(core_out)
                            total_events += n_ev
                            total_repaired_ms += rep_ms
                            if progress_callback:
                                progress_callback(min(1.0, core_end / n_total))
                            start = core_end

            completed_ok = True
        finally:
            if not completed_ok and out_path.exists():
                try:
                    out_path.unlink()
                except OSError:
                    pass

        return out_path, total_events, total_repaired_ms

    @staticmethod
    def _run_dpdfnet_mono(mono, sr: int, model_path: Path, limit_db: float, cancel_check=None):
        """Runs a single pass of DPDFNet-HR 48kHz on a 1D float32 array.

        For clips longer than 20 seconds, splits into parallel chunks across
        CPU cores (up to 8 workers) with 1.0 s left-context overlap so GRU state
        warms up seamlessly at chunk boundaries and cancellation stops promptly.
        """
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np
        import scipy.signal
        import sherpa_onnx

        if cancel_check and cancel_check():
            raise InterruptedError("Processing cancelled by user.")

        mono_48k = scipy.signal.resample_poly(mono, 48000, sr).astype(np.float32) if sr != 48000 else mono.astype(np.float32)
        tls = threading.local()

        def _get_denoiser():
            den = getattr(tls, "denoiser", None)
            if den is None:
                cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                            model=str(model_path),
                            attenuation_limit_db=float(limit_db)
                        ),
                        num_threads=1,
                        provider="cpu"
                    )
                )
                den = sherpa_onnx.OfflineSpeechDenoiser(cfg)
                tls.denoiser = den
            return den

        # Short preview clips (<= 20 s): single direct pass avoids thread/session overhead
        max_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
        if len(mono_48k) <= 48000 * 20 or max_workers <= 1:
            if cancel_check and cancel_check():
                raise InterruptedError("Processing cancelled by user.")
            denoiser = _get_denoiser()
            out_48k = np.array(denoiser(mono_48k, 48000).samples, dtype=np.float32)
        else:
            # At least max_workers chunks, and cap chunk length at ~20 s for prompt cancel checks
            n_chunks = max(
                min(max_workers, max(2, len(mono_48k) // (48000 * 10))),
                int(math.ceil(len(mono_48k) / (48000 * 20))),
            )
            chunk_len = len(mono_48k) // n_chunks
            overlap = 48000  # 1.0 s left warmup context

            def _worker(args):
                if cancel_check and cancel_check():
                    raise InterruptedError("Processing cancelled by user.")
                idx, seg, keep_from = args
                den = _get_denoiser()
                out = np.array(den(seg, 48000).samples, dtype=np.float32)
                if len(out) < len(seg):
                    out = np.pad(out, (0, len(seg) - len(out)))
                return idx, out[keep_from:len(seg)]

            tasks = []
            for i in range(n_chunks):
                start = i * chunk_len
                end = len(mono_48k) if i == n_chunks - 1 else (i + 1) * chunk_len
                pad_start = max(0, start - overlap)
                tasks.append((i, mono_48k[pad_start:end], start - pad_start))

            with ThreadPoolExecutor(max_workers=min(max_workers, n_chunks)) as ex:
                parts = sorted(ex.map(_worker, tasks), key=lambda item: item[0])
            out_48k = np.concatenate([p[1] for p in parts])

        if cancel_check and cancel_check():
            raise InterruptedError("Processing cancelled by user.")

        if sr != 48000:
            out_sr = scipy.signal.resample_poly(out_48k, sr, 48000).astype(np.float32)
        else:
            out_sr = out_48k

        if len(out_sr) < len(mono):
            out_sr = np.pad(out_sr, (0, len(mono) - len(out_sr)))
        return out_sr[:len(mono)].astype(np.float32)

    @classmethod
    def _run_dpdfnet_bidirectional(cls, mono, sr: int, model_path: Path, cancel_check=None):
        """
        Runs uncapped DPDFNet-HR (limit=0.0) both Forward and Time-Reversed Backward,
        combining magnitudes in STFT space to eliminate the 250ms causal GRU decay tail
        after spoken words.
        """
        import numpy as np
        import scipy.ndimage
        import scipy.signal

        fwd = cls._run_dpdfnet_mono(mono, sr, model_path, limit_db=0.0, cancel_check=cancel_check)
        bwd_rev = cls._run_dpdfnet_mono(mono[::-1].copy(), sr, model_path, limit_db=0.0, cancel_check=cancel_check)
        bwd = bwd_rev[::-1].copy()

        if cancel_check and cancel_check():
            raise InterruptedError("Processing cancelled by user.")

        nperseg = 1024
        noverlap = 768
        _, _, z_f = scipy.signal.stft(fwd, fs=sr, nperseg=nperseg, noverlap=noverlap)
        _, _, z_b = scipy.signal.stft(bwd, fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag_f = np.abs(z_f)
        mag_b = np.abs(z_b)

        mag_min = np.minimum(mag_f, mag_b)
        mag_max = np.maximum(mag_f, mag_b)
        speech_prob = np.clip(mag_min / (np.percentile(mag_max, 92) + 1e-9), 0.0, 1.0)
        speech_prob = scipy.ndimage.gaussian_filter(speech_prob, sigma=(1.0, 1.0))
        mag_clean = speech_prob * (0.75 * mag_f + 0.25 * mag_min) + (1.0 - speech_prob) * mag_min

        z_clean = mag_clean * np.exp(1j * np.angle(z_f))
        _, out = scipy.signal.istft(z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)
        if len(out) < len(mono):
            out = np.pad(out, (0, len(mono) - len(out)))
        return out[:len(mono)].astype(np.float32)

    @staticmethod
    def _apply_vocal_silence_gate(
        mono,
        sr: int,
        gate_low_db: float = -55.0,
        gate_high_db: float = -45.0,
    ):
        """Smooth lookahead silence gate to prevent quant/AI noise floors pumping during speech pauses."""
        import numpy as np
        import scipy.ndimage

        arr = np.asarray(mono, dtype=np.float64)
        if arr.size == 0 or sr <= 0:
            return arr.astype(np.float32)

        step = max(1, int(round(0.001 * sr)))
        n_frames = len(arr) // step
        if n_frames < 2:
            rms_global = float(np.sqrt(np.mean(arr ** 2) + 1e-18))
            low_lin = 10.0 ** (gate_low_db / 20.0)
            high_lin = 10.0 ** (gate_high_db / 20.0)
            t = max(0.0, min(1.0, (rms_global - low_lin) / (high_lin - low_lin + 1e-12)))
            gain = 0.5 - 0.5 * math.cos(math.pi * t)
            return np.clip(arr * gain, -1.0, 1.0).astype(np.float32)

        win = max(1, int(round(0.030 * sr)))
        sq = np.convolve(arr ** 2, np.ones(win) / win, mode="same")
        rms = np.sqrt(np.maximum(sq, 1e-18))

        usable = n_frames * step
        rms_ms = rms[:usable].reshape(n_frames, step).max(axis=1)
        rms_ms = scipy.ndimage.maximum_filter(rms_ms, size=25, mode="nearest")

        low_lin = 10.0 ** (gate_low_db / 20.0)
        high_lin = 10.0 ** (gate_high_db / 20.0)
        t = np.clip((rms_ms - low_lin) / (high_lin - low_lin + 1e-12), 0.0, 1.0)
        target_ms = 0.5 - 0.5 * np.cos(np.pi * t)

        a_att = 1.0 - math.exp(-1.0 / 20.0)
        a_rel = 1.0 - math.exp(-1.0 / 150.0)
        env_ms = np.empty_like(target_ms)
        cur = float(target_ms[0])
        for i, val in enumerate(target_ms):
            cur += (a_att if val > cur else a_rel) * (val - cur)
            env_ms[i] = cur

        frame_centers = (np.arange(n_frames) + 0.5) * step
        gate_gain = np.interp(np.arange(len(arr)), frame_centers, env_ms)
        return np.clip(arr * gate_gain, -1.0, 1.0).astype(np.float32)

    def _write_gated_vocal_wav(self, input_wav: Path, output_wav: Path) -> Path:
        """Apply phase-coherent vocal silence gate and write 32-bit FLOAT WAV."""
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(input_wav), dtype="float32")
        if data.ndim == 1:
            gated = self._apply_vocal_silence_gate(data, sr)
        else:
            mono = np.mean(data, axis=1).astype(np.float32)
            gated_mono = self._apply_vocal_silence_gate(mono, sr)
            mono_abs = np.abs(mono)
            ratio = np.where(mono_abs > 1e-7, np.abs(gated_mono) / np.maximum(mono_abs, 1e-7), 0.0)
            ratio = np.clip(ratio, 0.0, 1.0).astype(np.float32)
            gated = np.clip(data * ratio[:, None], -1.0, 1.0).astype(np.float32)
        sf.write(str(output_wav), gated, sr, subtype="FLOAT")
        return output_wav

    def process_ai_denoise(
        self,
        input_wav: Path,
        output_wav: Path,
        mode: str,
        apply_dehum: bool = False,
        float_output: bool = False,
        silence_gate: bool = False,
    ) -> Path:
        """
        Runs neural speech enhancement (DPDFNet-HR 48kHz or GTCRN) via sherpa_onnx.
        Supports:
          - AI DPDFNet-HR (12 dB - Natural)
          - AI DPDFNet-HR (18 dB - Strong)
          - AI DPDFNet-HR (Uncapped - Deep)
          - AI DPDFNet-HR (Bidirectional - Zero Tail)
          - AI GTCRN (Complex STFT)
        If apply_dehum is True, applies Multi-Notch De-Hum BEFORE feeding to the neural net.
        """
        import numpy as np
        import scipy.signal
        import sherpa_onnx
        import soundfile as sf

        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")

        data, sr = sf.read(str(input_wav))
        if data.ndim > 1:
            mono = np.mean(data, axis=1).astype(np.float32)
        else:
            mono = data.astype(np.float32)

        # 1. Apply De-Hum before neural net ONLY when dehum is active
        if apply_dehum:
            mono = self.apply_dehum_filters(mono, sr)

        base_dir = Path(__file__).resolve().parent.parent
        models_dir = base_dir / "models"

        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")

        def _is_cancelled() -> bool:
            return self._cancel_flag

        dn_mode = DenoiseMode.from_value(mode)
        if dn_mode == DenoiseMode.GTCRN:
            model_path = models_dir / "gtcrn_simple.onnx"
            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                        model=str(model_path)
                    ),
                    provider="cpu"
                )
            )
            denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)
            # GTCRN operates at 16 kHz
            mono_16k = scipy.signal.resample_poly(mono, 16000, sr) if sr != 16000 else mono
            if self._cancel_flag:
                raise InterruptedError("Processing cancelled by user.")
            out_16k = denoiser(mono_16k, 16000).samples
            out_sr = scipy.signal.resample_poly(np.array(out_16k), sr, 16000) if sr != 16000 else np.array(out_16k)
            if len(out_sr) < len(mono):
                out_sr = np.pad(out_sr, (0, len(mono) - len(out_sr)))
            else:
                out_sr = out_sr[:len(mono)]
            processed = out_sr
        elif dn_mode == DenoiseMode.DPDFNET_BIDIRECTIONAL:
            model_path = models_dir / "dpdfnet2_48khz_hr.onnx"
            processed = self._run_dpdfnet_bidirectional(mono, sr, model_path, cancel_check=_is_cancelled)
        else:
            # DPDFNet-HR 48kHz (Natural 12dB, Strong 18dB, or Uncapped 0.0)
            limit = {
                DenoiseMode.DPDFNET_UNCAPPED: 0.0,
                DenoiseMode.DPDFNET_18: 18.0,
                DenoiseMode.DPDFNET_12: 12.0,
            }.get(dn_mode, 12.0)
            model_path = models_dir / "dpdfnet2_48khz_hr.onnx"
            processed = self._run_dpdfnet_mono(mono, sr, model_path, limit_db=limit, cancel_check=_is_cancelled)

        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")

        if silence_gate:
            processed = self._apply_vocal_silence_gate(processed, sr)

        if data.ndim > 1 and data.shape[1] == 2:
            stereo = np.column_stack([processed, processed])
        else:
            stereo = processed

        if float_output:
            sf.write(str(output_wav), stereo, sr, subtype="FLOAT")
        else:
            sf.write(str(output_wav), stereo, sr)
        return output_wav

    def process_background_stft(
        self,
        input_wav: Path,
        output_wav: Path,
        mode: str,
        apply_dehum: bool = True,
        float_output: bool = False,
    ) -> Path:
        """
        Cleans the background (instrumental) stem using SciPy STFT spectral algorithms
        with optional 7-harmonic 50-400 Hz Multi-Notch De-Hum and transient preservation:
          - "Spectral Subtraction" (Variant 1): P95 Band-Weighted STFT Wiener subtraction
            (learns un-ducked optical hiss profile from 95th percentile, protects footsteps
            and 90-450 Hz room tone).
          - "Hybrid Clean 2 (STFT)" (Variant 3, legacy "Hybrid Clean"): P95 Band-Wiener STFT
            + Optical Formant Mid-Scoop (700-3400 Hz bell cut centered at 1600 Hz to
            eliminate post-speech MDX mask surge).
        """
        import numpy as np
        import scipy.ndimage
        import scipy.signal
        import soundfile as sf

        if self._cancel_flag:
            raise InterruptedError("Processing cancelled by user.")

        data, sr = sf.read(str(input_wav))
        if data.ndim > 1:
            mono = np.mean(data, axis=1).astype(np.float32)
        else:
            mono = data.astype(np.float32)

        # 1. Optional 7-harmonic 50-400 Hz De-Hum + 90-4500 Hz 4th-order Butterworth bandpass
        base = self.apply_dehum_filters(mono, sr) if apply_dehum else mono
        high_cut = min(4500.0, sr * 0.48)
        sos_bp = scipy.signal.butter(4, [90.0, high_cut], btype="bandpass", fs=sr, output="sos")
        bp = scipy.signal.sosfiltfilt(sos_bp, base).astype(np.float32)

        # 2. P95 Band-Weighted STFT Wiener Subtraction with Low-Mid Transient Protection
        nperseg = 2048
        noverlap = 1536
        f, _, z_stft = scipy.signal.stft(bp, fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(z_stft)
        pha = np.angle(z_stft)

        noise_p95 = np.percentile(mag, 95, axis=1, keepdims=True)
        noise_p75 = np.percentile(mag, 75, axis=1, keepdims=True)

        low_mask = (f >= 95.0) & (f <= 600.0)
        if np.any(low_mask):
            low_e = np.mean(mag[low_mask, :], axis=0)
            low_base = scipy.ndimage.median_filter(low_e, size=25)
            trans_mask = np.clip((low_e / (low_base + 1e-9) - 1.3) / 0.7, 0.0, 1.0)[None, :]
            trans_mask = scipy.ndimage.gaussian_filter(trans_mask, sigma=(1.0, 1.5))
        else:
            trans_mask = np.zeros((1, mag.shape[1]), dtype=np.float32)

        alpha = np.where(f[:, None] > 450.0, 1.35 * (1.0 - 0.55 * trans_mask), 0.70 * (1.0 - 0.50 * trans_mask))
        prof = np.where(f[:, None] > 450.0, noise_p95, noise_p75)
        floor = np.where(f[:, None] > 450.0, 0.06 + 0.40 * trans_mask, 0.28 + 0.45 * trans_mask)

        gain = np.maximum((mag - alpha * prof) / (mag + 1e-9), floor)
        gain = scipy.ndimage.gaussian_filter(gain.astype(np.float32), sigma=(1.5, 2.0))
        z_clean = mag * gain * np.exp(1j * pha)

        # 3. Variant 3 ("Hybrid Clean 2 (STFT)" / legacy "Hybrid Clean"): Optical Formant Mid-Scoop (700-3400 Hz centered at 1600 Hz)
        is_hybrid = BackgroundFilter.from_value(mode) == BackgroundFilter.HYBRID_CLEAN_2
        if is_hybrid:
            log_f = np.log2(np.maximum(f, 20.0) / 1600.0)
            scoop_curve = 1.0 - 0.78 * np.exp(-(log_f ** 2) / (2.0 * (0.75 ** 2)))
            z_clean = z_clean * scoop_curve[:, None]

        _, clean = scipy.signal.istft(z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap)
        if len(clean) < len(mono):
            clean = np.pad(clean, (0, len(mono) - len(clean)))
        clean = clean[:len(mono)].astype(np.float32)

        # Makeup gain calibrated for exact loudness parity (~ -87.3 dBFS at 20% mix volume)
        clean = clean * (1.85 if is_hybrid else 1.50)
        clean = np.clip(clean, -1.0, 1.0)

        if data.ndim > 1 and data.shape[1] == 2:
            out_audio = np.column_stack([clean, clean])
        else:
            out_audio = clean

        if float_output:
            sf.write(str(output_wav), out_audio, sr, subtype="FLOAT")
        else:
            sf.write(str(output_wav), out_audio, sr)
        return output_wav

    @staticmethod
    def _cleanup_filter_chain(dehum: bool, denoise, soft_expander: bool) -> list:
        """FFmpeg filter list for the de-hum / DSP denoise / soft-expander cleanup.

        Shared by the vocal chain in mix_and_process() and by filter_stream()
        (full-stream pre-separation filtering). No compressor/limiter here -
        those belong to the final vocal mix only.
        """
        filters = []
        if dehum:
            filters.append(
                "highpass=f=80:poles=2,"
                "equalizer=f=50:width_type=q:w=10:g=-18,"
                "equalizer=f=100:width_type=q:w=10:g=-16,"
                "equalizer=f=150:width_type=q:w=10:g=-14,"
                "equalizer=f=200:width_type=q:w=10:g=-12,"
                "equalizer=f=250:width_type=q:w=10:g=-10,"
                "equalizer=f=300:width_type=q:w=10:g=-8"
            )
        dn_mode = DenoiseMode.from_value(denoise)
        if dn_mode != DenoiseMode.OFF:
            if dn_mode == DenoiseMode.MILD_DSP:
                filters.append("afftdn=nr=6:nf=-50:tn=1")
            elif dn_mode == DenoiseMode.STRONG_DSP:
                filters.append("afftdn=nr=14:nf=-40:tn=1")
            else:  # Medium / 10 dB / True
                filters.append("afftdn=nr=10:nf=-45:tn=1")
        if soft_expander:
            # Soft downward expander: gently lowers noise floor by 12 dB in speech pauses
            filters.append("agate=threshold=0.008:ratio=1.6:range=0.25:attack=15:release=400")
        return filters

    @staticmethod
    def is_stft_background_filter(bg_filter: str) -> bool:
        """Return True if *bg_filter* uses Python/SciPy STFT processing instead of FFmpeg."""
        return BackgroundFilter.from_value(bg_filter).is_stft

    @staticmethod
    def compute_bg_solo_gain_db(
        raw_inst_wav: Path,
        target_rms_db: float = -18.0,
        min_gain_db: float = -12.0,
        max_gain_db: float = 48.0,
    ) -> float:
        """Compute a fixed reference monitor gain (dB) from the raw instrumental stem.

        Used by Play BG Solo so every Background Clean mode is audited at the
        same gain (honest A/B loudness comparison, no EBU R128 -70 LUFS cutoff).
        """
        import numpy as np
        import soundfile as sf

        data, _ = sf.read(str(raw_inst_wav), dtype="float64")
        if data.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(data ** 2)))
        if rms <= 1e-5:  # <= -100 dBFS (digital silence)
            return 0.0
        rms_db = 20.0 * math.log10(rms)
        gain_db = max(min_gain_db, min(max_gain_db, target_rms_db - rms_db))
        return round(float(gain_db), 2)

    @staticmethod
    def _background_filter_chain(bg_filter: str, dehum: bool = False) -> list:
        """FFmpeg filter list for cleaning the background (instrumental) stem.

        Note: "Hybrid Clean 1 (FFmpeg)" runs directly in FFmpeg (80-5500 Hz + afftdn + agate).
        "Spectral Subtraction" (Variant 1: P95 Band-Wiener STFT) and "Hybrid Clean 2 (STFT)"
        (Variant 3: P95 STFT + Optical Mid-Scoop 700-3400 Hz, legacy "Hybrid Clean") are
        executed in Python/SciPy via process_background_stft() before FFmpeg; this method
        also provides an FFmpeg fallback chain for direct filter inspection.
        """
        filters = []
        if dehum:
            filters.append(
                "highpass=f=80:poles=2,"
                "equalizer=f=50:width_type=q:w=10:g=-18,"
                "equalizer=f=100:width_type=q:w=10:g=-16,"
                "equalizer=f=150:width_type=q:w=10:g=-14,"
                "equalizer=f=200:width_type=q:w=10:g=-12,"
                "equalizer=f=250:width_type=q:w=10:g=-10,"
                "equalizer=f=300:width_type=q:w=10:g=-8,"
                "equalizer=f=400:width_type=q:w=10:g=-8"
            )

        bg_enum = BackgroundFilter.from_value(bg_filter)
        if bg_enum == BackgroundFilter.CINEMA_BANDPASS:
            filters.extend(["highpass=f=80:poles=2", "lowpass=f=5200:poles=2", "afftdn=nr=8:nf=-48:tn=1"])
        elif bg_enum == BackgroundFilter.GENTLE_EXPANDER:
            filters.extend(["highpass=f=80:poles=2", "lowpass=f=6000:poles=2", "agate=threshold=0.0025:ratio=1.4:range=0.35:attack=20:release=300"])
        elif bg_enum == BackgroundFilter.SPECTRAL_SUBTRACTION:
            filters.extend(["highpass=f=90:poles=2", "lowpass=f=4500:poles=2", "afftdn=nr=10:nf=-48:tn=1"])
        elif bg_enum == BackgroundFilter.HYBRID_CLEAN_1:
            filters.extend([
                "highpass=f=80:poles=2",
                "lowpass=f=5500:poles=2",
                "afftdn=nr=10:nf=-45:tn=1",
                "agate=threshold=0.0020:ratio=1.3:range=0.4:attack=15:release=250",
            ])
        elif bg_enum == BackgroundFilter.HYBRID_CLEAN_2:
            filters.extend(["highpass=f=90:poles=2", "lowpass=f=4500:poles=2", "equalizer=f=1600:width_type=q:w=1.2:g=-12", "afftdn=nr=8:nf=-48:tn=1"])
        elif bg_enum == BackgroundFilter.MUTED:
            filters.append("volume=0")

        return filters

    def _run_af(self, input_file: str, output_file: str, af: str):
        """Run an FFmpeg audio filter chain on a standalone WAV file."""
        cmd = [self.ffmpeg_bin, "-y", "-i", input_file, "-af", af, output_file]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg filter error:\n{res.stderr}")

    def filter_stream(self, input_wav: Path, output_wav: Path,
                      dehum: bool = False, denoise=False, soft_expander: bool = False) -> Path:
        """
        Applies the de-hum / de-noise / soft-expander cleanup to a FULL
        (unseparated) audio stream, before stem separation.

        Same filters as the vocal chain in mix_and_process() (without the
        final compressor/limiter). AI denoise modes run the speech-enhancement
        net on the whole mix - note that music is treated as noise there.
        Returns the path of the filtered file (input_wav when nothing to do).
        """
        input_wav, output_wav = Path(input_wav), Path(output_wav)
        is_ai_denoise = DenoiseMode.from_value(denoise).is_ai

        if is_ai_denoise:
            self.process_ai_denoise(
                input_wav=input_wav,
                output_wav=output_wav,
                mode=denoise,
                apply_dehum=bool(dehum)
            )
            if soft_expander:
                temp = input_wav.parent / f"_expander_{output_wav.stem}.wav"
                self._run_af(str(output_wav), str(temp),
                             "agate=threshold=0.008:ratio=1.6:range=0.25:attack=15:release=400")
                os.replace(str(temp), str(output_wav))
            return output_wav

        chain = self._cleanup_filter_chain(bool(dehum), denoise, bool(soft_expander))
        if not chain:
            return input_wav  # nothing to filter - keep the original file
        self._run_af(str(input_wav), str(output_wav), ",".join(chain))
        return output_wav

    def _measure_mixed_lufs(
        self,
        vocal_wav: Path,
        bg_wav: Path,
        voc_chain: str,
        bg_chain: str,
        target_lufs: float,
    ) -> float:
        """Measure integrated pre-loudness LUFS of the processed vocal+bg mix without writing temp files."""
        filter_complex = (
            f"[0:a]{voc_chain}[voc_proc];"
            f"[1:a]{bg_chain}[bg_vol];"
            f"[voc_proc][bg_vol]amix=inputs=2:duration=first[mixed];"
            f"[mixed]loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json"
        )
        cmd = [
            self.ffmpeg_bin, "-hide_banner",
            "-i", str(vocal_wav),
            "-i", str(bg_wav),
            "-filter_complex", filter_complex,
            "-f", "null", "-",
        ]
        stderr = self._run_ffmpeg(cmd, error_prefix="FFmpeg LUFS measure error", check=False)
        matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
        if not matches:
            return -99.0
        try:
            data = json.loads(matches[-1])
            return float(data.get("input_i", -99.0))
        except (TypeError, ValueError, json.JSONDecodeError):
            return -99.0

    def mix_and_process(
        self,
        video_file: Path,
        vocal_wav: Path,
        instrumental_wav: Path,
        output_file: Path,
        vocal_params: str = "-25:4:0.2:500:8",
        background_volume: float = 0.2,
        target_lufs: float = -16.0,
        keep_original_audio: bool = True,
        audio_codec: str = "aac",
        audio_bitrate: str = "192k",
        sample_rate: int = 48000,
        dehum: bool = False,
        denoise = False,
        soft_expander: bool = False,
        background_filter: str = "Off",
        mix_mode: str = "Off (Standard)",
        status_callback = None
    ):
        """
        Combines vocals and background with dynamic compression, ducking,
        optional de-hum/de-noise filters, soft expander, and EBU R128 loudness normalization,
        remuxing into the final MP4.

        audio_codec / audio_bitrate / sample_rate set the OUTPUT audio format
        (e.g. "aac"/"192k"/48000, "ac3"/"512k"/48000, "libmp3lame"/"192k"/44100).
        mix_mode selects:
          - "Off (Standard)": legacy PCM_16 stems + 1-pass loudnorm.
          - "FLOAT + Gate (Loudnorm)": 32-bit FLOAT stems + vocal silence gate + 1-pass loudnorm.
          - "FLOAT + Gate + Cap (+28 dB)": 32-bit FLOAT stems + vocal silence gate + +28 dB capped gain + limiter.
        """
        from concurrent.futures import ThreadPoolExecutor

        th, ratio, attack, release, knee = vocal_params.split(":")

        mix_enum = MixMode.from_value(mix_mode)
        denoise_enum = DenoiseMode.from_value(denoise)
        bg_enum = BackgroundFilter.from_value(background_filter)
        use_voc_fix = mix_enum.use_float_and_gate
        use_gain_cap = mix_enum.use_gain_cap

        is_ai_denoise = denoise_enum.is_ai
        bg_mode = bg_enum.value
        is_stft_bg = bg_enum.is_stft

        temp_ai_vocal = vocal_wav.parent / f"_ai_denoised_{vocal_wav.stem}.wav" if is_ai_denoise else None
        temp_gated_vocal = vocal_wav.parent / f"_gated_voc_{vocal_wav.stem}.wav" if (use_voc_fix and not is_ai_denoise) else None
        temp_stft_bg = instrumental_wav.parent / f"_stft_bg_{instrumental_wav.stem}.wav" if is_stft_bg else None

        try:
            if is_ai_denoise and is_stft_bg:
                if status_callback:
                    status_callback("Stage 3/3: AI Vocal De-Noise + STFT Background (parallel)...")
                with ThreadPoolExecutor(max_workers=2) as ex:
                    f_voc = ex.submit(
                        self.process_ai_denoise,
                        input_wav=vocal_wav,
                        output_wav=temp_ai_vocal,
                        mode=denoise,
                        apply_dehum=bool(dehum),
                        float_output=use_voc_fix,
                        silence_gate=use_voc_fix,
                    )
                    f_bg = ex.submit(
                        self.process_background_stft,
                        input_wav=instrumental_wav,
                        output_wav=temp_stft_bg,
                        mode=bg_mode,
                        apply_dehum=bool(dehum),
                        float_output=use_voc_fix,
                    )
                    f_voc.result()
                    f_bg.result()
            elif is_ai_denoise:
                if status_callback:
                    status_callback("Stage 3/3: AI Vocal De-Noise (parallel CPU)...")
                self.process_ai_denoise(
                    input_wav=vocal_wav,
                    output_wav=temp_ai_vocal,
                    mode=denoise,
                    apply_dehum=bool(dehum),
                    float_output=use_voc_fix,
                    silence_gate=use_voc_fix,
                )
            elif is_stft_bg:
                if status_callback:
                    status_callback("Stage 3/3: STFT Background Clean...")
                self.process_background_stft(
                    input_wav=instrumental_wav,
                    output_wav=temp_stft_bg,
                    mode=bg_mode,
                    apply_dehum=bool(dehum),
                    float_output=use_voc_fix,
                )

            if is_ai_denoise:
                input_vocal_for_mix = temp_ai_vocal
            elif temp_gated_vocal is not None:
                input_vocal_for_mix = self._write_gated_vocal_wav(vocal_wav, temp_gated_vocal)
            else:
                input_vocal_for_mix = vocal_wav

            voc_filters = []
            # When NOT using AI denoiser, the cleanup filters come from the shared chain builder
            if not is_ai_denoise:
                voc_filters.extend(self._cleanup_filter_chain(bool(dehum), denoise, bool(soft_expander)))
            elif soft_expander:
                voc_filters.append("agate=threshold=0.008:ratio=1.6:range=0.25:attack=15:release=400")

            voc_filters.append(
                f"acompressor=threshold={th}dB:ratio={ratio}:attack={attack}:release={release}:knee={knee}dB"
            )
            voc_filters.append("alimiter=limit=-2dB")
            voc_chain = ",".join(voc_filters)

            if is_stft_bg:
                input_bg_for_mix = temp_stft_bg
                bg_filters = [f"volume={background_volume}"]
            else:
                input_bg_for_mix = instrumental_wav
                bg_filters = self._background_filter_chain(background_filter, dehum=bool(dehum))
                bg_filters.append(f"volume={background_volume}")
            bg_chain = ",".join(bg_filters)

            if use_gain_cap:
                if status_callback:
                    status_callback("Stage 3/3: Measuring mix LUFS for +28 dB gain cap...")
                measured_i = self._measure_mixed_lufs(
                    input_vocal_for_mix, input_bg_for_mix, voc_chain, bg_chain, target_lufs
                )
                if not math.isfinite(measured_i) or measured_i <= -70.0:
                    delta_db = 0.0
                else:
                    delta_db = min(28.0, max(-12.0, float(target_lufs) - measured_i))
                loudness_stage = f"[mixed]volume={delta_db:.2f}dB,alimiter=limit=-1.5dB:attack=5:release=50[out_final]"
            else:
                loudness_stage = f"[mixed]loudnorm=I={target_lufs}:TP=-1.5:LRA=11[out_final]"

            if status_callback:
                status_callback("Stage 3/3: FFmpeg mixing, loudness & video remuxing...")

            filter_complex = (
                f"[1:a]{voc_chain}[voc_proc];"
                f"[2:a]{bg_chain}[bg_vol];"
                f"[voc_proc][bg_vol]amix=inputs=2:duration=first[mixed];"
                f"{loudness_stage}"
            )

            cmd = [
                self.ffmpeg_bin, "-y",
                "-i", str(video_file),
                "-i", str(input_vocal_for_mix),
                "-i", str(input_bg_for_mix),
                "-filter_complex", filter_complex,
                "-map", "0:v?",
                "-map", "[out_final]"
            ]

            if keep_original_audio:
                cmd.extend([
                    "-map", "0:a",
                    "-metadata:s:a:0", "title=AI Reconstructed",
                    "-metadata:s:a:1", "title=Original Audio"
                ])
            else:
                cmd.extend([
                    "-metadata:s:a:0", "title=AI Reconstructed (Original removed)"
                ])

            cmd.extend([
                "-c:v", "copy",
                "-c:a", audio_codec,
                "-b:a", audio_bitrate,
                "-ar", str(sample_rate),
                str(output_file)
            ])

            self._run_ffmpeg(cmd, error_prefix="FFmpeg mixing error")
        finally:
            for tmp in (temp_ai_vocal, temp_gated_vocal, temp_stft_bg):
                if tmp and tmp.exists():
                    try:
                        tmp.unlink()
                    except Exception:
                        pass

        return output_file

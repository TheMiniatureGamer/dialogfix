import logging
import os
import sys
from pathlib import Path

import numpy as np


def _register_nvidia_dll_paths():
    """Register pip-installed NVIDIA CUDA/cuDNN DLL folders on Windows so
    onnxruntime-gpu can locate cudnn64_9.dll / cublas64_12.dll inside venv."""
    if sys.platform != "win32":
        return
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    current_path = os.environ.get("PATH", "")
    for bin_dir in nvidia_root.glob("*/bin"):
        if bin_dir.is_dir():
            bin_str = str(bin_dir)
            if bin_str not in current_path:
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
                current_path = os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(bin_str)
                except OSError:
                    pass


_register_nvidia_dll_paths()

import onnxruntime as ort
import scipy.signal
import soundfile as sf

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

class MDXEngine:
    """
    Ultralight pure ONNX Runtime engine for MDX-Net source separation.
    Zero PyTorch dependencies. Supports DirectML, CUDA, and CPU.
    """
    def __init__(self, model_path: str = None, preferred_provider: str = "auto"):
        self.model_path = model_path
        self.session = None
        self.providers = []
        self.active_provider = "CPU"

        # MDX-Net UVR-MDX-NET-Inst_HQ_3 default parameters
        # Primary stem trained by this model is INSTRUMENTAL
        self.dim_f = 3072
        self.dim_t = 256
        self.n_fft = 6144
        self.hop_length = 1024
        self.compensate = 1.022
        self.sample_rate = 44100

        # Periodic Hann window for exact match with MDX-Net training
        self.window = scipy.signal.windows.hann(self.n_fft, sym=False).astype(np.float32)

        self._setup_providers(preferred_provider)
        if model_path:
            self.load_model(model_path)

    def _setup_providers(self, preferred):
        available = ort.get_available_providers()
        logger.info(f"Available ONNX execution providers: {available}")

        chosen = []
        if preferred == "cuda" and "CUDAExecutionProvider" in available:
            chosen.append("CUDAExecutionProvider")
        elif preferred == "directml" and "DmlExecutionProvider" in available:
            chosen.append("DmlExecutionProvider")
        elif preferred == "auto":
            # Auto-priority: DirectML or CUDA first, then CPU
            if "DmlExecutionProvider" in available:
                chosen.append("DmlExecutionProvider")
            elif "CUDAExecutionProvider" in available:
                chosen.append("CUDAExecutionProvider")

        chosen.append("CPUExecutionProvider")
        self.providers = chosen

    def load_model(self, model_path: str):
        path = Path(model_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.log_severity_level = 3  # Quiet logs

        logger.info(f"Loading ONNX model: {path.name}")
        self.session = ort.InferenceSession(str(path), sess_options=sess_options, providers=self.providers)
        self.active_provider = self.session.get_providers()[0]
        logger.info(f"Model loaded successfully. Active provider: {self.active_provider}")

    def _stft(self, audio_stereo):
        """
        Computes Short-Time Fourier Transform for 2-channel stereo audio.
        Returns shape (4, dim_f, dim_t) formatted for MDX-Net:
        [L_real, L_imag, R_real, R_imag]
        """
        pad = self.n_fft // 2
        # Reflect padding matching torch.stft center=True
        padded = np.pad(audio_stereo, ((0, 0), (pad, pad)), mode="reflect")

        # Calculate frames
        num_frames = (padded.shape[1] - self.n_fft) // self.hop_length + 1
        stft_res = np.zeros((2, self.n_fft // 2 + 1, num_frames), dtype=np.complex64)

        for ch in range(2):
            frames = np.lib.stride_tricks.as_strided(
                padded[ch],
                shape=(num_frames, self.n_fft),
                strides=(padded.strides[1] * self.hop_length, padded.strides[1])
            )
            windowed = frames * self.window
            spec = np.fft.rfft(windowed, axis=1).T  # (freq_bins, frames)
            stft_res[ch] = spec

        # Zero out the first 3 low-frequency bins (MDX standard)
        stft_res[:, :3, :] = 0.0

        # Slice to dim_f
        stft_sliced = stft_res[:, :self.dim_f, :]

        # Format into 4 channels: [L_real, L_imag, R_real, R_imag]
        out = np.zeros((4, self.dim_f, num_frames), dtype=np.float32)
        out[0] = np.real(stft_sliced[0])
        out[1] = np.imag(stft_sliced[0])
        out[2] = np.real(stft_sliced[1])
        out[3] = np.imag(stft_sliced[1])
        return out

    def _istft(self, spec_4ch, target_length):
        """
        Inverse STFT from 4-channel tensor [L_real, L_imag, R_real, R_imag]
        back to stereo audio (2, target_length).
        """
        num_bins = self.n_fft // 2 + 1
        num_frames = spec_4ch.shape[-1]

        # Reconstruct complex spectrogram
        spec_complex = np.zeros((2, num_bins, num_frames), dtype=np.complex64)
        spec_complex[0, :self.dim_f, :] = spec_4ch[0] + 1j * spec_4ch[1]
        spec_complex[1, :self.dim_f, :] = spec_4ch[2] + 1j * spec_4ch[3]

        # Overlap-add ISTFT
        pad = self.n_fft // 2
        total_samples = (num_frames - 1) * self.hop_length + self.n_fft
        audio = np.zeros((2, total_samples), dtype=np.float32)
        window_sum = np.zeros(total_samples, dtype=np.float32)

        win_sq = self.window ** 2
        for t in range(num_frames):
            start = t * self.hop_length
            end = start + self.n_fft
            for ch in range(2):
                time_frame = np.fft.irfft(spec_complex[ch, :, t], n=self.n_fft) * self.window
                audio[ch, start:end] += time_frame
            window_sum[start:end] += win_sq

        # Normalize overlap
        valid = window_sum > 1e-7
        audio[:, valid] /= window_sum[valid]

        # Remove center padding
        audio = audio[:, pad:pad + target_length]
        return audio

    def separate_audio(self, audio_file: str, output_dir: str = None,
                       overlap: float = 0.25, progress_callback=None, cancel_check=None):
        """
        Separates vocal and instrumental stems from an audio file.
        Returns paths to (vocal_wav, instrumental_wav).
        """
        if self.session is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        input_path = Path(audio_file).resolve()
        out_dir = Path(output_dir).resolve() if output_dir else input_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load audio with soundfile
        audio, sr = sf.read(str(input_path), dtype="float32")
        if audio.ndim == 1:
            # Convert mono to stereo
            audio = np.column_stack((audio, audio))
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

        mix = audio.T
        num_samples = mix.shape[1]

        # Normalize audio peak before demixing (standard MDX practice)
        peak = np.abs(mix).max()
        if peak > 1.0:
            mix_input = mix / peak
        else:
            mix_input = mix

        # 2. Chunk processing parameters with edge trimming (UVR standard)
        trim = self.n_fft // 2
        chunk_size = self.hop_length * (self.dim_t - 1)
        gen_size = chunk_size - 2 * trim
        pad = gen_size + trim - (num_samples % gen_size)
        mixture = np.concatenate((np.zeros((2, trim), dtype="float32"), mix_input, np.zeros((2, pad), dtype="float32")), axis=1)
        step = int((1.0 - overlap) * chunk_size)

        result = np.zeros((1, 2, mixture.shape[1]), dtype=np.float32)
        divider = np.zeros((1, 2, mixture.shape[1]), dtype=np.float32)

        total_chunks = max(1, int(np.ceil((mixture.shape[1] - chunk_size) / step)) + 1)
        logger.info(f"Starting separation ({total_chunks} chunks, provider: {self.active_provider})...")

        chunk_idx = 0
        for i in range(0, mixture.shape[1], step):
            if cancel_check and cancel_check():
                raise InterruptedError("Separation cancelled by user.")
            start = i
            end = min(i + chunk_size, mixture.shape[1])
            actual_len = end - start
            if actual_len <= 0:
                break

            chunk = mixture[:, start:end]
            if actual_len < chunk_size:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_size - actual_len)), mode="constant")

            # STFT -> shape (1, 4, dim_f, dim_t)
            spec_chunk = self._stft(chunk)
            spec_chunk = np.expand_dims(spec_chunk, axis=0)

            # ONNX Inference (UVR-MDX-NET-Inst_HQ_3 predicts Instrumental)
            pred_spec = self.session.run(None, {"input": spec_chunk})[0][0]

            # ISTFT -> shape (2, chunk_size)
            pred_chunk = self._istft(pred_spec, chunk_size)[None, :, :]

            # Overlap-add weighting with Hanning window
            win = np.hanning(actual_len).astype(np.float32)[None, None, :]
            pred_chunk[..., :actual_len] *= win
            divider[..., start:end] += win
            result[..., start:end] += pred_chunk[..., :actual_len]

            chunk_idx += 1
            if progress_callback:
                progress_callback(min(1.0, chunk_idx / total_chunks))

        # Normalize overlap & trim edge padding
        valid_mask = divider > 1e-7
        tar_waves = np.zeros_like(result)
        tar_waves[valid_mask] = result[valid_mask] / divider[valid_mask]
        tar_waves = tar_waves[:, :, trim:-trim][0, :, :num_samples]

        instrumental = tar_waves
        if peak > 1.0:
            instrumental *= peak

        # 3. Derive Vocals (speech) by subtracting Instrumental with compensation factor
        # UVR standard formula: Vocals = Mix - (Instrumental * compensate)
        vocals = mix - (instrumental * self.compensate)

        # 4. Save output WAV files via soundfile
        vocal_path = out_dir / f"{input_path.stem}_(Vocals).wav"
        inst_path = out_dir / f"{input_path.stem}_(Instrumental).wav"

        sf.write(str(vocal_path), vocals.T, sr, subtype="PCM_16")
        sf.write(str(inst_path), instrumental.T, sr, subtype="PCM_16")

        logger.info(f"Saved vocals (speech): {vocal_path.name}")
        logger.info(f"Saved instrumental (background): {inst_path.name}")
        return vocal_path, inst_path

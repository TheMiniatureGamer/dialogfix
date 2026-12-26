"""Shared single-file audio reconstruction pipeline used by both GUI and CLI.

Runs the full processing chain inside an isolated temporary job directory and
cleans up both partial outputs (on error/cancellation) and temp artifacts.
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Callable

from .settings import ProcessingSettings


def process_file(
    input_file: Path,
    output_file: Path,
    settings: ProcessingSettings,
    processor,
    engine,
    temp_root: Path,
    *,
    job_prefix: str = "_job_",
    on_stage: Callable[[str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Process one media file end-to-end: extract -> optional de-click -> MDX -> mix/remux.

    Always isolates intermediate WAV files under ``temp_root/<job_prefix><uuid>``,
    removes partial ``output_file`` on failure or cancellation, and cleans ``job_dir``.
    """
    input_path = Path(input_file)
    output_path = Path(output_file)
    job_dir = Path(temp_root) / f"{job_prefix}{uuid.uuid4().hex[:8]}"
    job_dir.mkdir(parents=True, exist_ok=True)
    temp_extract_wav = job_dir / "extracted.wav"
    temp_declick_wav = job_dir / "declick.wav"

    def _emit_stage(msg: str) -> None:
        if on_stage is not None:
            on_stage(msg)

    def _emit_progress(val: float) -> None:
        if on_progress is not None:
            on_progress(val)

    def _emit_log(msg: str) -> None:
        if on_log is not None:
            on_log(msg)

    def _check_cancelled() -> None:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Stopped by user.")

    try:
        # 1. Extract audio stream
        _emit_stage("Stage 1/3: Extracting audio stream (FFmpeg)...")
        processor.extract_audio_from_video(input_path, temp_extract_wav)
        _emit_progress(0.15)
        _check_cancelled()

        # 1b. Optional Pre-MDX De-Click (AR-24 Safe)
        sep_input_wav = temp_extract_wav
        if settings.declick:
            _emit_stage("Stage 1b/3: Pre-MDX De-Click (AR-24 Safe)...")
            declick_kwargs = {}
            if on_progress is not None:
                declick_kwargs["progress_callback"] = lambda pct: _emit_progress(0.15 + pct * 0.05)
            if cancel_check is not None:
                declick_kwargs["cancel_check"] = cancel_check
            sep_input_wav, n_ev, rep_ms = processor.apply_declick_ar24_wav(
                temp_extract_wav,
                temp_declick_wav,
                **declick_kwargs,
            )
            _emit_log(f"[De-Click] Pre-MDX AR-24 repaired {n_ev} click(s) ({rep_ms:.1f} ms).")
            _check_cancelled()

        # 2. Separate stems with MDX-Net ONNX
        provider_name = getattr(engine, "active_provider", "CPU")
        _emit_stage(f"Stage 2/3: AI Speech Separation ({provider_name})...")
        if on_progress is None and cancel_check is None:
            vocal_wav, inst_wav = engine.separate_audio(sep_input_wav, output_dir=str(job_dir))
        else:
            base_p, span_p = (0.20, 0.65) if settings.declick else (0.15, 0.70)
            sep_kwargs = {}
            if on_progress is not None:
                sep_kwargs["progress_callback"] = lambda pct, bp=base_p, sp=span_p: _emit_progress(bp + pct * sp)
            if cancel_check is not None:
                sep_kwargs["cancel_check"] = cancel_check
            vocal_wav, inst_wav = engine.separate_audio(
                sep_input_wav,
                output_dir=str(job_dir),
                **sep_kwargs,
            )
        _check_cancelled()

        # 3. Mix, master, and remux into output video
        _emit_stage("Stage 3/3: Audio DSP mastering & Video remuxing (FFmpeg)...")
        _emit_progress(0.90)
        mix_kwargs = settings.to_mix_kwargs()
        if on_stage is not None:
            mix_kwargs["status_callback"] = on_stage

        processor.mix_and_process(
            video_file=input_path,
            vocal_wav=vocal_wav,
            instrumental_wav=inst_wav,
            output_file=output_path,
            **mix_kwargs,
        )
    except BaseException:
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)

    return output_path

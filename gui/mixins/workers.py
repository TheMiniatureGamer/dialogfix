"""Processing worker mixin.

Backend initialisation (FFmpeg, libVLC, ONNX engine) and the batch
processing pipeline that runs in a daemon thread.
"""
import threading
from tkinter import messagebox

from core.audio_processor import AudioProcessor
from core.mdx_engine import MDXEngine
from core.pipeline import process_file
from core.settings import ProcessingSettings
from core.vlc_player import VlcPlayer

from ..constants import DEFAULT_MDX_MODEL, TEMP_DIR


class ProcessingWorkerMixin:
    def _ui(self, fn):
        """Dispatch a UI callable to the main Tk thread when _post_ui is available."""
        post = getattr(self, "_post_ui", None)
        if post is not None:
            post(fn)
        else:
            fn()

    def _init_backend_async(self):
        def worker():
            try:
                self._log("Initializing engine...")
                self.processor = AudioProcessor()
                self._log(f"FFmpeg detected: {self.processor.ffmpeg_bin}")

                self.player = VlcPlayer()
                if self.player.available:
                    self._log(f"Player ready: {self.player.reason}")
                else:
                    self._log(f"[Player] libVLC unavailable ({self.player.reason}) - "
                              f"install VLC or add it to PATH.")

                model_file = DEFAULT_MDX_MODEL
                if not model_file.exists():
                    self._log(f"ERROR: Model file not found at {model_file}!")
                    return

                self.engine = MDXEngine(str(model_file))
                self._log(f"AI Engine ready. Active provider: {self.engine.active_provider}")

                saved_files = self.config.get("input_files")
                if isinstance(saved_files, list) and saved_files:
                    self._ui(lambda sf=saved_files: self._restore_saved_files(sf))
                elif self.input_path.get().strip():
                    self._ui(self._on_target_changed)
            except Exception as e:
                self._log(f"Initialization error: {e}")
        threading.Thread(target=worker, daemon=True).start()

    def _snapshot_job_settings(self) -> dict:
        """Capture UI variables on the main thread before starting the background worker."""
        settings = ProcessingSettings.from_dict(
            {
                "declick": bool(self.declick.get()),
                "compressor": self.compressor.get(),
                "bg_vol": float(self.bg_vol.get()),
                "lufs": float(self.lufs.get()),
                "keep_original": bool(self.keep_original.get()),
                "audio_codec": self.audio_codec,
                "audio_bitrate": self.audio_bitrate,
                "audio_sample_rate": int(self.audio_sample_rate),
                "dehum": bool(self.dehum.get()),
                "denoise_level": self.denoise_level.get(),
                "soft_expander": bool(self.soft_expander.get()),
                "background_filter": self.background_filter.get(),
                "mix_mode": self.mix_mode.get(),
            }
        )
        return {
            "files": list(self.files_list),
            "settings": settings,
        }

    def _start_processing(self):
        if not self.files_list:
            messagebox.showwarning("Missing Target", "Please select a folder or file to process.")
            return

        if not self.engine:
            messagebox.showerror("Please Wait", "AI engine is still initializing. Please wait a moment.")
            return

        if getattr(self, "_preview_rendering", False):
            messagebox.showwarning(
                "Preview Rendering",
                "Please wait for preview rendering to finish before starting batch processing.",
            )
            return

        self._stop_preview_playback()
        if self.processor:
            self.processor.reset_cancel()
        job_settings = self._snapshot_job_settings()
        self.is_running = True
        self.stop_requested = False
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal", fg_color="red", hover_color="darkred")
        threading.Thread(target=self._run_task, args=(job_settings,), daemon=True).start()

    def _stop_processing(self):
        if self.is_running:
            self.stop_requested = True
            if self.processor:
                self.processor.cancel_processing()
            self._log("\nStopping process and cleaning up temporary files...")

    def _run_task(self, job_settings: dict = None):
        try:
            snapshot = job_settings if job_settings is not None else self._snapshot_job_settings()
            files = list(snapshot["files"])
            proc_settings: ProcessingSettings = snapshot["settings"]
            total = len(files)
            failed_count = 0

            self._log(f"\nQueue contains {total} file(s). Starting processing...")
            self._ui(lambda: self.prog_total.set(0))
            self._ui(lambda t=total: self.lbl_total_info.configure(text=f"Total Progress: 0/{t}"))

            for idx, input_file in enumerate(files):
                if self.stop_requested:
                    self._log("\nProcessing stopped by user.")
                    break

                output_file = input_file.parent / f"{input_file.stem}_FIXED.mp4"
                if output_file.exists():
                    self.file_status_map[str(input_file)] = "FIXED"
                    self._log(f"\n[{idx+1}/{total}] Skipping (already FIXED): {input_file.name}")
                    pct_total = (idx + 1) / total
                    self._ui(lambda p=pct_total: self.prog_total.set(p))
                    self._ui(lambda i=idx + 1, t=total: self.lbl_total_info.configure(text=f"Total Progress: {i}/{t}"))
                    continue

                self.file_status_map[str(input_file)] = "PROCESSING"
                self._ui(self._render_files_list)

                self._log(f"\n[{idx+1}/{total}] Processing: {input_file.name}")
                self._ui(lambda name=input_file.name: self.lbl_file_info.configure(text=f"Processing: {name}"))
                self._ui(lambda i=idx + 1, t=total: self.lbl_total_info.configure(text=f"Total Progress: {i}/{t}"))
                self._ui(lambda: self.prog_file.set(0.0))

                def _on_stage(msg, name=input_file.name):
                    self._ui(lambda m=msg, n=name: self.lbl_file_info.configure(text=f"{n} — {m}"))

                def _on_progress(pct, file_idx=idx, n_total=total):
                    total_pct = (file_idx + pct) / n_total
                    self._ui(lambda p=pct: self.prog_file.set(p))
                    self._ui(lambda tp=total_pct: self.prog_total.set(tp))

                try:
                    process_file(
                        input_file=input_file,
                        output_file=output_file,
                        settings=proc_settings,
                        processor=self.processor,
                        engine=self.engine,
                        temp_root=TEMP_DIR,
                        job_prefix="_job_",
                        on_stage=_on_stage,
                        on_progress=_on_progress,
                        on_log=self._log,
                        cancel_check=lambda: self.stop_requested,
                    )
                except InterruptedError:
                    self.file_status_map[str(input_file)] = "PENDING"
                    self._ui(lambda: self.prog_file.set(0.0))
                    self._ui(lambda: self.lbl_file_info.configure(text="Stopped by user."))
                    self._log(f"-> STOPPED: Cancelled {input_file.name} and cleaned process temp.")
                    break
                except Exception as exc:
                    failed_count += 1
                    self.file_status_map[str(input_file)] = "ERROR"
                    pct_total = (idx + 1) / total
                    self._ui(lambda: self.prog_file.set(0.0))
                    self._ui(lambda name=input_file.name: self.lbl_file_info.configure(text=f"Error: {name}"))
                    self._ui(lambda p=pct_total: self.prog_total.set(p))
                    self._ui(lambda i=idx + 1, t=total: self.lbl_total_info.configure(text=f"Total Progress: {i}/{t}"))
                    self._ui(self._render_files_list)
                    self._log(f"-> ERROR ({input_file.name}): {exc}")
                    continue

                self.file_status_map[str(input_file)] = "FIXED"
                self._ui(self._render_files_list)

                pct_total = (idx + 1) / total
                self._ui(lambda: self.prog_file.set(1.0))
                self._ui(lambda: self.lbl_file_info.configure(text="File finished."))
                self._ui(lambda p=pct_total: self.prog_total.set(p))
                self._ui(lambda i=idx + 1, t=total: self.lbl_total_info.configure(text=f"Total Progress: {i}/{t}"))
                self._log(f"-> SUCCESS: Saved {output_file.name}")

            if not self.stop_requested:
                if failed_count:
                    self._log(f"\nQueue finished: {total - failed_count}/{total} succeeded, {failed_count} failed.")
                else:
                    self._log("\nAll files have been successfully processed!")
        except Exception:
            import traceback
            err = traceback.format_exc()
            self._log(f"\nCRITICAL ERROR:\n{err}")
        finally:
            self.is_running = False
            self.stop_requested = False
            if self.processor and hasattr(self.processor, "reset_cancel"):
                self.processor.reset_cancel()
            self._ui(lambda: self.btn_run.configure(state="normal"))
            self._ui(lambda: self.btn_stop.configure(state="disabled", fg_color="gray"))
            self._ui(self._render_files_list)

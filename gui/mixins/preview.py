"""Preview player mixin.

All playback logic for the in-app preview: the libVLC single-clock
playhead, A/B clip playback (original / reconstructed), scrubbing,
markers, the floating video window and thumbnail updates.

The libVLC audio clock (``player.time_ms()``) is the ONLY source of
playhead truth - there is no wall-clock estimation anywhere in this
path. Every media session gets a generation id; callbacks from dead
sessions are dropped.
"""
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

from ..constants import AUDIO_CODECS, TEMP_DIR


class PreviewPlayerMixin:
    # ---------------- Time helpers ----------------
    def _format_time(self, seconds: float) -> str:
        s = max(0, int(seconds))
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        return f"{h:02d}:{m:02d}:{sec:02d}"

    def _update_time_labels(self):
        time_str = self._format_time(self.seek_seconds)
        dur_str = self._format_time(self.video_duration)
        marker_str = self._format_time(self.marker_time)
        self.lbl_seek_time.configure(text=f"{time_str} / {dur_str}")
        self.lbl_marker_info.configure(text=f"Marker: {marker_str}")

    def _get_preview_duration_seconds(self) -> int:
        dur_str = self.preview_duration_var.get().replace("s", "").strip()
        try:
            return max(1, int(dur_str))
        except ValueError:
            return 15

    def _dispatch_ui(self, fn):
        """Dispatch UI updates safely from background threads without breaking simple stubs."""
        post = getattr(self, "_post_ui", None)
        if post is not None:
            post(fn)
        else:
            self.after(0, fn)

    def _on_duration_changed(self, choice):
        self._refresh_play_buttons()
        save_soon = getattr(self, "_save_config_soon", None)
        if save_soon is not None:
            save_soon()

    def _on_spacebar(self, event):
        widget = self.focus_get()
        if isinstance(widget, (tk.Entry, tk.Text, ctk.CTkEntry, ctk.CTkTextbox)):
            return
        self._on_click_preview()
        return "break"

    def _on_click_preview(self):
        if self.is_playing:
            self._toggle_pause()
        else:
            self._toggle_play_orig_clip()

    # ---------------- Playback Engine (libVLC - single clock) ----------------
    def _video_hwnd(self):
        """HWND of the surface libVLC renders into: the floating frame, or the docked one."""
        host = self.frame_video_float if self.frame_video_float is not None else self.frame_video_container
        try:
            host.update_idletasks()
            return host.winfo_id()
        except Exception:
            return None

    def _position_from_pts(self, pts: float) -> float:
        """Map the media clock (seconds from the start of the played media) onto the film timeline."""
        base = self.pts_offset if self.pts_offset is not None else self.marker_time
        pos = base + pts
        if self.video_duration > 0:
            pos = min(self.video_duration, max(0.0, pos))
        return pos

    def _set_slider_position(self, pos: float):
        """Programmatic slider move. CTkSlider.set() does not fire the command; the
        _suppress_scrub flag guards against any echo."""
        self._suppress_scrub = True
        try:
            self.slider_seek.set(pos)
        finally:
            self._suppress_scrub = False

    def _start_playback(self, media_path, source: str, start_pos: float, clip_dur=None) -> bool:
        """Open exactly one media session. start_pos is the TIMELINE position playback starts at.

        pts_offset: media clock 0.0 corresponds to this timeline position.
          orig_clip -> the media IS the film, clock is absolute (offset 0).
          mod_clip  -> the rendered clip starts at 0, film starts at the marker.
        """
        if not self.player or not self.player.available:
            self._log("[Player] libVLC is not available - preview playback disabled.")
            return False

        self.playback_generation += 1
        self.playing_source = source
        self.play_start_position = start_pos
        self.play_duration_limit = clip_dur
        self.last_pts = None
        self._user_scrubbing = False

        if source in ("mod_clip", "bg_solo"):
            start_ms = 0
            stop_ms = int(clip_dur * 1000) if clip_dur else None
            self.pts_offset = start_pos
        else:
            # orig_clip: the media IS the film, so the clock is absolute.
            start_ms = int(round(start_pos * 1000))
            stop_ms = int(round((start_pos + clip_dur) * 1000)) if clip_dur else None
            self.pts_offset = 0.0

        self.clip_stop_at = (start_pos + clip_dur) if clip_dur else None

        ok = self.player.play(
            media_path,
            start_ms=start_ms,
            stop_ms=stop_ms,
            embed_hwnd=self._video_hwnd(),
        )
        if not ok:
            self._log(f"[Player] Could not start playback: {self.player.last_error()}")
            self.playing_source = "idle"
            self.is_playing = False
            self.is_paused = False
            return False

        self.playback_media = media_path
        self.is_playing = True
        self.is_paused = False
        self._start_playback_tracking()
        self._refresh_play_buttons()
        return True

    def _start_playback_tracking(self):
        if self._playback_timer:
            self.after_cancel(self._playback_timer)
        self._tick_playback()

    def _tick_playback(self):
        """The libVLC audio clock is the ONLY source of playhead truth (no wall clock)."""
        if not self.is_playing:
            return
        if not self.player or not self.player.available:
            self._on_playback_ended()
            return

        state = self.player.state()
        self.is_paused = (state == "paused")

        if state in ("end", "stopped", "error") or self.player.end_reached():
            self._on_playback_ended()
            return

        clock_ms = self.player.time_ms()
        if clock_ms >= 0:
            pts = clock_ms / 1000.0
            self._on_player_pts(pts, generation=self.playback_generation)
            if (
                self.play_duration_limit is not None
                and self.clip_stop_at is not None
                and self._position_from_pts(pts) >= self.clip_stop_at
            ):
                self._stop_preview_playback()
                return

        self._playback_timer = self.after(100, self._tick_playback)

    def _on_player_pts(self, pts: float, generation: int = None):
        """Media clock -> timeline position -> playhead. Callbacks from dead sessions are dropped."""
        if generation is not None and generation != self.playback_generation:
            return
        if not self.is_playing:
            return
        self.last_pts = pts
        pos = self._position_from_pts(pts)
        self.seek_seconds = pos
        self._set_slider_position(pos)
        self._update_time_labels()

    def _seek_player_to(self, pos: float):
        """Move the playhead of the RUNNING session - no process restart, no audio gap."""
        if not self.player:
            return
        if self.play_duration_limit is not None:
            self.clip_stop_at = pos + self.play_duration_limit
        target_ms = int(pos * 1000) - int(self.pts_offset * 1000)
        self.player.set_time_ms(max(0, target_ms))

    def _toggle_pause(self) -> bool:
        if not self.player or not self.is_playing:
            return False
        self.player.toggle_pause()
        # Flip optimistically for instant button feedback; _tick_playback re-syncs
        # from the real libVLC state (set_pause is asynchronous).
        self.is_paused = not self.is_paused
        self._refresh_play_buttons()
        return True

    def _refresh_play_buttons(self):
        dur = self._get_preview_duration_seconds()
        paused = self.is_paused
        src = self.playing_source
        self.btn_play_orig_clip.configure(
            text="▶ Resume" if (src == "orig_clip" and paused) else
                 ("⏸ Pause" if src == "orig_clip" else "▶ Play Org"))
        self.btn_play_mod_clip.configure(
            text="▶ Resume" if (src == "mod_clip" and paused) else
                 ("⏸ Pause" if src == "mod_clip" else f"⚡ Play {dur}s Mod"))
        if "btn_play_bg" in self.__dict__ and self.btn_play_bg is not None:
            self.btn_play_bg.configure(
                text="▶ Resume" if (src == "bg_solo" and paused) else
                     ("⏸ Pause" if src == "bg_solo" else "🎧 Play BG Solo"))

    def _on_playback_ended(self):
        """Natural end of media (EndReached / stopped). Invalidate the session."""
        self.playback_generation += 1
        self.is_playing = False
        self.is_paused = False
        self.playing_source = "idle"
        self.clip_stop_at = None
        if self._playback_timer:
            self.after_cancel(self._playback_timer)
            self._playback_timer = None
        self._refresh_play_buttons()
        self._update_time_labels()

    def _stop_preview_playback(self):
        """Stop the session. Clips snap the playhead back to the marker."""
        if self.player:
            self.player.stop()
        self.playback_generation += 1
        snap_back = self.playing_source in ("orig_clip", "mod_clip", "bg_solo")
        self.is_playing = False
        self.is_paused = False
        self.playing_source = "idle"
        self.clip_stop_at = None
        if self._playback_timer:
            self.after_cancel(self._playback_timer)
            self._playback_timer = None
        if snap_back:
            self.seek_seconds = self.marker_time
            self._set_slider_position(self.marker_time)
        self._refresh_play_buttons()
        self._update_time_labels()
        self._update_thumbnail_debounced()

    # ---------------- Playback Modes ----------------
    def _toggle_play_orig_clip(self):
        """Same one-click behavior as Play Mod: play from the marker, second press
        STOPS (snaps back to the marker), third press plays from the marker again."""
        if not self.active_file:
            return
        if self.is_playing and self.playing_source == "orig_clip":
            self._stop_preview_playback()
            return
        if self.is_playing:
            self._stop_preview_playback()

        self.seek_seconds = self.marker_time
        self._set_slider_position(self.marker_time)
        self._update_time_labels()
        self._log(f"[Player] Original from marker {self._format_time(self.marker_time)} (until Stop)...")
        self._start_playback(self.active_file, "orig_clip", self.marker_time)

    def _ensure_preview_stems(self, active_file: Path, marker_time: float, dur: int, dc: bool, stems_key: tuple):
        """Extract preview segment, run optional Pre-MDX De-Click, and separate stems if cache is stale."""
        needs_stems = (
            self.cached_stems_key != stems_key
            or not self.preview_cut_video.exists()
            or not self.preview_vocal_wav
            or not Path(self.preview_vocal_wav).exists()
            or not self.preview_inst_wav
            or not Path(self.preview_inst_wav).exists()
        )
        if not needs_stems:
            return

        cut_time = f"{marker_time:.3f}"
        self._log(f"\n[Preview] Extracting {dur}s clip at marker {self._format_time(marker_time)} ({cut_time}s)...")
        self.processor.extract_preview_segment(
            active_file,
            cut_time,
            dur,
            self.preview_cut_video,
            self.preview_cut_wav,
        )

        sep_input = self.preview_cut_wav
        if dc:
            self._log("[Preview] Applying Pre-MDX De-Click (AR-24 Safe)...")
            sep_input, n_ev, rep_ms = self.processor.apply_declick_ar24_wav(
                self.preview_cut_wav,
                self.preview_declick_wav,
            )
            self._log(f"[Preview] Pre-MDX De-Click repaired {n_ev} click(s) ({rep_ms:.1f} ms).")

        self._log(f"[Preview] AI separating stems ({self.engine.active_provider})...")
        vocal_path, inst_path = self.engine.separate_audio(
            sep_input,
            output_dir=str(TEMP_DIR),
        )
        self.preview_vocal_wav = Path(vocal_path)
        self.preview_inst_wav = Path(inst_path)
        self.cached_stems_key = stems_key

    def _begin_preview_render(self, target: str):
        self._preview_rendering = True
        self._stop_preview_playback()
        self.btn_play_mod_clip.configure(
            state="disabled",
            text="⚡ Rendering..." if target == "mod" else self.btn_play_mod_clip.cget("text"),
        )
        if "btn_play_bg" in self.__dict__ and self.btn_play_bg is not None:
            self.btn_play_bg.configure(
                state="disabled",
                text="🎧 Rendering..." if target == "bg" else self.btn_play_bg.cget("text"),
            )

    def _finish_preview_render(self, on_ready=None):
        self._preview_rendering = False
        self.btn_play_mod_clip.configure(state="normal")
        if "btn_play_bg" in self.__dict__ and self.btn_play_bg is not None:
            self.btn_play_bg.configure(state="normal")
        if on_ready is not None:
            on_ready()
        else:
            self._refresh_play_buttons()

    def _toggle_play_mod_clip(self):
        if self.active_file is None:
            messagebox.showwarning("Preview", "Please select a file from the queue first.")
            return

        if getattr(self, "is_running", False):
            messagebox.showwarning(
                "Processing Active",
                "Cannot render preview while batch processing is running. Stop processing first.",
            )
            return

        if getattr(self, "_preview_rendering", False):
            return

        if self.is_playing and self.playing_source == "mod_clip":
            # Stopping clip: pause and snap back to marker!
            self._stop_preview_playback()
            return

        if not self.engine or not self.processor:
            messagebox.showerror("Please Wait", "AI engine is still initializing. Please wait a moment.")
            return

        # Snapshot all UI state on the main thread before spawning worker
        active_file = self.active_file
        marker_time = float(self.marker_time)
        dur = self._get_preview_duration_seconds()
        dc = bool(self.declick.get())
        dh = bool(self.dehum.get())
        bg_vol = float(self.bg_vol.get())
        lufs = float(self.lufs.get())
        compressor = self.compressor.get()
        denoise_level = self.denoise_level.get()
        soft_expander = bool(self.soft_expander.get())
        bg_flt = self.background_filter.get()
        mix_mode = self.mix_mode.get()
        audio_codec = AUDIO_CODECS[self.audio_codec][0]
        audio_bitrate = self.audio_bitrate
        sample_rate = int(self.audio_sample_rate)

        marker_key = round(marker_time, 3)
        stems_key = (str(active_file), marker_key, dur, dc)
        full_key = (
            str(active_file), marker_key, dur,
            round(bg_vol, 2), round(lufs, 1), compressor,
            dh, dc, denoise_level, soft_expander, bg_flt, mix_mode,
            audio_codec, audio_bitrate, sample_rate,
        )

        # 1. Fast Cache Hit: Already rendered with these exact settings and marker
        if self.cached_mod_key == full_key and self.preview_remuxed_video.exists():
            self._stop_preview_playback()
            self._play_ready_mod_clip(dur)
            return

        # 2. Cache Miss: Auto-Render at marker time and Play!
        self._begin_preview_render("mod")

        def render_worker():
            try:
                self._ensure_preview_stems(active_file, marker_time, dur, dc, stems_key)

                if not getattr(self, "is_running", False) and hasattr(self.processor, "reset_cancel"):
                    self.processor.reset_cancel()
                self._log(
                    f"[Preview] Mixing (BG: {int(bg_vol*100)}%, LUFS: {lufs:.1f}, "
                    f"Mix: {mix_mode}, DeHum: {'ON' if dh else 'OFF'}, DeClick: {'ON' if dc else 'OFF'}, "
                    f"SoftExp: {'ON' if soft_expander else 'OFF'}, DeNoise: {denoise_level}, BG Clean: {bg_flt})..."
                )
                self.processor.mix_and_process(
                    video_file=self.preview_cut_video,
                    vocal_wav=self.preview_vocal_wav,
                    instrumental_wav=self.preview_inst_wav,
                    output_file=self.preview_remuxed_video,
                    vocal_params=compressor,
                    background_volume=bg_vol,
                    target_lufs=lufs,
                    keep_original_audio=False,
                    audio_codec=audio_codec,
                    audio_bitrate=audio_bitrate,
                    sample_rate=sample_rate,
                    dehum=dh,
                    denoise=denoise_level,
                    soft_expander=soft_expander,
                    background_filter=bg_flt,
                    mix_mode=mix_mode,
                )
                self.cached_mod_key = full_key
                self._dispatch_ui(lambda: self._finish_preview_render(lambda: self._play_ready_mod_clip(dur)))
            except Exception as e:
                self._log(f"[Preview] Error: {e}")
                self._dispatch_ui(lambda: self._finish_preview_render(None))

        threading.Thread(target=render_worker, daemon=True).start()

    def _play_ready_mod_clip(self, dur: int):
        self.btn_play_mod_clip.configure(state="normal")
        self.seek_seconds = self.marker_time
        self._set_slider_position(self.marker_time)
        self._update_time_labels()
        self._log(f"[Player] Playing {dur}s reconstructed sample from marker {self._format_time(self.marker_time)}...")
        self._start_playback(self.preview_remuxed_video, "mod_clip", self.marker_time, clip_dur=dur)

    def _toggle_play_bg_solo(self):
        """Preview the isolated background stem with current background filter and loudness boost."""
        if not self.active_file:
            messagebox.showwarning("Preview", "Please select a file from the queue first.")
            return

        if getattr(self, "is_running", False):
            messagebox.showwarning(
                "Processing Active",
                "Cannot render preview while batch processing is running. Stop processing first.",
            )
            return

        if getattr(self, "_preview_rendering", False):
            return

        if self.is_playing and self.playing_source == "bg_solo":
            self._stop_preview_playback()
            return

        if not self.engine or not self.processor:
            messagebox.showerror("Please Wait", "AI engine is still initializing. Please wait a moment.")
            return

        # Snapshot all UI state on the main thread before spawning worker
        active_file = self.active_file
        marker_time = float(self.marker_time)
        dur = self._get_preview_duration_seconds()
        dc = bool(self.declick.get())
        bg_flt = self.background_filter.get()
        dh = bool(self.dehum.get())
        sample_rate = int(getattr(self, "audio_sample_rate", 48000))

        marker_key = round(marker_time, 3)
        stems_key = (str(active_file), marker_key, dur, dc)
        bg_cache_key = (str(active_file), marker_key, dur, bg_flt, dh, dc)

        bg_preview_video = TEMP_DIR / "preview_bg_solo.mp4"

        # Check if already rendered
        if getattr(self, "cached_bg_key", None) == bg_cache_key and bg_preview_video.exists():
            self._stop_preview_playback()
            self._play_ready_bg_clip(bg_preview_video, dur)
            return

        self._begin_preview_render("bg")

        def bg_render_worker():
            try:
                self._ensure_preview_stems(active_file, marker_time, dur, dc, stems_key)

                # 2. Compute fixed reference monitor gain from raw instrumental stem so all
                # Background Clean modes can be A/B audited at identical gain (no -70 LUFS cliff).
                ref_gain_db = self.processor.compute_bg_solo_gain_db(self.preview_inst_wav)
                self._log(
                    f"[Preview BG] Rendering Background Solo ({bg_flt}, DeHum: {'ON' if dh else 'OFF'}, "
                    f"DeClick: {'ON' if dc else 'OFF'}, Ref Gain: {ref_gain_db:+.1f} dB)..."
                )
                bg_mode = (bg_flt or "Off").strip()
                is_stft_bg = self.processor.is_stft_background_filter(bg_mode)
                temp_stft_bg = None
                monitor_filters = [
                    f"volume={ref_gain_db:.2f}dB",
                    "alimiter=limit=-1.5dB:attack=5:release=50",
                ]

                if is_stft_bg:
                    temp_stft_bg = TEMP_DIR / "preview_bg_stft_temp.wav"
                    self.processor.process_background_stft(
                        input_wav=self.preview_inst_wav,
                        output_wav=temp_stft_bg,
                        mode=bg_mode,
                        apply_dehum=dh,
                        float_output=True,
                    )
                    bg_input_wav = temp_stft_bg
                    bg_filters = monitor_filters
                else:
                    bg_input_wav = self.preview_inst_wav
                    bg_filters = self.processor._background_filter_chain(bg_flt, dehum=dh) + monitor_filters
                filter_complex = f"[1:a]{','.join(bg_filters)}[out_bg]"

                import subprocess
                cmd = [
                    self.processor.ffmpeg_bin, "-y",
                    "-i", str(self.preview_cut_video),
                    "-i", str(bg_input_wav),
                    "-filter_complex", filter_complex,
                    "-map", "0:v?",
                    "-map", "[out_bg]",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-ar", str(sample_rate),
                    str(bg_preview_video),
                ]
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                finally:
                    if temp_stft_bg and temp_stft_bg.exists():
                        try:
                            temp_stft_bg.unlink()
                        except Exception:
                            pass
                self.cached_bg_key = bg_cache_key
                self._dispatch_ui(lambda: self._finish_preview_render(lambda: self._play_ready_bg_clip(bg_preview_video, dur)))
            except Exception as exc:
                self._log(f"[Preview BG] Error: {exc}")
                self._dispatch_ui(lambda: self._finish_preview_render(None))

        threading.Thread(target=bg_render_worker, daemon=True).start()

    def _play_ready_bg_clip(self, bg_video_path, dur: int):
        self.btn_play_bg.configure(state="normal")
        self.seek_seconds = self.marker_time
        self._set_slider_position(self.marker_time)
        self._update_time_labels()
        self._log(f"[Player] Playing {dur}s Background Solo ({self.background_filter.get()})...")
        self._start_playback(bg_video_path, "bg_solo", self.marker_time, clip_dur=dur)

    # ---------------- Floating Video Window ----------------
    def _toggle_video_float(self):
        """Undock ONLY the picture into a separate topmost window.
        Scrubber, play buttons, queue, sliders and log all stay in the main GUI."""
        self._set_video_float(self.video_window is None)

    def _set_video_float(self, on: bool):
        if on == (self.video_window is not None):
            return

        if on:
            name = self.active_file.name if self.active_file else "Video"
            self.video_window = ctk.CTkToplevel(self)
            self.video_window.title(f"DialogFix - {name}")
            # Reopens exactly where it was last closed; drag its edges to change the size.
            self.video_window.geometry(self._float_geometry or "{}x{}".format(*self.VIDEO_SIZE))
            self.video_window.attributes("-topmost", True)
            self.video_window.protocol("WM_DELETE_WINDOW", self._close_video_float)
            self.video_window.bind("<space>", self._on_spacebar)

            # Tkinter cannot reparent widgets, so the float window owns its own surface frame.
            self.frame_video_float = ctk.CTkFrame(self.video_window, fg_color="#000000")
            self.frame_video_float.pack(fill="both", expand=True)
            self.lbl_thumb_float = ctk.CTkLabel(
                self.frame_video_float,
                text="Floating video",
                font=ctk.CTkFont(size=12),
                text_color="gray",
            )
            self.lbl_thumb_float.place(relx=0.5, rely=0.5, anchor="center")
            for widget in (self.frame_video_float, self.lbl_thumb_float):
                widget.bind("<Button-1>", lambda e: self._on_click_preview())

            # The docked surface must not keep rendering while the float window owns the output.
            self.frame_video_container.grid_remove()
            self.video_window.update_idletasks()
        else:
            self._float_geometry = self._capture_float_geometry() or self._float_geometry
            self.video_window.destroy()
            self.video_window = None
            self.frame_video_float = None
            self.lbl_thumb_float = None
            self.frame_video_container.grid(**self._video_grid_kwargs)

        self.btn_video_float.configure(text="📥 Dock Video" if on else "🪟 Float Video")
        self._restart_session_on_new_surface()
        self._save_config_soon()
        self._log(f"[Player] Video {'undocked - topmost window' if on else 'docked back into the GUI'}.")

    def _close_video_float(self):
        """Closing the floating window docks the picture back and remembers where it was."""
        self._set_video_float(False)
        self._save_config()

    def _restart_session_on_new_surface(self):
        """libVLC binds its output window at play() time, so the session is reopened against the
        new surface; both clip types restart from the marker."""
        if not self.is_playing or not self.playback_media:
            return
        src = self.playing_source
        media = self.playback_media
        self._stop_preview_playback()
        if src == "orig_clip":
            self._start_playback(media, src, self.marker_time)
        else:
            dur = self._get_preview_duration_seconds()
            self._start_playback(media, src, self.marker_time, clip_dur=dur)

    # ---------------- Scrubber ----------------
    def _on_scrub_press(self, event=None):
        self._user_scrubbing = True

    def _on_slider_scrub(self, val):
        """User scrubbing only: CTkSlider.set() never fires the command, and programmatic
        playhead updates are additionally gated by _suppress_scrub."""
        if self._suppress_scrub:
            return
        if self.is_playing and not self._user_scrubbing:
            return

        pos = float(val)
        self.seek_seconds = pos
        # Invalidate caches only if marker position significantly changed
        if abs(pos - self.marker_time) > 0.05:
            self.cached_mod_key = None
            self.cached_bg_key = None
        # Always update the reference marker when user interacts with the slider
        self.marker_time = pos
        self._update_time_labels()

        if self.is_playing:
            if self.playing_source in ("mod_clip", "bg_solo"):
                # Rendered clip media cannot follow the film timeline - stop at the new marker.
                self._stop_preview_playback()
            else:
                # Live seek inside the running session (no restart).
                self._seek_player_to(pos)
        else:
            if self._thumb_timer:
                self.after_cancel(self._thumb_timer)
            self._thumb_timer = self.after(150, self._update_thumbnail_debounced)

    def _seek_relative(self, delta_seconds: float):
        if self.video_duration <= 0:
            return
        new_time = max(0.0, min(self.video_duration, self.seek_seconds + delta_seconds))
        self._user_scrubbing = True
        try:
            self._set_slider_position(new_time)
            self._on_slider_scrub(new_time)
        finally:
            self._user_scrubbing = False

    # ---------------- Thumbnails ----------------
    def _update_thumbnail_debounced(self):
        if not self.active_file or not self.processor:
            return

        target_file = self.active_file
        target_sec = self.seek_seconds

        def worker():
            try:
                self.processor.extract_thumbnail_frame(
                    target_file,
                    target_sec,
                    self.preview_thumb_png,
                    width=self.VIDEO_SIZE[0]
                )
                self._dispatch_ui(lambda tf=target_file: self._render_thumbnail() if self.active_file == tf else None)
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _render_thumbnail(self):
        if self.preview_thumb_png.exists():
            try:
                self.thumb_photo = tk.PhotoImage(file=str(self.preview_thumb_png))
                for lbl in (self.lbl_thumb, self.lbl_thumb_float):
                    if lbl is not None:
                        lbl.configure(image=self.thumb_photo, text="")
            except Exception:
                pass

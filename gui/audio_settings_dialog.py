"""Output audio format dialog: codec, sample rate, bitrate.

A pure component that builds its own Toplevel window. It reads and writes
the audio format state on the owner window (``audio_codec``,
``audio_sample_rate``, ``audio_bitrate``) and relies on the owner for
``_save_config()``, ``_log()`` and ``_valid_geometry()``.
"""
import tkinter as tk

import customtkinter as ctk

from .constants import AUDIO_CODECS, AUDIO_SAMPLE_RATES


def open_audio_settings_dialog(owner):
    """Open (or refocus) the audio settings window on ``owner``."""
    win = owner.audio_settings_win
    if win is not None and win.winfo_exists():
        win.lift()
        win.focus()
        return

    win = ctk.CTkToplevel(owner)
    win.title("Audio Settings")
    win.resizable(False, False)
    win.transient(owner)
    if owner._audio_settings_geometry:
        win.geometry(owner._audio_settings_geometry)
    else:
        win.update_idletasks()
        x = owner.winfo_rootx() + (owner.winfo_width() - 340) // 2
        y = owner.winfo_rooty() + 120
        win.geometry(f"340x300+{max(0, x)}+{max(0, y)}")

    codec_var = tk.StringVar(value=owner.audio_codec)
    rate_var = tk.StringVar(value=str(owner.audio_sample_rate))
    br_var = tk.StringVar(value=owner.audio_bitrate)

    body = ctk.CTkFrame(win)
    body.pack(fill="both", expand=True, padx=16, pady=16)
    ctk.CTkLabel(body, text="Output Audio Format",
                 font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w")
    ctk.CTkLabel(body, text="Applies to preview (Play Mod) and final export.",
                 font=ctk.CTkFont(size=11), text_color="gray").pack(anchor="w")

    ctk.CTkLabel(body, text="Codec:").pack(anchor="w", pady=(12, 2))
    codec_menu = ctk.CTkOptionMenu(body, values=list(AUDIO_CODECS), variable=codec_var)
    codec_menu.pack(fill="x")

    ctk.CTkLabel(body, text="Sample Rate (Hz):").pack(anchor="w", pady=(12, 2))
    rate_menu = ctk.CTkOptionMenu(body, values=AUDIO_SAMPLE_RATES, variable=rate_var)
    rate_menu.pack(fill="x")

    ctk.CTkLabel(body, text="Bitrate:").pack(anchor="w", pady=(12, 2))
    br_menu = ctk.CTkOptionMenu(
        body, values=list(AUDIO_CODECS[owner.audio_codec][1]), variable=br_var)
    br_menu.pack(fill="x")

    def on_codec_change(choice):
        # Bitrate list depends on the codec; reset to its default.
        _, brs, default_br = AUDIO_CODECS[choice]
        br_menu.configure(values=brs)
        br_var.set(default_br)

    codec_menu.configure(command=on_codec_change)

    def save():
        codec = codec_var.get() if codec_var.get() in AUDIO_CODECS else "AAC"
        _, brs, default_br = AUDIO_CODECS[codec]
        rate = int(rate_var.get()) if rate_var.get() in AUDIO_SAMPLE_RATES else 48000
        bitrate = br_var.get() if br_var.get() in brs else default_br
        owner.audio_codec = codec
        owner.audio_sample_rate = rate
        owner.audio_bitrate = bitrate
        owner.cached_mod_key = None
        owner.cached_bg_key = None
        owner._audio_settings_geometry = owner._valid_geometry(win.geometry()) or owner._audio_settings_geometry
        owner._save_config()
        owner._log(f"[Audio] Output format: {codec} {bitrate} @ {rate} Hz")
        win.destroy()

    btns = ctk.CTkFrame(body, fg_color="transparent")
    btns.pack(fill="x", pady=(16, 0))
    ctk.CTkButton(btns, text="Save", width=100, command=save).pack(side="right")
    ctk.CTkButton(btns, text="Cancel", width=100, fg_color="#343a40",
                  hover_color="#495057", command=win.destroy).pack(side="right", padx=(0, 8))

    win.protocol("WM_DELETE_WINDOW", win.destroy)
    owner.audio_settings_win = win

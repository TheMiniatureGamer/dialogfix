"""Integration smoke test: drive the real GUI (no AI engine) and check playback behaviour."""
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import app_gui

ctk = app_gui.ctk  # for widget type checks below
# Silence GUI logging: worker threads write to a Tk textbox that is not in mainloop here.
app_gui.PolishMovieAudioRepairGUI._log = lambda self, text: None
from core.audio_processor import AudioProcessor
from core.vlc_player import VlcPlayer

app = app_gui.PolishMovieAudioRepairGUI()
app.processor = AudioProcessor()
app.player = VlcPlayer()
print("player:", app.player.available, app.player.reason)

media = BASE / "temp_audio" / "preview_cut.mp4"
mod = BASE / "temp_audio" / "preview_reconstructed.mp4"
app.active_file = media
app.video_duration = 15.04
app.slider_seek.configure(from_=0.0, to=15.04)
app.marker_time = 5.0
app.seek_seconds = 5.0
app.preview_duration_var.set("5s")


def pump(ms):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.update()
        time.sleep(0.02)


def user_scrub(pos):
    app._user_scrubbing = True
    try:
        app._set_slider_position(pos)
        app._on_slider_scrub(pos)
    finally:
        app._user_scrubbing = False


print("=== A orig from marker 5.0 (plays until Stop, no 15s limit)")
app._toggle_play_orig_clip()
pump(1500)
print("  pos=%.2f playing=%s paused=%s src=%s stop_at=%s" % (app.seek_seconds, app.is_playing, app.is_paused, app.playing_source, app.clip_stop_at))

print("=== B user scrub to 10.0 (live seek, no restart)")
gen_before = app.playback_generation
user_scrub(10.0)
pump(900)
print("  pos=%.2f gen %d->%d player_clock=%s" % (app.seek_seconds, gen_before, app.playback_generation, app.player.time_ms()))

print("=== C programmatic echo must be ignored (marker stays)")
marker_before = app.marker_time
app._on_player_pts(1.234, generation=app.playback_generation)
print("  marker %.2f -> %.2f (must be equal), pos=%.3f" % (marker_before, app.marker_time, app.seek_seconds))

print("=== D stale generation dropped")
stale = app.playback_generation + 7
pos_before = app.seek_seconds
app._on_player_pts(99.0, generation=stale)
print("  pos %.2f -> %.2f (must be equal)" % (pos_before, app.seek_seconds))

print("=== E pause freezes the playhead")
app._toggle_pause()
pump(400); a = app.seek_seconds
pump(700); b = app.seek_seconds
print("  frozen %.2f -> %.2f paused=%s btn=%s" % (a, b, app.is_paused, app.btn_play_orig_clip.cget("text")))
app._toggle_pause()
pump(700)
print("  resumed pos=%.2f btn=%s" % (app.seek_seconds, app.btn_play_orig_clip.cget("text")))

print("=== F undock to a floating window (session re-attaches, position kept)")
pos_before = app.seek_seconds
app._toggle_video_float()
pump(900)
print("  float=%s topmost=%s docked_mapped=%s pos %.2f->%.2f clock=%s src=%s" % (
    app.video_window is not None,
    app.video_window.attributes("-topmost") if app.video_window else "-",
    app.frame_video_container.winfo_manager() in ("grid", "pack", "place"),
    pos_before, app.seek_seconds, app.player.time_ms(), app.playing_source))

print("=== G floating window remembers where it was closed")
app.video_window.geometry("500x280+180+140")
pump(300)
app._close_video_float()
pump(900)
cfg_geo = json.loads((BASE / "config.json").read_text(encoding="utf-8")).get("float_geometry")
app._toggle_video_float()
pump(400)
print("  closed at 500x280+180+140 -> reopened %s, config=%s" % (app.video_window.geometry(), cfg_geo))
app._toggle_video_float()
pump(700)
print("  docked back: float=%s docked_mapped=%s" % (
    app.video_window is not None,
    app.frame_video_container.winfo_manager() in ("grid", "pack", "place")))

print("=== H stop -> snaps back to marker")
app._stop_preview_playback()
print("  pos=%.2f marker=%.2f state=%s (expect pos==marker)" % (app.seek_seconds, app.marker_time, app.player.state()))

print("=== I quick seek from 10.0: -5, +1, +5, -1 (marker follows)")
app.seek_seconds = 10.0; app.marker_time = 10.0
app._seek_relative(-5); pump(200)
print("  -5s -> pos=%.2f marker=%.2f (expect 5.0/5.0)" % (app.seek_seconds, app.marker_time))
app._seek_relative(1); pump(200)
print("  +1s -> pos=%.2f (expect 6.0)" % app.seek_seconds)
app._seek_relative(5); pump(200)
print("  +5s -> pos=%.2f (expect 11.0)" % app.seek_seconds)
app._seek_relative(-1); pump(200)
print("  -1s -> pos=%.2f (expect 10.0)" % app.seek_seconds)
app._seek_relative(-999); pump(200)
print("  clamp -> pos=%.2f (expect 0.0)" % app.seek_seconds)
app.seek_seconds = 10.0; app.marker_time = 10.0

print("=== J quick seek while playing -> live seek, no restart")
app._toggle_play_orig_clip()
pump(1200)
gen_before = app.playback_generation
app._seek_relative(5)
pump(900)
print("  gen %d->%d pos=%.2f marker=%.2f state=%s" % (
    gen_before, app.playback_generation, app.seek_seconds, app.marker_time, app.player.state()))
app._stop_preview_playback()

print("=== K mod_clip media (clock 0..5 maps to marker+clock)")
app.marker_time = 5.0
app.preview_remuxed_video = mod
app._play_ready_mod_clip(5)
pump(1400)
print("  pos=%.2f (expect ~6.4) src=%s" % (app.seek_seconds, app.playing_source))
pump(4200)
print("  clip end pos=%.2f playing=%s" % (app.seek_seconds, app.is_playing))

print("=== L audio settings window (open, switch codec, save)")
app._open_audio_settings()
pump(300)
win = app.audio_settings_win
print("  window open:", win is not None and win.winfo_exists())
body = win.winfo_children()[0]
# direct children of body: labels + 3 option menus (codec, rate, bitrate) + button frame
menus = [w for w in body.winfo_children() if isinstance(w, ctk.CTkOptionMenu)]
menus[0].set("AC-3")   # fires command -> bitrate resets to its default 512k
menus[1].set("44100")
menus[2].set("640k")
pump(200)
btn_frame = body.winfo_children()[-1]
save_btn = [w for w in btn_frame.winfo_children() if isinstance(w, ctk.CTkButton)][0]
save_btn.invoke()
pump(300)
print("  saved: codec=%s rate=%s br=%s" % (app.audio_codec, app.audio_sample_rate, app.audio_bitrate))
print("  window closed:", not win.winfo_exists())
cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
print("  config:", {k: cfg[k] for k in ("audio_codec", "audio_sample_rate", "audio_bitrate")})
# restore defaults for the rest of the test run
app.audio_codec, app.audio_sample_rate, app.audio_bitrate = "AAC", 48000, "192k"

print("=== M config persistence")
app._stop_preview_playback()
app.bg_vol.set(0.33)
app._save_config()
cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
print("  saved:", json.dumps(cfg, ensure_ascii=False))

app.destroy()
print("OK")

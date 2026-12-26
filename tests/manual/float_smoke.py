"""Smoke test for the floating video window: picture moves to a topmost Toplevel,
all controls stay in the main GUI, playback re-attaches."""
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
app.preview_duration_var.set("30s")  # long clip so the session survives the whole test

MAIN_WIDGETS = [
    "txt_log", "slider_seek", "frame_video_container",
    "btn_play_orig_clip", "btn_play_mod_clip", "btn_stop_prev",
    "btn_run", "btn_stop", "btn_audio_settings", "btn_video_float",
]


def pump(ms):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.update()
        time.sleep(0.02)


def mapped(w):
    return w.winfo_manager() in ("grid", "pack", "place")


def main_gui_intact(tag):
    missing = [n for n in MAIN_WIDGETS if getattr(app, n, None) is None or not mapped(getattr(app, n))]
    print("  %-16s main-GUI widgets mapped, missing=%s" % (tag, missing or "none"))


def state(tag):
    print("  %-16s float_win=%s topmost=%s docked_mapped=%s float_frame_mapped=%s "
          "playing=%s src=%s pos=%.2f clock=%s btn=%s" % (
              tag, app.video_window is not None,
              app.video_window.attributes("-topmost") if app.video_window else "-",
              mapped(app.frame_video_container),
              mapped(app.frame_video_float) if app.frame_video_float else "-",
              app.is_playing, app.playing_source, app.seek_seconds,
              app.player.time_ms(), app.btn_video_float.cget("text")))


print("=== 0 docked baseline")
pump(400)
state("docked")
main_gui_intact("docked")

print("=== 1 orig clip playback, docked")
app._toggle_play_orig_clip()
pump(1500)
state("play docked")

print("=== 2 undock while playing (session re-attaches, position kept)")
gen_before = app.playback_generation
pos_before = app.seek_seconds
app._toggle_video_float()
pump(1500)
print("  generation %d -> %d, pos %.2f -> %.2f" % (gen_before, app.playback_generation, pos_before, app.seek_seconds))
state("floating")
main_gui_intact("floating")
print("  float window title:", app.video_window.title())
print("  float window geometry:", app.video_window.geometry())

print("=== 3 playback continues in the floating window")
c1 = app.player.time_ms(); pump(1200); c2 = app.player.time_ms()
print("  clock %s -> %s (must advance), state=%s" % (c1, c2, app.player.state()))

print("=== 4 resizing the floating window keeps the session alive")
geo_before = app.video_window.geometry()
app.video_window.geometry("560x315+200+160"); pump(700)
print("  geo %s -> %s, clock=%s state=%s surface=%dx%d" % (
    geo_before, app.video_window.geometry(), app.player.time_ms(), app.player.state(),
    app.frame_video_float.winfo_width(), app.frame_video_float.winfo_height()))

print("=== 5 scrub in main GUI while floating (live seek, no restart)")
gen_before = app.playback_generation
app._user_scrubbing = True
try:
    app._set_slider_position(10.0)
    app._on_slider_scrub(10.0)
finally:
    app._user_scrubbing = False
pump(900)
print("  gen %d->%d pos=%.2f clock=%s" % (gen_before, app.playback_generation, app.seek_seconds, app.player.time_ms()))

print("=== 6 closing the float window remembers size AND position")
app.video_window.geometry("560x315+200+160"); pump(300)
app._close_video_float(); pump(800)
saved = json.loads((BASE / "config.json").read_text(encoding="utf-8")).get("float_geometry")
print("  saved in config=%s docked_mapped=%s playing=%s" % (
    saved, mapped(app.frame_video_container), app.is_playing))
app._toggle_video_float(); pump(500)
print("  reopened geometry=%s (must match saved)" % app.video_window.geometry())

print("=== 7 thumbnail lands on the floating label")
app._update_thumbnail_debounced(); pump(1500)
print("  float label has image:", app.lbl_thumb_float.cget("image") != "",
      " docked label has image:", app.lbl_thumb.cget("image") != "")

print("=== 8 dock back via the button")
app._toggle_video_float()
pump(1500)
state("docked again")
main_gui_intact("docked again")
print("  toplevel destroyed:", app.video_window is None, " playing=%s" % app.is_playing)

print("=== 9 quick seek while floating (live seek, marker follows)")
app._stop_preview_playback()
app.seek_seconds = 5.0; app.marker_time = 5.0
app._toggle_video_float(); pump(300)
app._seek_relative(1); pump(400)
app._seek_relative(5); pump(400)
print("  5.0 +1 +5 -> pos=%.2f marker=%.2f (expect 11.0/11.0)" % (app.seek_seconds, app.marker_time))
app._seek_relative(-5); pump(400)
print("  -5 -> pos=%.2f (expect 6.0)" % app.seek_seconds)
app._stop_preview_playback()

print("=== 10 closing the float window (X path) docks it back")
app._stop_preview_playback()
print("  before: float=%s" % (app.video_window is not None))
app._close_video_float()   # same path as WM_DELETE_WINDOW
pump(800)
state("after X-equivalent")
main_gui_intact("after X")

print("=== 11 mod clip media in floating window")
app.marker_time = 5.0
app.preview_remuxed_video = mod
app._toggle_video_float(); pump(300)
app._play_ready_mod_clip(5); pump(1400)
print("  src=%s pos=%.2f (expect ~6.4) float_frame_mapped=%s" % (
    app.playing_source, app.seek_seconds, mapped(app.frame_video_float)))
app._stop_preview_playback()

print("=== 12 config untouched by floating")
app._save_config()
cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
print("  keys:", sorted(cfg.keys()))

app._stop_preview_playback()
app.destroy()
print("OK")

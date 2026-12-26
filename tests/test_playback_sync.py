"""
Unit tests for playback synchronization in app_gui (libVLC engine).

Design under test:
  * The libVLC audio clock (player.time_ms()) is the ONLY source of playhead truth.
    There is no wall-clock estimation anywhere in the playhead path.
  * Every media session gets a generation id; callbacks from dead sessions are dropped.
  * pts_offset maps the media clock onto the film timeline:
       orig_clip -> media IS the film -> offset 0 (clock is absolute)
       mod_clip  -> clip starts at 0.0 -> offset = marker_time
  * Only genuine user slider gestures move the marker (CTkSlider.set() does not fire
    the command; programmatic updates are additionally gated by _suppress_scrub).

Run: venv/Scripts/python.exe -m pytest tests/ -v
"""
import json
import sys
import types
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import app_gui as gui_mod
from gui.mixins import settings as settings_mod

PolishMovieAudioRepairGUI = gui_mod.PolishMovieAudioRepairGUI


class FakePlayer:
    """Stands in for core.vlc_player.VlcPlayer."""

    def __init__(self, available=True):
        self.available = available
        self.reason = "fake"
        self.clock_ms = 0
        self.state_name = "playing"
        self._end = False
        self.calls = []
        self._tracks = [(-1, "Wyłącz"), (1, "Track 1"), (2, "Track 2")]
        self._track = 1

    def play(self, media_path, start_ms=None, stop_ms=None, embed_hwnd=None):
        self.calls.append(("play", str(media_path), start_ms, stop_ms, embed_hwnd))
        self.clock_ms = start_ms if start_ms is not None else 0
        self.state_name = "playing"
        self._end = False
        return True

    def stop(self):
        self.calls.append(("stop",))
        self.state_name = "stopped"

    def toggle_pause(self):
        self.calls.append(("toggle_pause",))
        self.state_name = "paused" if self.state_name != "paused" else "playing"

    def set_time_ms(self, ms):
        self.calls.append(("set_time_ms", ms))
        self.clock_ms = ms

    def time_ms(self):
        return self.clock_ms

    def length_ms(self):
        return 3_600_000

    def state(self):
        return self.state_name

    def is_playing(self):
        return self.state_name == "playing"

    def is_paused(self):
        return self.state_name == "paused"

    def end_reached(self):
        return self._end

    def consume_end(self):
        self._end = False

    def last_error(self):
        return None

    def close(self):
        self.calls.append(("close",))


def _btn():
    box = {}

    def configure(**kw):
        box.update(kw)
    return types.SimpleNamespace(configure=configure, box=box)


def make_gui_stub(player=None):
    """The sync-related state + methods of the GUI, without running Tk __init__."""
    g = PolishMovieAudioRepairGUI.__new__(PolishMovieAudioRepairGUI)

    g.video_duration = 3600.0
    g.seek_seconds = 0.0
    g.marker_time = 600.0
    g.is_playing = False
    g.is_paused = False
    g.playing_source = "idle"
    g.play_start_position = 0.0
    g.play_duration_limit = None
    g.clip_stop_at = None
    g.playback_generation = 0
    g.pts_offset = 0.0
    g.last_pts = None
    g._user_scrubbing = False
    g._suppress_scrub = False
    g._thumb_timer = None
    g._playback_timer = None
    g.playback_media = None

    # Reconstructed sample state & smart caching
    g.cached_stems_key = None
    g.cached_mod_key = None
    g.preview_vocal_wav = None
    g.preview_inst_wav = None
    g.preview_thumb_png = Path("preview_thumb.png")
    g.thumb_photo = None

    # Floating video state (None = docked)
    g.video_window = None
    g.frame_video_float = None
    g.lbl_thumb_float = None
    g._float_geometry = None
    g._audio_settings_geometry = None
    g.audio_settings_win = None

    g.player = player if player is not None else FakePlayer()
    g.processor = types.SimpleNamespace(
        extract_thumbnail_frame=lambda *a, **k: None)
    g.active_file = Path("movie.mkv")
    g.preview_remuxed_video = Path("preview_remuxed_video.mp4")
    g._video_grid_kwargs = dict(row=0, column=0)

    # UI plumbing
    g.slider_values = []

    def _slider_set(v):
        g.slider_values.append(v)
    g.slider_seek = types.SimpleNamespace(set=_slider_set, configure=lambda **kw: None,
                                          bind=lambda *a, **k: None)
    g._update_time_labels = lambda: None
    g._update_thumbnail_debounced = lambda: None
    g._log = lambda text: None
    g._save_config_soon = lambda delay_ms=700: None
    g.after = lambda ms, fn, *a: f"id{ms}"
    g.after_cancel = lambda ident: None
    g._get_preview_duration_seconds = lambda: 15
    g.frame_video_container = types.SimpleNamespace(
        configure=lambda **kw: None,
        grid=lambda **kw: None,
        grid_remove=lambda: None,
        update_idletasks=lambda: None,
        winfo_id=lambda: 4242,
    )
    for name in ("btn_play_orig_clip", "btn_play_mod_clip", "btn_play_bg", "btn_video_float"):
        setattr(g, name, _btn())
    return g


def user_scrub(g, pos):
    g._user_scrubbing = True
    try:
        g._set_slider_position(pos)
        g._on_slider_scrub(pos)
    finally:
        g._user_scrubbing = False


# ---------------- Media clock -> timeline position ----------------

def test_orig_clip_clock_is_absolute():
    g = make_gui_stub()
    g.playing_source = "orig_clip"
    g.pts_offset = 0.0
    assert g._position_from_pts(123.5) == 123.5


def test_position_clamped_to_duration():
    g = make_gui_stub()
    assert g._position_from_pts(9999.0) == 3600.0
    assert g._position_from_pts(-5.0) == 0.0


def test_mod_clip_maps_clock_onto_marker_offset():
    """The rendered clip media always starts at 0.0; the film position is marker + clock."""
    g = make_gui_stub()
    g.playing_source = "mod_clip"
    g.pts_offset = 600.0
    assert abs(g._position_from_pts(5.0) - 605.0) < 1e-9


def test_offset_none_falls_back_to_marker():
    g = make_gui_stub()
    g.pts_offset = None
    g.marker_time = 600.0
    assert abs(g._position_from_pts(3.0) - 603.0) < 1e-9


def test_marker_moves_during_playback_do_not_jump_playhead():
    g = make_gui_stub()
    g.pts_offset = 600.0
    g.marker_time = 999.0          # marker moved by an unrelated event
    assert abs(g._position_from_pts(2.0) - 602.0) < 1e-9


# ---------------- Session generation ----------------

def test_stale_generation_pts_dropped():
    g = make_gui_stub()
    g.is_playing = True
    g.playback_generation = 10
    g._on_player_pts(50.0, generation=9)
    assert g.last_pts is None
    assert g.seek_seconds == 0.0


def test_fresh_generation_pts_accepted():
    g = make_gui_stub()
    g.is_playing = True
    g.playback_generation = 10
    g._on_player_pts(50.0, generation=10)
    assert g.last_pts == 50.0
    assert g.seek_seconds == 50.0
    assert g.slider_values[-1] == 50.0


def test_pts_ignored_when_not_playing():
    g = make_gui_stub()
    g.is_playing = False
    g._on_player_pts(50.0, generation=g.playback_generation)
    assert g.last_pts is None


def test_stop_invalidates_generation():
    g = make_gui_stub()
    g.playing_source = "orig_clip"
    g.is_playing = True
    g.seek_seconds = 700.0
    gen_before = g.playback_generation
    g._stop_preview_playback()
    assert g.playback_generation == gen_before + 1
    # stop snaps the playhead back to the marker
    assert g.seek_seconds == g.marker_time
    g.is_playing = True
    g._on_player_pts(1.0, generation=gen_before)
    # stale-generation pts are dropped: playhead stays at the marker
    assert g.last_pts is None
    assert g.seek_seconds == g.marker_time


# ---------------- Starting a session ----------------

def test_start_orig_clip_passes_absolute_window():
    p = FakePlayer()
    g = make_gui_stub(p)
    g.seek_seconds = 100.0
    assert g._start_playback(g.active_file, "orig_clip", 100.0) is True
    assert p.calls[0] == ("play", str(g.active_file), 100000, None, 4242)
    assert g.pts_offset == 0.0
    assert g.clip_stop_at is None
    assert g.is_playing is True and g.is_paused is False
    assert g.playing_source == "orig_clip"


def test_start_orig_clip_with_duration_passes_clip_window():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.active_file, "orig_clip", 600.0, clip_dur=15)
    assert p.calls[0] == ("play", str(g.active_file), 600000, 615000, 4242)
    assert g.pts_offset == 0.0
    assert g.clip_stop_at == 615.0
    assert g.play_duration_limit == 15


def test_start_mod_clip_media_starts_at_zero_with_marker_offset():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.preview_remuxed_video, "mod_clip", 600.0, clip_dur=15)
    assert p.calls[0] == ("play", str(g.preview_remuxed_video), 0, 15000, 4242)
    assert g.pts_offset == 600.0
    assert g.clip_stop_at == 615.0


def test_start_playback_refused_without_vlc():
    p = FakePlayer(available=False)
    g = make_gui_stub(p)
    assert g._start_playback(g.active_file, "orig_clip", 10.0) is False
    assert g.is_playing is False
    assert p.calls == []


def test_each_start_bumps_generation():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 10.0)
    gen1 = g.playback_generation
    g._start_playback(g.active_file, "orig_clip", 20.0)
    assert g.playback_generation == gen1 + 1


# ---------------- The tick: single clock ----------------

def test_tick_uses_player_clock_not_wall_clock():
    """No wall-clock term may exist in the playhead path: a fake clock drives the bar."""
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 0.0)
    g.player.clock_ms = 12340
    g._tick_playback()
    assert abs(g.seek_seconds - 12.34) < 1e-9


def test_tick_is_monotonic_with_clock():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 0.0)
    seen = []
    for ms in (1000, 2100, 3200, 4300):
        g.player.clock_ms = ms
        g._tick_playback()
        seen.append(g.seek_seconds)
    assert seen == sorted(seen)
    assert abs(seen[-1] - 4.3) < 1e-9


def test_tick_freezes_when_paused():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 100.0)
    g.player.clock_ms = 100000
    g._tick_playback()
    first = g.seek_seconds
    g.player.state_name = "paused"
    for _ in range(5):
        g._tick_playback()
    assert g.seek_seconds == first
    assert g.is_paused is True


def test_tick_detects_end_and_invalidates_session():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 600.0, clip_dur=15)
    gen_before = g.playback_generation
    g.player.state_name = "end"
    g._tick_playback()
    assert g.is_playing is False
    assert g.playing_source == "idle"
    assert g.playback_generation == gen_before + 1


def test_tick_detects_end_reached_event():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 0.0)
    g.player._end = True
    g._tick_playback()
    assert g.is_playing is False


def test_tick_stops_at_clip_window_end():
    g = make_gui_stub()
    g.marker_time = 600.0
    g._start_playback(g.active_file, "orig_clip", 600.0, clip_dur=15)
    g.player.clock_ms = 614000
    g._tick_playback()
    assert g.is_playing is True
    g.player.clock_ms = 615100
    g._tick_playback()
    assert g.is_playing is False
    # clips snap the playhead back to the marker
    assert g.seek_seconds == 600.0
    assert ("stop",) in g.player.calls


# ---------------- Seeking ----------------

def test_seek_orig_clip_seeks_running_session_without_restart():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.active_file, "orig_clip", 0.0)
    n_play_calls = sum(1 for c in p.calls if c[0] == "play")
    user_scrub(g, 150.0)
    assert ("set_time_ms", 150000) in p.calls
    assert sum(1 for c in p.calls if c[0] == "play") == n_play_calls  # no restart
    assert g.marker_time == 150.0
    assert g.seek_seconds == 150.0


def test_seek_mod_clip_subtracts_offset():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.preview_remuxed_video, "mod_clip", 600.0, clip_dur=15)
    g._seek_player_to(605.0)
    assert ("set_time_ms", 5000) in p.calls


def test_seek_during_mod_clip_stops_session():
    """The rendered clip media cannot follow the film timeline - stop at the new marker."""
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.preview_remuxed_video, "mod_clip", 600.0, clip_dur=15)
    user_scrub(g, 900.0)
    assert g.is_playing is False
    assert g.marker_time == 900.0
    assert ("stop",) in p.calls


def test_seek_relative_moves_marker_and_player():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.active_file, "orig_clip", 100.0)
    g.seek_seconds = 100.0
    g._seek_relative(-60.0)
    assert g.marker_time == 40.0
    assert ("set_time_ms", 40000) in p.calls


def test_clip_window_follows_live_seek():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 600.0, clip_dur=15)
    g._seek_player_to(700.0)
    assert g.clip_stop_at == 715.0


# ---------------- Scrub guards ----------------

def test_programmatic_echo_ignored_while_playing():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 700.0)
    marker_before = g.marker_time
    g._suppress_scrub = True
    g._on_slider_scrub(10.0)
    g._suppress_scrub = False
    assert g.seek_seconds == 700.0
    assert g.marker_time == marker_before


def test_synthetic_event_without_user_gesture_ignored_while_playing():
    g = make_gui_stub()
    g._start_playback(g.active_file, "orig_clip", 700.0)
    g._user_scrubbing = False
    g._on_slider_scrub(10.0)
    assert g.seek_seconds == 700.0
    assert g.marker_time == 600.0


def test_user_scrub_while_idle_updates_marker():
    g = make_gui_stub()
    g._user_scrubbing = True
    g._on_slider_scrub(42.0)
    assert g.seek_seconds == 42.0
    assert g.marker_time == 42.0


# ---------------- Pause ----------------

def test_toggle_pause_flips_state_and_calls_player():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.active_file, "orig_clip", 0.0)
    g._toggle_pause()
    assert g.is_paused is True
    assert ("toggle_pause",) in p.calls
    assert "Resume" in g.btn_play_orig_clip.box["text"]
    g._toggle_pause()
    assert g.is_paused is False
    assert "Pause" in g.btn_play_orig_clip.box["text"]


def test_play_button_second_press_stops_not_restarts():
    """Play Org: first press plays from the marker, second press STOPS (snaps back)."""
    p = FakePlayer()
    g = make_gui_stub(p)
    g._toggle_play_orig_clip()
    n_play = sum(1 for c in p.calls if c[0] == "play")
    assert g.is_playing is True
    g._toggle_play_orig_clip()
    assert g.is_playing is False
    assert sum(1 for c in p.calls if c[0] == "play") == n_play  # no restart


def test_spacebar_click_toggles_pause():
    g = make_gui_stub()
    g._on_click_preview()
    assert g.is_playing is True
    g._on_click_preview()
    assert g.is_paused is True


# ---------------- Stop semantics ----------------

def test_stop_snaps_clip_back_to_marker():
    g = make_gui_stub()
    g.marker_time = 600.0
    g._start_playback(g.active_file, "orig_clip", 600.0, clip_dur=15)
    g.player.clock_ms = 610000
    g._tick_playback()
    g._stop_preview_playback()
    assert g.seek_seconds == 600.0
    assert g.slider_values[-1] == 600.0


def test_stop_snaps_orig_clip_back_to_marker():
    g = make_gui_stub()
    g.marker_time = 100.0
    g._start_playback(g.active_file, "orig_clip", 100.0)
    g.player.clock_ms = 130000
    g._tick_playback()
    g._stop_preview_playback()
    assert abs(g.seek_seconds - 100.0) < 1e-9
    assert g.is_playing is False


# ---------------- Floating window must not kill audio ----------------

def test_restart_session_on_new_surface_reopens_from_marker():
    """Undocking the picture rebinds the libVLC output; the session restarts from the marker."""
    p = FakePlayer()
    g = make_gui_stub(p)
    g._start_playback(g.active_file, "orig_clip", 600.0)
    n_play = sum(1 for c in p.calls if c[0] == "play")
    g._restart_session_on_new_surface()
    assert sum(1 for c in p.calls if c[0] == "play") == n_play + 1
    assert g.is_playing is True


def test_restart_session_is_noop_when_idle():
    p = FakePlayer()
    g = make_gui_stub(p)
    g._restart_session_on_new_surface()
    assert p.calls == []
    assert g.is_playing is False


# ---------------- Settings persistence ----------------

def _config_stub(g):
    """Attributes _save_config() reads, for a stub window."""
    g._current_geometry_string = lambda: "940x920+120+80"
    g.input_path = types.SimpleNamespace(get=lambda: "e:/movies")
    g.bg_vol = types.SimpleNamespace(get=lambda: 0.33)
    g.lufs = types.SimpleNamespace(get=lambda: -18.0)
    g.compressor = types.SimpleNamespace(get=lambda: "-25:4:0.2:500:8")
    g.keep_original = types.SimpleNamespace(get=lambda: False)
    g.background_filter = types.SimpleNamespace(get=lambda: "Cinema Bandpass")
    g.mix_mode = types.SimpleNamespace(get=lambda: "FLOAT + Gate + Cap (+28 dB)")
    g.dehum = types.SimpleNamespace(get=lambda: True)
    g.declick = types.SimpleNamespace(get=lambda: True)
    g.soft_expander = types.SimpleNamespace(get=lambda: False)
    g.denoise_level = types.SimpleNamespace(get=lambda: "Off")
    g.preview_duration_var = types.SimpleNamespace(get=lambda: "20s")
    g.audio_codec = "AAC"
    g.audio_sample_rate = 48000
    g.audio_bitrate = "192k"
    return g


def test_save_and_load_config_roundtrip(monkeypatch, tmp_path):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_mod, "CONFIG_FILE", cfg_file)

    g = _config_stub(make_gui_stub())
    g._save_config()
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert data["window_geometry"] == "940x920+120+80"
    assert data["bg_vol"] == 0.33
    assert data["lufs"] == -18.0
    assert data["dehum"] is True
    assert data["declick"] is True
    assert data["background_filter"] == "Cinema Bandpass"
    assert data["mix_mode"] == "FLOAT + Gate + Cap (+28 dB)"
    assert data["preview_duration"] == "20s"
    assert data["audio_codec"] == "AAC"

    loaded = g._load_config()
    assert loaded["window_geometry"] == "940x920+120+80"
    assert loaded["lufs"] == -18.0


def test_load_config_tolerates_missing_file(monkeypatch, tmp_path):
    monkeypatch.setattr(settings_mod, "CONFIG_FILE", tmp_path / "does_not_exist.json")
    g = make_gui_stub()
    assert g._load_config() == {}


def test_load_config_tolerates_corrupt_file(monkeypatch, tmp_path):
    bad = tmp_path / "config.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(settings_mod, "CONFIG_FILE", bad)
    g = make_gui_stub()
    assert g._load_config() == {}

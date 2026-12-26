"""Regression tests for GUI/preview/worker state-machine flows and cancellation."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app_gui import PolishMovieAudioRepairGUI  # noqa: E402
from core.audio_processor import AudioProcessor  # noqa: E402
from gui.mixins import preview as preview_mod  # noqa: E402
from gui.mixins import workers as workers_mod  # noqa: E402


def _make_stub_gui(tmp_path: Path):
    sample = tmp_path / "ep1.mp4"
    sample.write_bytes(b"video")

    class _Btn:
        def __init__(self, text=""):
            self.text = text
            self.state = "normal"

        def configure(self, **kw):
            if "text" in kw:
                self.text = kw["text"]
            if "state" in kw:
                self.state = kw["state"]

        def cget(self, key):
            if key == "text":
                return self.text
            return None

    btn_orig = _Btn("▶ Play Org")
    btn_mod = _Btn("⚡ Play 15s Mod")
    btn_bg = _Btn("🎧 Play BG Solo")

    logs = []
    stub = types.SimpleNamespace(
        active_file=sample,
        files_list=[sample],
        marker_time=10.0,
        seek_seconds=10.0,
        video_duration=120.0,
        is_running=False,
        stop_requested=False,
        _preview_rendering=False,
        is_playing=False,
        is_paused=False,
        playing_source="idle",
        playback_generation=0,
        play_duration_limit=None,
        clip_stop_at=None,
        pts_offset=0.0,
        _playback_timer=None,
        _thumb_timer=None,
        _user_scrubbing=False,
        _suppress_scrub=False,
        _suppress_target_trace=False,
        cached_stems_key=("k",),
        cached_mod_key=("mod",),
        cached_bg_key=("bg",),
        preview_duration_var=types.SimpleNamespace(get=lambda: "15s"),
        declick=types.SimpleNamespace(get=lambda: False),
        dehum=types.SimpleNamespace(get=lambda: True),
        bg_vol=types.SimpleNamespace(get=lambda: 0.2),
        lufs=types.SimpleNamespace(get=lambda: -14.7),
        compressor=types.SimpleNamespace(get=lambda: "-25:4:0.2:500:8"),
        denoise_level=types.SimpleNamespace(get=lambda: "Off"),
        soft_expander=types.SimpleNamespace(get=lambda: False),
        background_filter=types.SimpleNamespace(get=lambda: "Off"),
        mix_mode=types.SimpleNamespace(get=lambda: "Off (Standard)"),
        audio_codec="AAC",
        audio_bitrate="192k",
        audio_sample_rate=48000,
        input_path=types.SimpleNamespace(get=lambda: str(tmp_path / "other")),
        preview_cut_video=tmp_path / "cut.mp4",
        preview_remuxed_video=tmp_path / "mod.mp4",
        preview_vocal_wav=tmp_path / "voc.wav",
        preview_inst_wav=tmp_path / "inst.wav",
        btn_play_orig_clip=btn_orig,
        btn_play_mod_clip=btn_mod,
        btn_play_bg=btn_bg,
        lbl_seek_time=_Btn(),
        lbl_marker_info=_Btn(),
        slider_seek=types.SimpleNamespace(set=lambda _v: None),
        player=types.SimpleNamespace(available=False, stop=lambda: None, close=lambda: None),
        processor=object(),
        engine=object(),
        logs=logs,
        _log=logs.append,
        save_soon_calls=[],
    )
    stub._save_config_soon = lambda: stub.save_soon_calls.append(True)
    stub._get_preview_duration_seconds = lambda: preview_mod.PreviewPlayerMixin._get_preview_duration_seconds(stub)
    stub._format_time = lambda s: preview_mod.PreviewPlayerMixin._format_time(stub, s)
    stub._update_time_labels = lambda: preview_mod.PreviewPlayerMixin._update_time_labels(stub)
    stub._set_slider_position = lambda p: preview_mod.PreviewPlayerMixin._set_slider_position(stub, p)
    stub._refresh_play_buttons = lambda: preview_mod.PreviewPlayerMixin._refresh_play_buttons(stub)
    stub._stop_preview_playback = lambda: preview_mod.PreviewPlayerMixin._stop_preview_playback(stub)
    stub._update_thumbnail_debounced = lambda: None
    return stub


def test_preview_render_blocked_while_batch_running(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(preview_mod.messagebox, "showwarning", lambda title, msg: warnings.append((title, msg)))

    stub = _make_stub_gui(tmp_path)
    stub.is_running = True
    stub.cached_mod_key = None
    stub.cached_bg_key = None

    preview_mod.PreviewPlayerMixin._toggle_play_mod_clip(stub)
    preview_mod.PreviewPlayerMixin._toggle_play_bg_solo(stub)

    assert len(warnings) == 2
    assert stub._preview_rendering is False


def test_start_processing_blocked_while_preview_rendering(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(workers_mod.messagebox, "showwarning", lambda title, msg: warnings.append((title, msg)))

    stub = _make_stub_gui(tmp_path)
    stub._preview_rendering = True

    workers_mod.ProcessingWorkerMixin._start_processing(stub)

    assert len(warnings) == 1
    assert "Preview Rendering" in warnings[0][0]
    assert stub.is_running is False


def test_scrubbing_stops_bg_solo_and_invalidates_both_preview_caches(tmp_path):
    stub = _make_stub_gui(tmp_path)
    stub.is_playing = True
    stub.playing_source = "bg_solo"
    stub._user_scrubbing = True

    preview_mod.PreviewPlayerMixin._on_slider_scrub(stub, 25.0)

    assert stub.is_playing is False
    assert stub.playing_source == "idle"
    assert stub.cached_mod_key is None
    assert stub.cached_bg_key is None


def test_duration_change_preserves_pause_button_and_persists_config(tmp_path):
    stub = _make_stub_gui(tmp_path)
    stub.is_playing = True
    stub.playing_source = "orig_clip"
    stub.is_paused = False
    stub.preview_duration_var = types.SimpleNamespace(get=lambda: "20s")

    preview_mod.PreviewPlayerMixin._refresh_play_buttons(stub)
    assert stub.btn_play_orig_clip.text == "⏸ Pause"

    preview_mod.PreviewPlayerMixin._on_duration_changed(stub, "20s")
    assert stub.btn_play_mod_clip.text == "⚡ Play 20s Mod"
    assert stub.btn_play_orig_clip.text == "⏸ Pause"
    assert len(stub.save_soon_calls) == 1


def test_queue_mutations_blocked_while_running_and_close_cancels_processor(monkeypatch, tmp_path):
    stub = _make_stub_gui(tmp_path)
    stub.is_running = True
    original_files = list(stub.files_list)

    called_dialogs = []
    monkeypatch.setattr("app_gui.filedialog.askdirectory", lambda **kw: called_dialogs.append("dir") or str(tmp_path))
    monkeypatch.setattr("app_gui.filedialog.askopenfilenames", lambda **kw: called_dialogs.append("file") or [])

    PolishMovieAudioRepairGUI._browse_folder(stub)
    PolishMovieAudioRepairGUI._browse_file(stub)
    PolishMovieAudioRepairGUI._on_target_changed(stub)

    assert called_dialogs == []
    assert stub.files_list == original_files

    cancelled = []
    stub._ui_poll_timer = None
    stub._dnd_target = None
    stub._save_config = lambda: None
    stub.after_cancel = lambda _tid: None
    stub.destroy = lambda: cancelled.append("destroyed")
    stub.processor = types.SimpleNamespace(cancel_processing=lambda: cancelled.append("cancel_proc"))

    PolishMovieAudioRepairGUI._on_close(stub)
    assert stub.stop_requested is True
    assert cancelled == ["cancel_proc", "destroyed"]


def test_play_mod_cache_key_includes_audio_format_and_audio_settings_invalidates_cache(monkeypatch, tmp_path):
    from gui import audio_settings_dialog as dlg_mod

    started_threads = []
    monkeypatch.setattr(preview_mod.threading, "Thread", lambda target, daemon=True: started_threads.append(target) or types.SimpleNamespace(start=lambda: None))

    stub = _make_stub_gui(tmp_path)
    stub.preview_remuxed_video.write_bytes(b"cached")
    stub._begin_preview_render = lambda _t: setattr(stub, "_preview_rendering", True)
    stub.audio_codec = "AAC"
    stub.audio_bitrate = "192k"
    stub.audio_sample_rate = 48000

    # Force matching key for AAC 192k, then switch to AC-3 -> cache miss must trigger render
    stub.cached_mod_key = (
        str(stub.active_file),
        10.0,
        15,
        0.2,
        -14.7,
        "-25:4:0.2:500:8",
        True,
        False,
        "Off",
        False,
        "Off",
        "Off (Standard)",
        "aac",
        "192k",
        48000,
    )
    stub.audio_codec = "AC-3"
    stub.audio_bitrate = "512k"
    preview_mod.PreviewPlayerMixin._toggle_play_mod_clip(stub)
    assert len(started_threads) == 1

    # Audio settings dialog Save invalidates both preview cache keys
    saved_commands = {}

    class _FakeDlgWidget:
        def __init__(self, *args, **kwargs):
            self._cmd = kwargs.get("command")
            if kwargs.get("text") == "Save" and callable(self._cmd):
                saved_commands["save"] = self._cmd

        def title(self, *_a):
            pass

        def resizable(self, *_a):
            pass

        def transient(self, *_a):
            pass

        def geometry(self, *_a):
            return "340x300+10+10"

        def update_idletasks(self):
            pass

        def protocol(self, *_a):
            pass

        def destroy(self):
            saved_commands["destroyed"] = True

        def pack(self, *_a, **_kw):
            return self

        def configure(self, **_kw):
            pass

    class _FakeStringVar:
        def __init__(self, value=""):
            self._value = value

        def get(self):
            return self._value

        def set(self, value):
            self._value = value

    monkeypatch.setattr(dlg_mod.tk, "StringVar", _FakeStringVar)
    monkeypatch.setattr(dlg_mod.ctk, "CTkToplevel", _FakeDlgWidget)
    monkeypatch.setattr(dlg_mod.ctk, "CTkFrame", _FakeDlgWidget)
    monkeypatch.setattr(dlg_mod.ctk, "CTkLabel", _FakeDlgWidget)
    monkeypatch.setattr(dlg_mod.ctk, "CTkOptionMenu", _FakeDlgWidget)
    monkeypatch.setattr(dlg_mod.ctk, "CTkButton", _FakeDlgWidget)
    monkeypatch.setattr(dlg_mod.ctk, "CTkFont", lambda **_kw: None)

    owner = types.SimpleNamespace(
        audio_settings_win=None,
        _audio_settings_geometry=None,
        audio_codec="AAC",
        audio_sample_rate=48000,
        audio_bitrate="192k",
        cached_mod_key=("m",),
        cached_bg_key=("b",),
        _valid_geometry=lambda g: g,
        _save_config=lambda: None,
        _log=lambda _m: None,
        winfo_rootx=lambda: 0,
        winfo_rooty=lambda: 0,
        winfo_width=lambda: 600,
    )
    dlg_mod.open_audio_settings_dialog(owner)
    saved_commands["save"]()
    assert owner.cached_mod_key is None
    assert owner.cached_bg_key is None
    assert saved_commands.get("destroyed") is True


def test_dpdfnet_and_lufs_respect_cancel_flag(tmp_path):
    p = AudioProcessor(ffmpeg_bin="ffmpeg", ffprobe_bin=None)
    sig = np.zeros(4800, dtype=np.float32)

    with pytest.raises(InterruptedError):
        AudioProcessor._run_dpdfnet_mono(sig, 48000, tmp_path / "missing.onnx", 12.0, cancel_check=lambda: True)

    p.cancel_processing()
    with pytest.raises(InterruptedError):
        p._measure_mixed_lufs(tmp_path / "v.wav", tmp_path / "b.wav", "anull", "anull", -16.0)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only CTk initialization test")
def test_gui_initializes_play_mod_label_from_saved_preview_duration(monkeypatch, tmp_path):
    import json

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"preview_duration": "20s"}), encoding="utf-8")

    class HeadlessGUI(PolishMovieAudioRepairGUI):
        def _load_config(self):
            return json.loads(cfg_file.read_text(encoding="utf-8"))

        def _init_backend_async(self):
            pass

        def _save_config(self):
            pass

        def _save_config_soon(self, delay_ms=700):
            pass

        def _enable_drag_and_drop(self):
            pass

    app = HeadlessGUI()
    try:
        app.withdraw()
        app.update()
        assert app.preview_duration_var.get() == "20s"
        assert app.btn_play_mod_clip.cget("text") == "⚡ Play 20s Mod"
    finally:
        app._on_close()

"""Tests for worker thread-safety, per-file error isolation, isolated job temp dirs, and CLI alignment."""
import queue
import sys
import threading
import types
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import app_cli  # noqa: E402
from app_gui import PolishMovieAudioRepairGUI  # noqa: E402
from gui.constants import BACKGROUND_FILTERS, MEDIA_EXTENSIONS, MIX_MODES  # noqa: E402
from gui.mixins import workers as workers_mod  # noqa: E402


class _FakeWidget:
    def __init__(self, call_threads: list[int] | None = None):
        self.calls = []
        self.call_threads = call_threads

    def set(self, val):
        if self.call_threads is not None:
            self.call_threads.append(threading.get_ident())
        self.calls.append(("set", val))

    def configure(self, **kwargs):
        if self.call_threads is not None:
            self.call_threads.append(threading.get_ident())
        self.calls.append(("configure", kwargs))


class _WorkerHarness(workers_mod.ProcessingWorkerMixin):
    def __init__(self, files: list[Path]):
        self._ui_queue = queue.Queue()
        self.main_thread_id = threading.get_ident()
        self.widget_threads: list[int] = []

        self.files_list = files
        self.file_status_map = {}
        self.is_running = True
        self.stop_requested = False

        self.prog_file = _FakeWidget(self.widget_threads)
        self.prog_total = _FakeWidget(self.widget_threads)
        self.lbl_file_info = _FakeWidget(self.widget_threads)
        self.lbl_total_info = _FakeWidget(self.widget_threads)
        self.btn_run = _FakeWidget(self.widget_threads)
        self.btn_stop = _FakeWidget(self.widget_threads)
        self.render_calls = 0
        self.logs: list[str] = []

        self.declick = types.SimpleNamespace(get=lambda: False)
        self.compressor = types.SimpleNamespace(get=lambda: "-25:4:0.2:500:8")
        self.bg_vol = types.SimpleNamespace(get=lambda: 0.2)
        self.lufs = types.SimpleNamespace(get=lambda: -14.7)
        self.keep_original = types.SimpleNamespace(get=lambda: False)
        self.audio_codec = "AAC"
        self.audio_bitrate = "192k"
        self.audio_sample_rate = 48000
        self.dehum = types.SimpleNamespace(get=lambda: True)
        self.denoise_level = types.SimpleNamespace(get=lambda: "Off")
        self.soft_expander = types.SimpleNamespace(get=lambda: False)
        self.background_filter = types.SimpleNamespace(get=lambda: "Off")
        self.mix_mode = types.SimpleNamespace(get=lambda: "Off (Standard)")

        self.processor = None
        self.engine = None

    def _post_ui(self, fn):
        if threading.current_thread() is threading.main_thread():
            fn()
        else:
            self._ui_queue.put(fn)

    def drain(self):
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            fn()

    def _log(self, text: str):
        self._post_ui(lambda t=text: self.logs.append(t))

    def _render_files_list(self):
        self.widget_threads.append(threading.get_ident())
        self.render_calls += 1


def test_post_ui_queues_from_background_thread_and_drains_on_main_thread():
    insert_threads = []
    inserted_lines = []

    class FakeTextBox:
        def winfo_exists(self):
            return True

        def insert(self, index, text):
            insert_threads.append(threading.get_ident())
            inserted_lines.append(text)

        def see(self, index):
            pass

    stub = types.SimpleNamespace(
        _ui_queue=queue.Queue(),
        _ui_poll_timer=None,
        txt_log=FakeTextBox(),
        winfo_exists=lambda: True,
        after=lambda ms, fn: "timer-id",
    )
    stub._post_ui = lambda fn: PolishMovieAudioRepairGUI._post_ui(stub, fn)
    stub._append_log_ui = lambda txt: PolishMovieAudioRepairGUI._append_log_ui(stub, txt)
    stub._log = lambda txt: PolishMovieAudioRepairGUI._log(stub, txt)
    stub._drain_ui_queue = lambda: PolishMovieAudioRepairGUI._drain_ui_queue(stub)

    worker_thread = threading.Thread(target=lambda: stub._log("hello from worker"))
    worker_thread.start()
    worker_thread.join()

    # Must stay queued until main thread drains it
    assert inserted_lines == []
    assert stub._ui_queue.qsize() == 1

    PolishMovieAudioRepairGUI._drain_ui_queue(stub)
    assert inserted_lines == ["hello from worker\n"]
    assert insert_threads == [threading.main_thread().ident]
    assert stub._ui_poll_timer == "timer-id"


def test_batch_queue_continues_after_single_file_error_and_marks_error_status(monkeypatch, tmp_path):
    monkeypatch.setattr(workers_mod, "TEMP_DIR", tmp_path / "temp")

    f1 = tmp_path / "a.mp4"
    f2 = tmp_path / "b.mp4"
    f3 = tmp_path / "c.mp4"
    for f in (f1, f2, f3):
        f.write_bytes(b"video")

    h = _WorkerHarness([f1, f2, f3])

    class FakeProcessor:
        def extract_audio_from_video(self, inp, out_wav):
            Path(out_wav).write_bytes(b"wav")

        def mix_and_process(self, video_file, vocal_wav, instrumental_wav, output_file, **kwargs):
            if Path(video_file).name == "b.mp4":
                # Simulate crash halfway through remuxing after creating partial output
                Path(output_file).write_bytes(b"partial")
                raise RuntimeError("corrupt stream")
            Path(output_file).write_bytes(b"fixed")

    class FakeEngine:
        active_provider = "CPUExecutionProvider"

        def separate_audio(self, inp, output_dir, progress_callback=None, cancel_check=None):
            if progress_callback:
                progress_callback(0.5)
            v = Path(output_dir) / "v.wav"
            i = Path(output_dir) / "i.wav"
            v.write_bytes(b"v")
            i.write_bytes(b"i")
            return v, i

    h.processor = FakeProcessor()
    h.engine = FakeEngine()

    settings = h._snapshot_job_settings()
    t = threading.Thread(target=h._run_task, args=(settings,))
    t.start()
    t.join(timeout=5)
    h.drain()

    # All widget touches happened strictly on the main thread
    assert h.widget_threads
    assert set(h.widget_threads) == {h.main_thread_id}

    assert h.file_status_map[str(f1)] == "FIXED"
    assert h.file_status_map[str(f2)] == "ERROR"
    assert h.file_status_map[str(f3)] == "FIXED"
    assert (tmp_path / "a_FIXED.mp4").exists()
    assert not (tmp_path / "b_FIXED.mp4").exists()
    assert (tmp_path / "c_FIXED.mp4").exists()
    assert any("2/3 succeeded, 1 failed" in msg for msg in h.logs)


def test_isolated_job_temp_dir_prevents_stem_collision_and_preserves_other_files(monkeypatch, tmp_path):
    temp_root = tmp_path / "temp_audio"
    temp_root.mkdir()
    unrelated = temp_root / "odc10_unrelated.wav"
    unrelated.write_bytes(b"keep-me")
    monkeypatch.setattr(workers_mod, "TEMP_DIR", temp_root)

    dir_a = tmp_path / "season1"
    dir_b = tmp_path / "season2"
    dir_a.mkdir()
    dir_b.mkdir()
    f_a = dir_a / "odc1.mp4"
    f_b = dir_b / "odc1.mp4"
    f_a.write_bytes(b"a")
    f_b.write_bytes(b"b")

    seen_job_dirs = []

    h = _WorkerHarness([f_a, f_b])

    class FakeProcessor:
        def extract_audio_from_video(self, inp, out_wav):
            Path(out_wav).write_bytes(b"wav")

        def mix_and_process(self, video_file, vocal_wav, instrumental_wav, output_file, **kwargs):
            Path(output_file).write_bytes(b"fixed")

    class FakeEngine:
        active_provider = "CPUExecutionProvider"

        def separate_audio(self, inp, output_dir, progress_callback=None, cancel_check=None):
            seen_job_dirs.append(Path(output_dir))
            v = Path(output_dir) / "v.wav"
            i = Path(output_dir) / "i.wav"
            v.write_bytes(b"v")
            i.write_bytes(b"i")
            return v, i

    h.processor = FakeProcessor()
    h.engine = FakeEngine()

    h._run_task(h._snapshot_job_settings())
    h.drain()

    assert len(seen_job_dirs) == 2
    assert seen_job_dirs[0] != seen_job_dirs[1]
    assert all(d.parent == temp_root and d.name.startswith("_job_") for d in seen_job_dirs)
    assert all(not d.exists() for d in seen_job_dirs)
    assert unrelated.read_bytes() == b"keep-me"
    assert (dir_a / "odc1_FIXED.mp4").exists()
    assert (dir_b / "odc1_FIXED.mp4").exists()


def test_cli_uses_shared_constants_and_sorts_files(monkeypatch, tmp_path):
    assert app_cli.MEDIA_EXTENSIONS is MEDIA_EXTENSIONS
    assert app_cli.BACKGROUND_FILTERS is BACKGROUND_FILTERS
    assert app_cli.MIX_MODES is MIX_MODES

    in_dir = tmp_path / "movies"
    in_dir.mkdir()
    (in_dir / "z_clip.mp4").write_bytes(b"z")
    (in_dir / "a_clip.wav").write_bytes(b"a")
    (in_dir / "m_FIXED.mp4").write_bytes(b"skip")
    (in_dir / "notes.txt").write_bytes(b"skip")

    cli_temp = tmp_path / "cli_temp"
    cli_temp.mkdir()
    monkeypatch.setattr(app_cli, "TEMP_DIR", cli_temp)

    processed_order = []

    class FakeEngine:
        active_provider = "CPUExecutionProvider"

        def __init__(self, model):
            pass

        def separate_audio(self, inp, output_dir):
            v = Path(output_dir) / "v.wav"
            i = Path(output_dir) / "i.wav"
            v.write_bytes(b"v")
            i.write_bytes(b"i")
            return v, i

    class FakeProcessor:
        def extract_audio_from_video(self, inp, out_wav):
            processed_order.append(Path(inp).name)
            Path(out_wav).write_bytes(b"wav")

        def mix_and_process(self, video_file, vocal_wav, instrumental_wav, output_file, **kwargs):
            Path(output_file).write_bytes(b"ok")

    monkeypatch.setattr(app_cli, "MDXEngine", FakeEngine)
    monkeypatch.setattr(app_cli, "AudioProcessor", FakeProcessor)
    monkeypatch.setattr(sys, "argv", ["app_cli.py", "-i", str(in_dir)])

    app_cli.main()

    assert processed_order == ["a_clip.wav", "z_clip.mp4"]
    assert list(cli_temp.glob("_cli_job_*")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only HWND count & Treeview queue test")
def test_gui_treeview_queue_keeps_hwnd_count_flat(tmp_path):
    import ctypes
    import ctypes.wintypes as wt

    class HeadlessGUI(PolishMovieAudioRepairGUI):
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

        u32 = ctypes.WinDLL("user32", use_last_error=True)
        root_hwnd = u32.GetAncestor(app.winfo_id(), 2) or app.winfo_id()

        def count_hwnds():
            total = [0]

            @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
            def _cb(_h, _lp):
                total[0] += 1
                return True

            u32.EnumChildWindows(root_hwnd, _cb, 0)
            return total[0]

        files = []
        for idx in range(30):
            f = tmp_path / f"odc_{idx:02d}.mp4"
            f.write_bytes(b"0")
            files.append(f)

        # Empty queue
        app.files_list = []
        app.active_file = None
        app._render_files_list()
        app.update()
        hwnds_empty = count_hwnds()
        assert len(app.tree_files.get_children()) == 1
        assert "0 file(s)" in app.lbl_queue_count.cget("text")

        # 30 files: Treeview keeps HWND count flat (< 160 instead of ~694)
        app.files_list = list(files)
        app.active_file = files[0]
        app._refresh_file_statuses()
        app._render_files_list()
        app.update()
        hwnds_30 = count_hwnds()
        assert len(app.tree_files.get_children()) == 30
        assert hwnds_30 < 160
        assert abs(hwnds_30 - hwnds_empty) <= 2

        # Select second file and remove first
        app._select_file_for_preview(files[1])
        assert app.active_file == files[1]
        app._remove_file_from_queue(files[0])
        assert len(app.files_list) == 29
        assert len(app.tree_files.get_children()) == 29
        assert "29 file(s)" in app.lbl_queue_count.cget("text")

        app._clear_queue()
        assert app.files_list == []
        assert app.active_file is None
        assert len(app.tree_files.get_children()) == 1
    finally:
        app._on_close()


def test_stop_processing_resets_cancel_flag_after_task_exits(monkeypatch, tmp_path):
    from core.audio_processor import AudioProcessor

    monkeypatch.setattr(workers_mod, "TEMP_DIR", tmp_path / "temp")
    f1 = tmp_path / "clip.mp4"
    f1.write_bytes(b"video")

    h = _WorkerHarness([f1])
    proc = AudioProcessor(ffmpeg_bin="ffmpeg", ffprobe_bin=None)

    def _cancel_mid_extract(_inp, _out):
        h._stop_processing()
        assert proc._cancel_flag is True
        raise InterruptedError("Processing cancelled by user.")

    proc.extract_audio_from_video = _cancel_mid_extract
    h.processor = proc
    h.engine = types.SimpleNamespace(active_provider="CPUExecutionProvider")

    h._run_task(h._snapshot_job_settings())
    h.drain()

    assert h.is_running is False
    assert h.stop_requested is False
    assert proc._cancel_flag is False
    assert h.file_status_map[str(f1)] == "PENDING"
    assert not (tmp_path / "clip_FIXED.mp4").exists()


def test_total_progress_shows_active_file_index_and_filename_during_processing(monkeypatch, tmp_path):
    monkeypatch.setattr(workers_mod, "TEMP_DIR", tmp_path / "temp")

    f1 = tmp_path / "01_odc.mp4"
    f1_fixed = tmp_path / "01_odc_FIXED.mp4"
    f2 = tmp_path / "02_odc.mp4"
    f1.write_bytes(b"v1")
    f1_fixed.write_bytes(b"fixed1")
    f2.write_bytes(b"v2")

    h = _WorkerHarness([f1, f2])
    observed_during_f2 = {}

    class FakeProcessor:
        def extract_audio_from_video(self, _inp, out_wav):
            h.drain()
            observed_during_f2["total_info"] = [c[1]["text"] for c in h.lbl_total_info.calls]
            observed_during_f2["file_info"] = [c[1]["text"] for c in h.lbl_file_info.calls]
            Path(out_wav).write_bytes(b"wav")

        def mix_and_process(self, video_file, vocal_wav, instrumental_wav, output_file, **kwargs):
            Path(output_file).write_bytes(b"fixed2")

    class FakeEngine:
        active_provider = "CPUExecutionProvider"

        def separate_audio(self, _inp, output_dir, progress_callback=None, cancel_check=None):
            v = Path(output_dir) / "v.wav"
            i = Path(output_dir) / "i.wav"
            v.write_bytes(b"v")
            i.write_bytes(b"i")
            return v, i

    h.processor = FakeProcessor()
    h.engine = FakeEngine()

    h._run_task(h._snapshot_job_settings())
    h.drain()

    assert observed_during_f2["total_info"][-1] == "Total Progress: 2/2"
    assert any("02_odc.mp4 — Stage 1/3:" in txt for txt in observed_during_f2["file_info"])
    assert h.prog_total.calls[-1] == ("set", 1.0)

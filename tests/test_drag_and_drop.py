"""Tests for Drag & Drop media expansion, queue guard, and Win32 WM_DROPFILES handling."""
import ctypes
import struct
import sys
import types
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app_gui import PolishMovieAudioRepairGUI  # noqa: E402
from gui.constants import MEDIA_EXTENSIONS  # noqa: E402
from gui.win_dnd import (  # noqa: E402
    WM_DROPFILES,
    WindowsFileDropTarget,
    expand_media_paths,
    get_monitor_refresh_hz,
)


def test_expand_media_paths_files_folders_polish_and_dedup(tmp_path):
    f_polish = tmp_path / "Trędowata (1936) ąćęłńóśźż.mp4"
    f_existing = tmp_path / "already.wav"
    f_bad = tmp_path / "notes.txt"
    f_fixed = tmp_path / "already_FIXED.mp4"
    for f in (f_polish, f_existing, f_bad, f_fixed):
        f.write_bytes(b"data")

    sub = tmp_path / "folder_filmów"
    sub.mkdir()
    sub_mkv = sub / "Halka.MKV"
    sub_wav = sub / "dialog.WAV"
    sub_fixed = sub / "Halka_FIXED.mp4"
    sub_txt = sub / "readme.txt"
    for f in (sub_mkv, sub_wav, sub_fixed, sub_txt):
        f.write_bytes(b"data")

    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()

    raw_drop = [
        str(f_polish),
        str(f_polish),  # intra-drop duplicate
        str(f_existing),  # duplicate of existing_files
        str(f_bad),  # unsupported extension
        str(sub),
        str(empty_dir),
    ]

    new_files, dup_count, unsupported_count = expand_media_paths(
        raw_drop, existing_files=[f_existing], extensions=MEDIA_EXTENSIONS
    )

    assert [p.resolve() for p in new_files] == [
        f_polish.resolve(),
        sub_wav.resolve(),
        sub_mkv.resolve(),
    ]
    assert dup_count == 2
    assert unsupported_count == 2


def test_on_files_dropped_ignored_while_running(tmp_path):
    clip = tmp_path / "film.mp4"
    clip.write_bytes(b"0")
    logs = []
    stub = types.SimpleNamespace(
        is_running=True,
        files_list=[],
        _log=logs.append,
    )

    added = PolishMovieAudioRepairGUI._add_paths_to_queue(stub, [str(clip)], source="Drag & Drop")
    assert added == 0
    assert stub.files_list == []
    assert any("Cannot modify queue while processing is running" in msg for msg in logs)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only Win32 WM_DROPFILES test")
def test_win32_wm_dropfiles_delivers_unicode_paths(tmp_path):
    import ctypes.wintypes as wt

    import customtkinter as ctk

    f1 = tmp_path / "Trędowata_1936_zażółć.mp4"
    f2 = tmp_path / "gęślą_jaźń.wav"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")

    root = ctk.CTk()
    root.withdraw()
    received = []
    target = WindowsFileDropTarget(root, lambda paths: received.extend(paths))
    assert target._drag_throttle_interval_s == pytest.approx(0.010)

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    kernel32.GlobalAlloc.argtypes = [wt.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = wt.BOOL
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
    user32.PostMessageW.restype = wt.BOOL

    installed = target.install()
    assert installed is True
    assert target._hwnd is not None

    # DROPFILES header: pFiles=20, pt=(0,0), fNC=0, fWide=1 (UTF-16LE)
    header = struct.pack("<Iiiii", 20, 0, 0, 0, 1)
    body = b"".join(s.encode("utf-16-le") + b"\x00\x00" for s in (str(f1), str(f2))) + b"\x00\x00"
    payload = header + body

    hdrop = kernel32.GlobalAlloc(0x0002, len(payload))
    assert hdrop
    ptr = kernel32.GlobalLock(hdrop)
    assert ptr
    ctypes.memmove(ptr, payload, len(payload))
    kernel32.GlobalUnlock(hdrop)

    try:
        assert user32.PostMessageW(target._hwnd, WM_DROPFILES, hdrop, 0)
        import time

        deadline = time.monotonic() + 0.8
        while not received and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert received == [str(f1), str(f2)]
    except Exception:
        kernel32.GlobalFree(hdrop)
        raise
    finally:
        target.uninstall()
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only refresh rate throttle test")
def test_win32_drag_throttle_uses_monitor_refresh_hz_unless_explicit():
    import customtkinter as ctk

    root = ctk.CTk()
    root.geometry("320x200+100+100")
    root.withdraw()

    target_auto = WindowsFileDropTarget(root, lambda _paths: None)
    assert target_auto._drag_throttle_interval_s == pytest.approx(0.010)
    try:
        assert target_auto.install() is True
        hz = get_monitor_refresh_hz(target_auto._hwnd)
        assert isinstance(hz, int)
        assert 30 <= hz <= 240
        assert target_auto._drag_throttle_interval_s == pytest.approx(1.0 / hz)
    finally:
        target_auto.uninstall()

    target_fixed = WindowsFileDropTarget(root, lambda _paths: None, drag_throttle_interval_s=0.020)
    try:
        assert target_fixed.install() is True
        assert target_fixed._drag_throttle_interval_s == pytest.approx(0.020)
    finally:
        target_fixed.uninstall()
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only Win32 WM_DROPFILES mainloop test")
def test_win32_wm_dropfiles_postmessage_inside_mainloop(tmp_path):
    """Posting WM_DROPFILES while CTk.mainloop() runs must not crash PyEval_RestoreThread."""
    import ctypes.wintypes as wt
    import threading
    import time

    import customtkinter as ctk

    f1 = tmp_path / "Trędowata_1936.mp4"
    f1.write_bytes(b"a")

    root = ctk.CTk()
    root.geometry("320x200+100+100")
    root.withdraw()
    received = []

    def _on_drop(paths):
        received.extend(paths)
        root.after(20, root.quit)

    target = WindowsFileDropTarget(root, _on_drop)
    assert target.install() is True

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32.GlobalAlloc.argtypes = [wt.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = wt.BOOL
    user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
    user32.PostMessageW.restype = wt.BOOL

    header = struct.pack("<Iiiii", 20, 0, 0, 0, 1)
    body = str(f1).encode("utf-16-le") + b"\x00\x00\x00\x00"
    payload = header + body
    hdrop = kernel32.GlobalAlloc(0x0002, len(payload))
    assert hdrop
    ptr = kernel32.GlobalLock(hdrop)
    assert ptr
    ctypes.memmove(ptr, payload, len(payload))
    kernel32.GlobalUnlock(hdrop)

    def _post():
        time.sleep(0.15)
        user32.PostMessageW(target._hwnd, WM_DROPFILES, hdrop, 0)

    threading.Thread(target=_post, daemon=True).start()
    root.after(2000, root.quit)
    try:
        root.mainloop()
        assert received == [str(f1)]
    finally:
        target.uninstall()
        root.destroy()

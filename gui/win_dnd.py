"""Native Windows Drag & Drop (WM_DROPFILES) helper for Tkinter / CustomTkinter.

Uses pure ``ctypes`` Win32 API calls (``DragAcceptFiles``, ``DragQueryFileW``,
``DragFinish``, ``ChangeWindowMessageFilterEx``, and a thread-local
``WH_GETMESSAGE`` hook) so files and folders—including paths with Polish
diacritics—can be dropped anywhere onto the main window without touching
Tk's synchronous ``WNDPROC`` or lagging window dragging/resizing.
"""
import ctypes
import sys
import time
from collections import deque
from pathlib import Path

from .constants import MEDIA_EXTENSIONS

WM_NULL = 0x0000
WM_NCMOUSEMOVE = 0x00A0
WM_MOUSEMOVE = 0x0200
WM_DROPFILES = 0x0233
WM_COPYDATA = 0x004A
WM_COPYGLOBALDATA = 0x0049
WH_GETMESSAGE = 3
PM_REMOVE = 1
VK_LBUTTON = 0x01
GA_ROOT = 2
MSGFLT_ALLOW = 1
MONITOR_DEFAULTTONEAREST = 2
ENUM_CURRENT_SETTINGS = -1


def get_monitor_refresh_hz(hwnd, default_hz: int = 60) -> int:
    """Return the current refresh rate (Hz) for the display hosting *hwnd*."""
    if sys.platform != "win32" or not hwnd:
        return default_hz

    import ctypes.wintypes as wt

    class _MonitorInfoExW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD),
            ("rcMonitor", wt.RECT),
            ("rcWork", wt.RECT),
            ("dwFlags", wt.DWORD),
            ("szDevice", wt.WCHAR * 32),
        ]

    class _DevModeW(ctypes.Structure):
        _fields_ = [
            ("dmDeviceName", wt.WCHAR * 32),
            ("dmSpecVersion", wt.WORD),
            ("dmDriverVersion", wt.WORD),
            ("dmSize", wt.WORD),
            ("dmDriverExtra", wt.WORD),
            ("dmFields", wt.DWORD),
            ("dmPositionX", wt.LONG),
            ("dmPositionY", wt.LONG),
            ("dmDisplayOrientation", wt.DWORD),
            ("dmDisplayFixedOutput", wt.DWORD),
            ("dmColor", wt.SHORT),
            ("dmDuplex", wt.SHORT),
            ("dmYResolution", wt.SHORT),
            ("dmTTOption", wt.SHORT),
            ("dmCollate", wt.SHORT),
            ("dmFormName", wt.WCHAR * 32),
            ("dmLogPixels", wt.WORD),
            ("dmBitsPerPel", wt.DWORD),
            ("dmPelsWidth", wt.DWORD),
            ("dmPelsHeight", wt.DWORD),
            ("dmDisplayFlags", wt.DWORD),
            ("dmDisplayFrequency", wt.DWORD),
        ]

    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
        user32.MonitorFromWindow.restype = wt.HMONITOR
        user32.GetMonitorInfoW.argtypes = [wt.HMONITOR, ctypes.POINTER(_MonitorInfoExW)]
        user32.GetMonitorInfoW.restype = wt.BOOL
        user32.EnumDisplaySettingsW.argtypes = [
            ctypes.c_wchar_p,
            wt.DWORD,
            ctypes.POINTER(_DevModeW),
        ]
        user32.EnumDisplaySettingsW.restype = wt.BOOL

        hmon = user32.MonitorFromWindow(wt.HWND(hwnd), MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return default_hz
        mi = _MonitorInfoExW()
        mi.cbSize = ctypes.sizeof(mi)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return default_hz
        dm = _DevModeW()
        dm.dmSize = ctypes.sizeof(dm)
        if not user32.EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, ctypes.byref(dm)):
            return default_hz
        hz = int(dm.dmDisplayFrequency)
        return hz if 30 <= hz <= 240 else default_hz
    except Exception:
        return default_hz


def expand_media_paths(
    raw_paths,
    existing_files=(),
    extensions: tuple[str, ...] = MEDIA_EXTENSIONS,
) -> tuple[list[Path], int, int]:
    """Resolve dropped or browsed files/folders into deduplicated media paths.

    Returns ``(new_files, skipped_duplicates, skipped_unsupported)``.
    Directories are scanned non-recursively in sorted order, excluding ``*_FIXED`` outputs.
    """
    seen = {str(Path(f).resolve()) for f in existing_files}
    new_files: list[Path] = []
    skipped_duplicates = 0
    skipped_unsupported = 0

    for raw in raw_paths:
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir():
            matched_in_dir = 0
            dup_in_dir = 0
            try:
                children = sorted(p.iterdir(), key=lambda f: f.name.lower())
            except OSError:
                skipped_unsupported += 1
                continue
            for f in children:
                if f.is_file() and f.suffix.lower() in extensions and not f.stem.endswith("_FIXED"):
                    key = str(f.resolve())
                    if key in seen:
                        dup_in_dir += 1
                    else:
                        seen.add(key)
                        new_files.append(f)
                        matched_in_dir += 1
            skipped_duplicates += dup_in_dir
            if matched_in_dir == 0 and dup_in_dir == 0:
                skipped_unsupported += 1
        elif p.is_file() and p.suffix.lower() in extensions:
            key = str(p.resolve())
            if key in seen:
                skipped_duplicates += 1
            else:
                seen.add(key)
                new_files.append(p)
        else:
            skipped_unsupported += 1

    return new_files, skipped_duplicates, skipped_unsupported


def extract_drop_files(hdrop) -> list[str]:
    """Extract UTF-16 file paths from a Win32 HDROP handle and always release it."""
    if sys.platform != "win32" or not hdrop:
        return []

    import ctypes.wintypes as wt

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wt.UINT, ctypes.c_wchar_p, wt.UINT]
    shell32.DragQueryFileW.restype = wt.UINT
    shell32.DragFinish.argtypes = [ctypes.c_void_p]
    shell32.DragFinish.restype = None

    hdrop_ptr = ctypes.c_void_p(hdrop)
    paths: list[str] = []
    try:
        count = shell32.DragQueryFileW(hdrop_ptr, 0xFFFFFFFF, None, 0)
        for idx in range(count):
            length = shell32.DragQueryFileW(hdrop_ptr, idx, None, 0)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                shell32.DragQueryFileW(hdrop_ptr, idx, buf, length + 1)
                if buf.value:
                    paths.append(buf.value)
    finally:
        shell32.DragFinish(hdrop_ptr)
    return paths


class WindowsFileDropTarget:
    """Intercept queued ``WM_DROPFILES`` messages via a thread-local ``WH_GETMESSAGE`` hook."""

    def __init__(self, widget, on_drop, drag_throttle_interval_s: float | None = None):
        self._widget = widget
        self._on_drop = on_drop
        if drag_throttle_interval_s is None:
            self._auto_refresh_throttle = True
            self._drag_throttle_interval_s = 0.010
        else:
            self._auto_refresh_throttle = False
            self._drag_throttle_interval_s = max(0.0, float(drag_throttle_interval_s))
        self._hwnd = None
        self._hook = None
        self._hook_ref = None
        self._destroy_bind_id = None
        self._installed = False
        self._pending_drops: deque[list[str]] = deque()
        self._poll_timer = None

    def _poll_pending_drops(self) -> None:
        """Drain dropped paths on the normal Tk timer loop (never inside Win32 hooks)."""
        self._poll_timer = None
        while self._pending_drops:
            paths = self._pending_drops.popleft()
            try:
                self._on_drop(paths)
            except Exception:
                pass
        if self._installed:
            try:
                self._poll_timer = self._widget.after(100, self._poll_pending_drops)
            except Exception:
                self._poll_timer = None

    def install(self) -> bool:
        """Register native file drag-and-drop on the top-level window. Returns True on success."""
        if sys.platform != "win32" or self._installed:
            return False

        import ctypes.wintypes as wt

        class _WinMSG(ctypes.Structure):
            _fields_ = [
                ("hwnd", wt.HWND),
                ("message", wt.UINT),
                ("wParam", ctypes.c_size_t),
                ("lParam", ctypes.c_ssize_t),
                ("time", wt.DWORD),
                ("pt", wt.POINT),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)

        hookproc_t = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(_WinMSG),
        )

        user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
        user32.GetAncestor.restype = wt.HWND

        user32.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
        user32.MonitorFromWindow.restype = wt.HMONITOR

        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short

        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, hookproc_t, wt.HINSTANCE, wt.DWORD]
        user32.SetWindowsHookExW.restype = wt.HHOOK

        user32.CallNextHookEx.argtypes = [
            wt.HHOOK,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(_WinMSG),
        ]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t

        user32.UnhookWindowsHookEx.argtypes = [wt.HHOOK]
        user32.UnhookWindowsHookEx.restype = wt.BOOL

        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wt.DWORD

        shell32.DragAcceptFiles.argtypes = [wt.HWND, wt.BOOL]
        shell32.DragAcceptFiles.restype = None

        self._widget.update_idletasks()
        child_hwnd = self._widget.winfo_id()
        hwnd = user32.GetAncestor(child_hwnd, GA_ROOT) or child_hwnd
        if not hwnd:
            return False

        shell32.DragAcceptFiles(hwnd, True)

        # Allow WM_DROPFILES even when elevated/UIPI isolation applies
        if hasattr(user32, "ChangeWindowMessageFilterEx"):
            user32.ChangeWindowMessageFilterEx.argtypes = [
                wt.HWND,
                wt.UINT,
                wt.DWORD,
                ctypes.c_void_p,
            ]
            user32.ChangeWindowMessageFilterEx.restype = wt.BOOL
            for msg_id in (WM_DROPFILES, WM_COPYDATA, WM_COPYGLOBALDATA):
                try:
                    user32.ChangeWindowMessageFilterEx(hwnd, msg_id, MSGFLT_ALLOW, None)
                except Exception:
                    pass

        call_next_hook = user32.CallNextHookEx
        get_ancestor = user32.GetAncestor
        monitor_from_window = user32.MonitorFromWindow
        get_async_key_state = user32.GetAsyncKeyState
        perf_counter = time.perf_counter
        auto_refresh = self._auto_refresh_throttle
        mon_intervals: dict[int, float] = {}
        if auto_refresh:
            throttle_interval = 1.0 / get_monitor_refresh_hz(hwnd)
            self._drag_throttle_interval_s = throttle_interval
            init_mon = monitor_from_window(hwnd, MONITOR_DEFAULTTONEAREST)
            if init_mon:
                mon_intervals[int(init_mon)] = throttle_interval
        else:
            throttle_interval = self._drag_throttle_interval_s
        last_mon_check_t = perf_counter()
        last_move_t = 0.0
        pending_drops = self._pending_drops

        def _getmsg_hook(code, wparam, lparam):
            nonlocal last_move_t, last_mon_check_t, throttle_interval
            if code >= 0 and wparam == PM_REMOVE and lparam:
                msg_struct = lparam.contents
                msg_id = msg_struct.message
                if msg_id == WM_DROPFILES:
                    target_h = msg_struct.hwnd
                    if target_h == hwnd or get_ancestor(target_h, GA_ROOT) == hwnd:
                        try:
                            paths = extract_drop_files(msg_struct.wParam)
                        except Exception:
                            paths = []
                        if paths:
                            pending_drops.append(paths)
                        msg_struct.message = WM_NULL
                elif (throttle_interval > 0.0 or auto_refresh) and (
                    msg_id == WM_MOUSEMOVE or msg_id == WM_NCMOUSEMOVE
                ):
                    # High-polling-rate mice (500-1000 Hz) overflow Tk's HWND layout while dragging
                    if (get_async_key_state(VK_LBUTTON) & 0x8000) != 0:
                        now = perf_counter()
                        if auto_refresh and (now - last_mon_check_t) >= 0.25:
                            last_mon_check_t = now
                            cur_mon = monitor_from_window(hwnd, MONITOR_DEFAULTTONEAREST)
                            if cur_mon:
                                mon_key = int(cur_mon)
                                cached_iv = mon_intervals.get(mon_key)
                                if cached_iv is None:
                                    cached_iv = 1.0 / get_monitor_refresh_hz(hwnd)
                                    mon_intervals[mon_key] = cached_iv
                                if cached_iv != throttle_interval:
                                    throttle_interval = cached_iv
                                    self._drag_throttle_interval_s = cached_iv
                        if (now - last_move_t) < throttle_interval:
                            msg_struct.message = WM_NULL
                        else:
                            last_move_t = now
            return call_next_hook(None, code, wparam, lparam)

        hook_cb = hookproc_t(_getmsg_hook)
        tid = kernel32.GetCurrentThreadId()
        hook = user32.SetWindowsHookExW(WH_GETMESSAGE, hook_cb, None, tid)
        if not hook:
            try:
                shell32.DragAcceptFiles(hwnd, False)
            except Exception:
                pass
            return False

        self._hwnd = hwnd
        self._hook = hook
        self._hook_ref = hook_cb
        self._installed = True
        try:
            self._destroy_bind_id = self._widget.bind(
                "<Destroy>",
                lambda e: self.uninstall() if getattr(e, "widget", None) is self._widget else None,
                add="+",
            )
        except Exception:
            self._destroy_bind_id = None
        try:
            self._poll_timer = self._widget.after(100, self._poll_pending_drops)
        except Exception:
            self._poll_timer = None
        return True

    def uninstall(self) -> None:
        """Remove the WH_GETMESSAGE hook, stop drop polling, and disable DragAcceptFiles."""
        if self._poll_timer is not None:
            try:
                self._widget.after_cancel(self._poll_timer)
            except Exception:
                pass
            self._poll_timer = None
        self._pending_drops.clear()

        if self._destroy_bind_id is not None:
            try:
                self._widget.unbind("<Destroy>", self._destroy_bind_id)
            except Exception:
                pass
            self._destroy_bind_id = None

        if sys.platform != "win32" or not self._installed:
            self._hwnd = None
            self._hook = None
            self._hook_ref = None
            self._installed = False
            return

        import ctypes.wintypes as wt

        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            shell32 = ctypes.WinDLL("shell32", use_last_error=True)
            user32.UnhookWindowsHookEx.argtypes = [wt.HHOOK]
            user32.UnhookWindowsHookEx.restype = wt.BOOL
            shell32.DragAcceptFiles.argtypes = [wt.HWND, wt.BOOL]
            shell32.DragAcceptFiles.restype = None

            if self._hook:
                user32.UnhookWindowsHookEx(self._hook)
            if self._hwnd:
                shell32.DragAcceptFiles(self._hwnd, False)
        except Exception:
            pass
        finally:
            self._hwnd = None
            self._hook = None
            self._hook_ref = None
            self._installed = False

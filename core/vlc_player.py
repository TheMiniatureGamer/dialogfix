"""
libVLC-backed video player for in-app preview.

Why libVLC instead of an ffplay subprocess:
  * The video is rendered INSIDE a Win32 child window we own (player.set_hwnd),
    so there is no external window to reparent, position, or remember -
    it moves and resizes with the application frame.
  * player.get_time() exposes libVLC's own audio-mastered clock in ms, which is
    the single source of truth for the seek bar (no wall-clock estimation,
    no parsing of a status line printed to stderr).
  * Pause / seek / stop / open / close are available at any moment during
    playback, without restarting the media.

Requires the VLC runtime (libVLC 3.x) installed on the machine.
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import vlc  # python-vlc
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    vlc = None
    _IMPORT_ERROR = str(exc)


class VlcPlayer:
    """Thin wrapper around libVLC used by the GUI preview player."""

    # libVLC state enum -> plain string
    _STATE_NAMES = {
        0: "idle",
        1: "opening",
        2: "buffering",
        3: "playing",
        4: "paused",
        5: "stopped",
        6: "end",
        7: "error",
    }

    def __init__(self):
        self.instance = None
        self.player = None
        self._event_manager = None
        self._end_reached = False
        self._error = None
        self._hwnd = None
        self.media_path = None
        self.available = False
        self.reason = ""
        self._setup()

    # ---------------- lifecycle ----------------
    def _setup(self):
        if vlc is None:
            self.reason = f"python-vlc not installed ({_IMPORT_ERROR})"
            logger.warning(self.reason)
            return

        try:
            self.instance = vlc.Instance(
                "--quiet",
                "--no-media-library",
                "--no-osd",
                "--no-video-title-show",
                "--intf=dummy",
                "--rate=1.0",
            )
            self.player = self.instance.media_player_new()
            self._attach_events()
            self.available = True
            self.reason = f"libVLC {self.lib_version()}"
            logger.info(self.reason)
        except Exception as exc:
            self.available = False
            self.reason = f"libVLC unavailable: {exc}"
            logger.warning(self.reason)
            self.instance = None
            self.player = None

    def lib_version(self) -> str:
        try:
            return vlc.libvlc_get_version().decode()
        except Exception:
            return "unknown"

    def _attach_events(self):
        em = self.player.event_manager()
        em.event_attach(vlc.EventType.MediaPlayerEndReached, self._on_end)
        em.event_attach(vlc.EventType.MediaPlayerEncounteredError, self._on_error)
        em.event_attach(vlc.EventType.MediaPlayerPlaying, self._on_playing)
        self._event_manager = em  # keep a reference, libVLC does not own it

    def _on_end(self, _event):
        self._end_reached = True

    def _on_error(self, event):
        self._error = "MediaPlayerEncounteredError"

    def _on_playing(self, _event):
        self._end_reached = False

    # ---------------- embedding ----------------
    def set_hwnd(self, hwnd: int):
        """Attach the video output to a Win32 child window (rendered inside it)."""
        if not self.available or not hwnd:
            return
        self._hwnd = int(hwnd)
        try:
            self.player.set_hwnd(self._hwnd)
        except Exception as exc:
            logger.warning(f"set_hwnd failed: {exc}")

    # ---------------- transport ----------------
    def play(self, media_path, start_ms: int = None, stop_ms: int = None,
             embed_hwnd: int = None) -> bool:
        """Start playback of a media file.

        start_ms / stop_ms are passed as demuxer media options (:start-time,
        :stop-time). They must be set at media-creation time: a set_time() call
        issued right after play() is dropped by libVLC while the input opens.
        stop_ms also produces a clean EndReached event at the clip boundary.
        """
        if not self.available:
            return False

        path = Path(media_path)
        if not path.exists():
            self._error = f"media not found: {path}"
            return False

        if embed_hwnd:
            self.set_hwnd(embed_hwnd)

        self._end_reached = False
        self._error = None

        options = []
        if start_ms:
            options.append(f":start-time={start_ms / 1000.0:.3f}")
        if stop_ms and stop_ms > 0:
            options.append(f":stop-time={stop_ms / 1000.0:.3f}")

        media = self.instance.media_new_path(str(path))
        for opt in options:
            media.add_option(opt)
        self.player.set_media(media)
        self.player.play()
        self.media_path = path
        return True

    def pause(self) -> bool:
        if not self.available:
            return False
        self.player.set_pause(1)
        return True

    def resume(self) -> bool:
        if not self.available:
            return False
        self.player.set_pause(0)
        return True

    def toggle_pause(self) -> str:
        """Pause/resume. Returns the new state string."""
        if not self.available:
            return "idle"
        if self.is_paused():
            self.player.set_pause(0)
        else:
            self.player.set_pause(1)
        return self.state()

    def stop(self):
        if not self.available:
            return
        try:
            self.player.stop()
        except Exception:
            pass
        self._end_reached = False

    def set_time_ms(self, ms: int):
        if not self.available:
            return
        try:
            self.player.set_time(max(0, int(ms)))
        except Exception as exc:
            logger.debug(f"set_time failed: {exc}")

    # ---------------- state ----------------
    def state(self) -> str:
        """libVLC state as a plain string: playing/paused/stopped/opening/buffering/end/error/idle."""
        if not self.available:
            return "idle"
        try:
            value = int(getattr(self.player.get_state(), "value", 0))
        except Exception:
            return "idle"
        return self._STATE_NAMES.get(value, str(value))

    def is_playing(self) -> bool:
        if not self.available:
            return False
        try:
            return self.state() == "playing"
        except Exception:
            return False

    def is_paused(self) -> bool:
        if not self.available:
            return False
        try:
            return self.state() == "paused"
        except Exception:
            return False

    def time_ms(self) -> int:
        """Absolute position inside the media, in ms. -1 when not known yet."""
        if not self.available:
            return -1
        try:
            return int(self.player.get_time())
        except Exception:
            return -1

    def length_ms(self) -> int:
        if not self.available:
            return -1
        try:
            return int(self.player.get_length())
        except Exception:
            return -1

    def end_reached(self) -> bool:
        return self._end_reached

    def last_error(self) -> str:
        return self._error

    def consume_end(self) -> bool:
        ended = self._end_reached
        self._end_reached = False
        return ended

    # ---------------- audio ----------------
    def set_volume(self, level: int):
        if not self.available:
            return
        try:
            self.player.audio_set_volume(max(0, min(125, int(level))))
        except Exception:
            pass

    def set_mute(self, mute: bool):
        if not self.available:
            return
        try:
            self.player.audio_set_mute(bool(mute))
        except Exception:
            pass

    def audio_tracks(self):
        """Returns [(track_id, name), ...] for the current media."""
        if not self.available:
            return []
        try:
            desc = self.player.audio_get_track_description()
            if not desc:
                return []
            out = []
            for track_id, name in desc:
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                out.append((int(track_id), str(name)))
            return out
        except Exception:
            return []

    def set_audio_track(self, track_id: int):
        if not self.available:
            return False
        try:
            return bool(self.player.audio_set_track(int(track_id)))
        except Exception:
            return False

    def current_audio_track(self) -> int:
        if not self.available:
            return -1
        try:
            return int(self.player.audio_get_track())
        except Exception:
            return -1

    # ---------------- teardown ----------------
    def close(self):
        if not self.available:
            return
        try:
            self.player.stop()
            self.player.release()
        except Exception:
            pass
        try:
            if self.instance:
                self.instance.release()
        except Exception:
            pass
        self.available = False
        self.player = None
        self.instance = None

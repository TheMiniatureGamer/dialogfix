"""DialogFix - main GUI window.

The window composes its behaviour from mixins in :mod:`gui.mixins`:

* :class:`gui.mixins.settings.SettingsMixin` - config persistence, labels, defaults
* :class:`gui.mixins.preview.PreviewPlayerMixin` - libVLC preview, A/B playback, scrubbing
* :class:`gui.mixins.workers.ProcessingWorkerMixin` - backend init, batch processing

This module keeps the window construction (``_build_ui``), the file queue
and the entry point. Shared constants live in :mod:`gui.constants`.
"""
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import customtkinter as ctk

# Ensure local imports work when running from any cwd
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from core.settings import ProcessingSettings
from gui.constants import (
    BACKGROUND_FILTERS,
    DENOISE_MODES,
    LOGO_PATH,
    MEDIA_EXTENSIONS,
    MIX_MODES,
    TEMP_DIR,
)
from gui.mixins.preview import PreviewPlayerMixin
from gui.mixins.settings import SettingsMixin
from gui.mixins.workers import ProcessingWorkerMixin
from gui.win_dnd import WindowsFileDropTarget, expand_media_paths

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PolishMovieAudioRepairGUI(SettingsMixin, PreviewPlayerMixin, ProcessingWorkerMixin, ctk.CTk):
    VIDEO_SIZE = (480, 270)
    BG_ROOT = "#242424"
    BG_CARD = "#2b2b2b"
    BG_QUEUE = "#181818"
    FG_TEXT = "#DCE4EE"
    FG_MUTED = "#9aa0a6"
    FONT_13 = ("Segoe UI", -13)
    FONT_13_BOLD = ("Segoe UI", -13, "bold")
    FONT_12 = ("Segoe UI", -12)
    FONT_12_BOLD = ("Segoe UI", -12, "bold")
    FONT_11 = ("Segoe UI", -11)

    def __init__(self):
        super().__init__()

        self.title("DialogFix")
        self.geometry("940x920")
        self.minsize(900, 850)

        self.config = self._load_config()
        self._config_save_timer = None

        self.is_running = False
        self.stop_requested = False
        self.engine = None
        self.processor = None
        self.player = None

        # Queue and file management
        self.files_list = []
        self.active_file = None
        self.file_status_map = {}
        self._tree_item_to_file = {}
        self._file_size_cache = {}

        # Player & Scrubbing state
        self.video_duration = 0.0
        self.seek_seconds = 0.0
        self.marker_time = 0.0  # Fixed reference marker for A/B testing
        self.is_playing = False        # a media session is open (playing OR paused)
        self.is_paused = False
        self.playing_source = "idle"   # "idle", "orig_clip", "mod_clip"
        self.play_start_position = 0.0
        self.play_duration_limit = None
        self.clip_stop_at = None       # timeline position where a clip must stop
        self.playback_generation = 0   # guards callbacks from dead playback sessions
        self.pts_offset = 0.0          # media clock 0.0 == this timeline position
        self.last_pts = None
        self._user_scrubbing = False
        self._suppress_scrub = False
        self._thumb_timer = None
        self._playback_timer = None
        self.thumb_photo = None
        self.preview_thumb_png = TEMP_DIR / "preview_thumb.png"

        # Reconstructed Sample state & smart caching
        self.preview_duration_var = ctk.StringVar(value=self.config.get("preview_duration", "15s"))
        self.cached_stems_key = None
        self.cached_mod_key = None
        self.preview_cut_video = TEMP_DIR / "preview_cut.mp4"
        self.preview_cut_wav = TEMP_DIR / "preview_cut.wav"
        self.preview_declick_wav = TEMP_DIR / "preview_cut_declick.wav"
        self.preview_vocal_wav = None
        self.preview_inst_wav = None
        self.preview_remuxed_video = TEMP_DIR / "preview_reconstructed.mp4"

        # Global parameters
        self._suppress_target_trace = False
        self.input_path = ctk.StringVar(value=self.config.get("input_path") or "")
        self.input_path.trace_add("write", lambda *_: self._on_target_changed())
        init_cfg = ProcessingSettings.from_dict(self.config)
        self.bg_vol = ctk.DoubleVar(value=init_cfg.bg_vol)

        # Output audio format (Audio Settings window). Invalid/missing values fall back to defaults.
        self.audio_codec = init_cfg.audio_codec
        self.audio_sample_rate = init_cfg.audio_sample_rate
        self.audio_bitrate = init_cfg.audio_bitrate

        self.lufs = ctk.DoubleVar(value=init_cfg.lufs)
        self.compressor = ctk.StringVar(value=init_cfg.compressor)
        self.keep_original = ctk.BooleanVar(value=init_cfg.keep_original)
        self.dehum = ctk.BooleanVar(value=init_cfg.dehum)
        self.declick = ctk.BooleanVar(value=init_cfg.declick)
        self.soft_expander = ctk.BooleanVar(value=init_cfg.soft_expander)
        self.denoise_level = ctk.StringVar(value=init_cfg.denoise_level.value)
        self.denoise = ctk.BooleanVar(value=init_cfg.denoise_level.value != "Off")
        self.background_filter = ctk.StringVar(value=init_cfg.background_filter.value)
        self.mix_mode = ctk.StringVar(value=init_cfg.mix_mode.value)

        # Floating video: separate always-on-top window holding only the picture.
        # None means the picture is docked inside the main GUI.
        self.video_window = None
        self.frame_video_float = None
        self.lbl_thumb_float = None
        self.playback_media = None
        # Where the floating window was last closed, so it reopens in the same place.
        self._float_geometry = self._valid_geometry(self.config.get("float_geometry"))
        self.audio_settings_win = None
        self._audio_settings_geometry = self._valid_geometry(self.config.get("audio_settings_geometry"))
        self.logo_image = None
        self._ui_queue = queue.Queue()
        self._ui_poll_timer = None

        self._build_ui()
        self._restore_window_geometry()
        self._update_param_labels()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<space>", self._on_spacebar)
        self._dnd_target = None
        self.after(150, self._enable_drag_and_drop)
        self._ui_poll_timer = self.after(50, self._drain_ui_queue)
        self._init_backend_async()

    def _make_plain_frame(self, parent, bg: str) -> tk.Frame:
        """Create a single-HWND native layout frame matching the active card/root color."""
        return tk.Frame(parent, bg=bg, bd=0, highlightthickness=0)

    def _make_plain_label(
        self,
        parent,
        text: str,
        bg: str,
        fg: str = FG_TEXT,
        font=FONT_13,
        anchor: str = "w",
    ) -> tk.Label:
        """Create a single-HWND native text label matching CustomTkinter dark typography."""
        return tk.Label(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            font=font,
            anchor=anchor,
            bd=0,
            highlightthickness=0,
        )

    def _build_ui(self):
        self.configure(fg_color=self.BG_ROOT)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        # 0. Top Section: logo in the top-left corner, controls to its right
        frame_top = self._make_plain_frame(self, self.BG_ROOT)
        frame_top.grid(row=0, column=0, padx=20, pady=(8, 2), sticky="ew")
        frame_top.grid_columnconfigure(1, weight=1)

        # Left: logo in the top-left corner (square icon, not stretched), spans both rows
        if LOGO_PATH.exists():
            try:
                # CTkImage (not tk.PhotoImage) so the logo scales on HighDPI displays
                from PIL import Image
                logo_pil = Image.open(str(LOGO_PATH))
                self.logo_image = ctk.CTkImage(light_image=logo_pil, dark_image=logo_pil, size=(104, 104))
                lbl_logo = ctk.CTkLabel(frame_top, image=self.logo_image, text="", fg_color="transparent")
                lbl_logo.grid(row=0, column=0, rowspan=3, padx=(0, 12), sticky="w")
            except Exception as e:
                print(f"[GUI] Warning: could not load logo: {e}")

        # Right column: input row on top, volume sliders below
        frame_top_right = self._make_plain_frame(frame_top, self.BG_ROOT)
        frame_top_right.grid(row=0, column=1, rowspan=2, sticky="nsew")
        frame_top_right.grid_columnconfigure(0, weight=1)

        # 1. Input selection (top row)
        frame_input = ctk.CTkFrame(frame_top_right, fg_color=self.BG_CARD)
        frame_input.grid(row=0, column=0, sticky="ew")
        frame_input.grid_columnconfigure(1, weight=1)

        lbl_in = self._make_plain_label(frame_input, "Folder / File:", self.BG_CARD)
        lbl_in.grid(row=0, column=0, padx=(4, 8), pady=8)

        entry_in = ctk.CTkEntry(frame_input, textvariable=self.input_path, placeholder_text="Select or drag & drop a folder or video/audio files...")
        entry_in.grid(row=0, column=1, padx=(4, 10), sticky="ew")

        btn_folder = ctk.CTkButton(frame_input, text="Browse Folder", width=110, command=self._browse_folder)
        btn_folder.grid(row=0, column=2, padx=(0, 6), pady=8)

        btn_file = ctk.CTkButton(frame_input, text="+ Add Files", width=100, command=self._browse_file)
        btn_file.grid(row=0, column=3, padx=(0, 4), pady=8)

        # 2. Volume sliders & Audio Codec row (below input row, to the right of logo)
        frame_sliders = ctk.CTkFrame(frame_top_right, fg_color=self.BG_CARD)
        frame_sliders.grid(row=1, column=0, sticky="ew")
        frame_sliders.grid_columnconfigure((1, 3), weight=1)

        # Background Volume Slider
        self.lbl_bg_val = self._make_plain_label(
            frame_sliders, "Background Volume: 15%", self.BG_CARD, font=self.FONT_13_BOLD
        )
        self.lbl_bg_val.grid(row=0, column=0, padx=(4, 6), pady=6, sticky="w")

        slider_bg = ctk.CTkSlider(frame_sliders, from_=0.0, to=1.0, variable=self.bg_vol, command=self._update_bg_label)
        slider_bg.grid(row=0, column=1, padx=(0, 14), pady=6, sticky="ew")

        # Target LUFS Slider
        self.lbl_lufs_val = self._make_plain_label(
            frame_sliders, "Target Loudness: -14.7 LUFS", self.BG_CARD, font=self.FONT_13_BOLD
        )
        self.lbl_lufs_val.grid(row=0, column=2, padx=(6, 6), pady=6, sticky="w")

        slider_lufs = ctk.CTkSlider(frame_sliders, from_=-24.0, to=-10.0, variable=self.lufs, command=self._update_lufs_label)
        slider_lufs.grid(row=0, column=3, padx=(0, 14), pady=6, sticky="ew")

        self.opt_mix_mode = ctk.CTkOptionMenu(
            frame_sliders,
            values=MIX_MODES,
            variable=self.mix_mode,
            command=lambda v: self._on_filter_changed(),
            width=205,
        )
        self.opt_mix_mode.grid(row=0, column=4, padx=(0, 10), pady=6)

        self.btn_audio_settings = ctk.CTkButton(
            frame_sliders,
            text="⚙ Audio Codec",
            width=105,
            height=28,
            fg_color="#343a40",
            hover_color="#495057",
            command=self._open_audio_settings
        )
        self.btn_audio_settings.grid(row=0, column=5, padx=(0, 10), pady=6)

        chk_keep = ctk.CTkCheckBox(
            frame_sliders,
            text="Preserve original",
            variable=self.keep_original,
            command=self._save_config
        )
        chk_keep.grid(row=0, column=6, padx=(0, 6), pady=6)

        # 3. Filters row: Vocal Filters + Background Filters + Default
        frame_opts = ctk.CTkFrame(frame_top_right, fg_color=self.BG_CARD)
        frame_opts.grid(row=2, column=0, sticky="ew")

        # Vocal Filters group
        chk_dehum = ctk.CTkCheckBox(
            frame_opts,
            text="⚡ Multi-Notch De-Hum",
            variable=self.dehum,
            command=self._on_filter_changed
        )
        chk_dehum.pack(side="left", padx=(4, 12))

        chk_declick = ctk.CTkCheckBox(
            frame_opts,
            text="⚡ De-Click (AR-24 Safe)",
            variable=self.declick,
            command=self._on_filter_changed
        )
        chk_declick.pack(side="left", padx=(0, 12))

        chk_expander = ctk.CTkCheckBox(
            frame_opts,
            text="⚡ Soft Expander",
            variable=self.soft_expander,
            command=self._on_filter_changed
        )
        chk_expander.pack(side="left", padx=(0, 12))

        lbl_dn = self._make_plain_label(frame_opts, "⚡ Vocal De-Noise:", self.BG_CARD, font=self.FONT_13_BOLD)
        lbl_dn.pack(side="left", padx=(0, 4))

        self.opt_denoise = ctk.CTkOptionMenu(
            frame_opts,
            values=DENOISE_MODES,
            variable=self.denoise_level,
            command=lambda v: self._on_filter_changed(),
            width=180
        )
        self.opt_denoise.pack(side="left", padx=(0, 14))

        # Background Filters group
        lbl_bg_flt = self._make_plain_label(frame_opts, "⚡ Background Clean:", self.BG_CARD, font=self.FONT_13_BOLD)
        lbl_bg_flt.pack(side="left", padx=(0, 4))

        self.opt_bg_filter = ctk.CTkOptionMenu(
            frame_opts,
            values=BACKGROUND_FILTERS,
            variable=self.background_filter,
            command=lambda v: self._on_filter_changed(),
            width=150
        )
        self.opt_bg_filter.pack(side="left", padx=(0, 10))

        self.btn_save_default = ctk.CTkButton(
            frame_opts,
            text="💾 Save Default",
            width=105,
            height=28,
            fg_color="#1f538d",
            hover_color="#14375e",
            command=self._save_as_defaults
        )
        self.btn_save_default.pack(side="left", padx=(0, 6))

        self.btn_default = ctk.CTkButton(
            frame_opts,
            text="↺ Default",
            width=75,
            height=28,
            fg_color="#495057",
            hover_color="#6c757d",
            command=self._reset_to_defaults
        )
        self.btn_default.pack(side="left", padx=(0, 4))

        # 4. Interactive Scrubber & Video Player
        frame_preview = ctk.CTkFrame(self, fg_color=self.BG_CARD)
        frame_preview.grid(row=1, column=0, padx=20, pady=4, sticky="ew")
        frame_preview.grid_columnconfigure(1, weight=1)

        # Left column: embedded video (libVLC renders into this frame's HWND)
        self._video_grid_kwargs = dict(row=0, column=0, rowspan=5, padx=10, pady=10, sticky="nw")
        self.frame_video_container = ctk.CTkFrame(
            frame_preview, width=self.VIDEO_SIZE[0], height=self.VIDEO_SIZE[1], fg_color="#000000")
        self.frame_video_container.grid(**self._video_grid_kwargs)
        self.frame_video_container.grid_propagate(False)

        self.lbl_thumb = self._make_plain_label(
            self.frame_video_container,
            "Click to Play / Pause",
            "#000000",
            fg="gray",
            font=self.FONT_12,
            anchor="center",
        )
        self.lbl_thumb.place(relx=0.5, rely=0.5, anchor="center")

        # Bind mouse clicks to video container and thumbnail
        self.frame_video_container.bind("<Button-1>", lambda e: self._on_click_preview())
        self.lbl_thumb.bind("<Button-1>", lambda e: self._on_click_preview())

        # Right column: Scrubber and Controls
        # Row 0: Title, Marker, and Time position
        frame_right_hdr = self._make_plain_frame(frame_preview, self.BG_CARD)
        frame_right_hdr.grid(row=0, column=1, padx=(5, 15), pady=(8, 2), sticky="ew")
        frame_right_hdr.grid_columnconfigure(0, weight=1)

        self.lbl_active_video_name = self._make_plain_label(
            frame_right_hdr, "🎬 No video selected", self.BG_CARD, font=self.FONT_13_BOLD
        )
        self.lbl_active_video_name.grid(row=0, column=0, sticky="w")

        self.lbl_marker_info = self._make_plain_label(
            frame_right_hdr, "Marker: 00:00:00", self.BG_CARD, fg="#ffc107", font=self.FONT_12_BOLD, anchor="e"
        )
        self.lbl_marker_info.grid(row=0, column=1, padx=(10, 10), sticky="e")

        self.lbl_seek_time = self._make_plain_label(
            frame_right_hdr, "00:00:00 / 00:00:00", self.BG_CARD, fg="#3b8ed0", font=self.FONT_13_BOLD, anchor="e"
        )
        self.lbl_seek_time.grid(row=0, column=2, sticky="e")

        # Row 1: Timeline Slider (Scrubber - can scrub anytime)
        self.slider_seek = ctk.CTkSlider(
            frame_preview,
            from_=0.0,
            to=100.0,
            command=self._on_slider_scrub
        )
        self.slider_seek.grid(row=1, column=1, padx=(5, 15), pady=(4, 6), sticky="ew")
        self.slider_seek.set(0)
        # Track genuine user gestures (CTkSlider.set() never fires the command itself).
        self.slider_seek.bind("<Button-1>", self._on_scrub_press)
        self.slider_seek.bind("<B1-Motion>", self._on_scrub_press)
        self.slider_seek.bind("<MouseWheel>", self._on_scrub_press)

        # Row 2: Float Video (next to preview window) & Quick Jump Buttons
        frame_nav = self._make_plain_frame(frame_preview, self.BG_CARD)
        frame_nav.grid(row=2, column=1, padx=(5, 15), pady=2, sticky="ew")

        self.btn_video_float = ctk.CTkButton(
            frame_nav,
            text="🪟 Float Video",
            width=110,
            height=28,
            fg_color="#343a40",
            hover_color="#495057",
            command=self._toggle_video_float
        )
        self.btn_video_float.pack(side="left", padx=(2, 10))

        # Quick seek, logical order: -1m, -15s, -5s, -1s, +1s, +5s, +15s, +1m
        for label, delta in (
            ("⏪ -1m", -60), ("◀ -15s", -15), ("-5s", -5), ("-1s", -1),
            ("+1s", 1), ("+5s", 5), ("+15s ▶", 15), ("+1m ⏩", 60),
        ):
            b = ctk.CTkButton(frame_nav, text=label, width=55, height=28,
                              command=lambda d=delta: self._seek_relative(d))
            b.pack(side="left", padx=2)

        # Row 3: Unified Playback Controls
        frame_actions_prev = self._make_plain_frame(frame_preview, self.BG_CARD)
        frame_actions_prev.grid(row=3, column=1, padx=(5, 15), pady=(8, 10), sticky="ew")

        # 1. Play Original from Marker (runs until Stop, same size and behavior as Play Mod)
        self.btn_play_orig_clip = ctk.CTkButton(
            frame_actions_prev,
            text="▶ Play Org",
            height=32,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#495057",
            hover_color="#5a6268",
            command=self._toggle_play_orig_clip
        )
        self.btn_play_orig_clip.pack(side="left", fill="x", expand=True, padx=3)

        # 2. Duration Selector Dropdown
        self.opt_duration = ctk.CTkOptionMenu(
            frame_actions_prev,
            values=["5s", "10s", "15s", "20s", "30s"],
            variable=self.preview_duration_var,
            command=self._on_duration_changed,
            width=65,
            height=32
        )
        self.opt_duration.pack(side="left", padx=2)

        # 3. Smart Play Reconstructed Clip from Marker (One-Click Render & Play)
        self.btn_play_mod_clip = ctk.CTkButton(
            frame_actions_prev,
            text=f"⚡ Play {self._get_preview_duration_seconds()}s Mod",
            height=32,
            font=ctk.CTkFont(weight="bold"),
            fg_color="#198754",
            hover_color="#157347",
            command=self._toggle_play_mod_clip
        )
        self.btn_play_mod_clip.pack(side="left", fill="x", expand=True, padx=3)

        # 4. Playback Background Solo (Boosted preview of isolated background)
        self.btn_play_bg = ctk.CTkButton(
            frame_actions_prev,
            text="🎧 Play BG Solo",
            height=32,
            width=115,
            fg_color="#0d6efd",
            hover_color="#0b5ed7",
            command=self._toggle_play_bg_solo
        )
        self.btn_play_bg.pack(side="left", padx=3)

        # 5. Stop Button
        self.btn_stop_prev = ctk.CTkButton(
            frame_actions_prev,
            text="⏹ Stop",
            width=65,
            height=32,
            fg_color="#dc3545",
            hover_color="#c82333",
            command=self._stop_preview_playback
        )
        self.btn_stop_prev.pack(side="right", padx=(3, 0))

        # Row 4: Progress Bars (to the right of the video)
        frame_prog = self._make_plain_frame(frame_preview, self.BG_CARD)
        frame_prog.grid(row=4, column=1, padx=(5, 15), pady=(4, 8), sticky="ew")
        frame_prog.grid_columnconfigure(0, weight=1)

        self.lbl_file_info = self._make_plain_label(frame_prog, "Ready", self.BG_CARD)
        self.lbl_file_info.grid(row=0, column=0, padx=(4, 0), pady=(2, 0), sticky="ew")

        self.prog_file = ctk.CTkProgressBar(frame_prog)
        self.prog_file.grid(row=1, column=0, padx=(4, 0), pady=2, sticky="ew")
        self.prog_file.set(0)

        self.lbl_total_info = self._make_plain_label(frame_prog, "Total Progress: 0/0", self.BG_CARD)
        self.lbl_total_info.grid(row=2, column=0, padx=(4, 0), pady=(2, 0), sticky="ew")

        self.prog_total = ctk.CTkProgressBar(frame_prog)
        self.prog_total.grid(row=3, column=0, padx=(4, 0), pady=(2, 4), sticky="ew")
        self.prog_total.set(0)

        # 5. Detected Files Queue (placed directly under the preview section!)
        frame_files_box = ctk.CTkFrame(self, fg_color=self.BG_CARD)
        frame_files_box.grid(row=2, column=0, padx=20, pady=4, sticky="ew")
        frame_files_box.grid_columnconfigure(0, weight=1)

        frame_files_hdr = self._make_plain_frame(frame_files_box, self.BG_CARD)
        frame_files_hdr.pack(fill="x", padx=10, pady=(6, 2))

        lbl_list_title = self._make_plain_label(
            frame_files_hdr,
            "📁 Video Files Queue (Drag & drop files/folders here or click any file to preview):",
            self.BG_CARD,
            font=self.FONT_12_BOLD,
        )
        lbl_list_title.pack(side="left")

        btn_clear_queue = ctk.CTkButton(
            frame_files_hdr,
            text="Clear",
            width=54,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color="#343a40",
            hover_color="#b02a37",
            command=self._clear_queue
        )
        btn_clear_queue.pack(side="right", padx=(8, 0))

        self.lbl_queue_count = self._make_plain_label(
            frame_files_hdr,
            "0 files detected",
            self.BG_CARD,
            fg=self.FG_MUTED,
            font=self.FONT_11,
            anchor="e",
        )
        self.lbl_queue_count.pack(side="right")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.layout("Queue.Treeview", [("Queue.Treeview.treearea", {"sticky": "nswe"})])
        style.configure(
            "Queue.Treeview",
            background=self.BG_QUEUE,
            fieldbackground=self.BG_QUEUE,
            foreground=self.FG_TEXT,
            rowheight=28,
            borderwidth=0,
            relief="flat",
            font=self.FONT_12,
        )
        style.map(
            "Queue.Treeview",
            background=[("selected", "#263850")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "Queue.Vertical.TScrollbar",
            background="#343a40",
            troughcolor=self.BG_QUEUE,
            borderwidth=0,
            arrowcolor="#9aa0a6",
            gripcount=0,
        )
        style.map("Queue.Vertical.TScrollbar", background=[("active", "#495057")])

        frame_queue_wrap = self._make_plain_frame(frame_files_box, self.BG_QUEUE)
        frame_queue_wrap.configure(height=140)
        frame_queue_wrap.pack(fill="both", expand=True, padx=10, pady=(2, 6))
        frame_queue_wrap.pack_propagate(False)

        self.tree_files = ttk.Treeview(
            frame_queue_wrap,
            columns=("status", "name", "size", "action", "remove"),
            show="",
            selectmode="browse",
            style="Queue.Treeview",
        )
        self.tree_files.column("status", width=128, minwidth=110, stretch=False, anchor="w")
        self.tree_files.column("name", width=420, minwidth=160, stretch=True, anchor="w")
        self.tree_files.column("size", width=88, minwidth=70, stretch=False, anchor="e")
        self.tree_files.column("action", width=84, minwidth=72, stretch=False, anchor="center")
        self.tree_files.column("remove", width=38, minwidth=34, stretch=False, anchor="center")

        self.tree_files.tag_configure("pending", background="#1f1f1f", foreground=self.FG_TEXT)
        self.tree_files.tag_configure("fixed", background="#1a2a20", foreground="#5cd68d")
        self.tree_files.tag_configure("processing", background="#2d2614", foreground="#ffc107", font=self.FONT_12_BOLD)
        self.tree_files.tag_configure("error", background="#2d191b", foreground="#ff6b7a", font=self.FONT_12_BOLD)
        self.tree_files.tag_configure("active", background="#263850", foreground="#63b3ed", font=self.FONT_12_BOLD)
        self.tree_files.tag_configure("empty", background=self.BG_QUEUE, foreground="#8a8f98", font=self.FONT_12)

        queue_scrollbar = ttk.Scrollbar(
            frame_queue_wrap,
            orient="vertical",
            command=self.tree_files.yview,
            style="Queue.Vertical.TScrollbar",
        )
        self.tree_files.configure(yscrollcommand=queue_scrollbar.set)
        queue_scrollbar.pack(side="right", fill="y")
        self.tree_files.pack(side="left", fill="both", expand=True)

        self.tree_files.bind("<Button-1>", self._on_queue_tree_click)
        self.tree_files.bind("<Motion>", self._on_queue_tree_motion)
        self.tree_files.bind("<Delete>", self._on_queue_tree_delete)

        # 7. Action Buttons
        frame_actions = self._make_plain_frame(self, self.BG_ROOT)
        frame_actions.grid(row=3, column=0, padx=20, pady=4, sticky="ew")

        self.btn_run = ctk.CTkButton(
            frame_actions,
            text="START PROCESSING ALL FILES",
            height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="green",
            hover_color="darkgreen",
            command=self._start_processing
        )
        self.btn_run.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.btn_stop = ctk.CTkButton(
            frame_actions,
            text="STOP",
            width=140,
            height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="gray",
            state="disabled",
            command=self._stop_processing
        )
        self.btn_stop.pack(side="right")

        # 8. Log Console (at the very bottom)
        self.txt_log = ctk.CTkTextbox(self, height=95, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_log.grid(row=4, column=0, padx=20, pady=(4, 12), sticky="nsew")

    def _post_ui(self, fn):
        """Invoke fn directly on the main thread, or queue it safely from a worker thread."""
        if threading.current_thread() is threading.main_thread():
            fn()
        else:
            self._ui_queue.put(fn)

    def _drain_ui_queue(self):
        self._ui_poll_timer = None
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                pass
        try:
            if self.winfo_exists():
                self._ui_poll_timer = self.after(50, self._drain_ui_queue)
        except Exception:
            pass

    def _append_log_ui(self, text: str):
        try:
            if hasattr(self, "txt_log") and self.txt_log.winfo_exists():
                self.txt_log.insert("end", text + "\n")
                self.txt_log.see("end")
        except Exception:
            pass

    def _log(self, text: str):
        self._post_ui(lambda t=text: self._append_log_ui(t))

    def _enable_drag_and_drop(self):
        if self._dnd_target is None:
            self._dnd_target = WindowsFileDropTarget(self, self._on_files_dropped)
            if self._dnd_target.install():
                self._log("[Drag & Drop] Ready - drop video/audio files or folders anywhere onto the window.")

    def _on_close(self):
        self.stop_requested = True
        if getattr(self, "processor", None) and hasattr(self.processor, "cancel_processing"):
            try:
                self.processor.cancel_processing()
            except Exception:
                pass
        if self._ui_poll_timer is not None:
            try:
                self.after_cancel(self._ui_poll_timer)
            except Exception:
                pass
            self._ui_poll_timer = None
        if self._dnd_target is not None:
            self._dnd_target.uninstall()
        self._save_config()
        if self.player:
            self.player.stop()
            self.player.close()
        self.destroy()

    # ---------------- File Queue & Selection ----------------
    def _set_input_path_display(self, text: str):
        """Update the input_path Entry display without triggering folder re-scan."""
        self._suppress_target_trace = True
        try:
            self.input_path.set(text)
        finally:
            self._suppress_target_trace = False

    def _sync_input_path_summary(self):
        """Keep the top input box readable when the queue is edited manually."""
        if not self.files_list:
            self._set_input_path_display("")
        elif len(self.files_list) == 1:
            self._set_input_path_display(str(self.files_list[0]))
        else:
            parents = {f.parent for f in self.files_list}
            if len(parents) == 1:
                self._set_input_path_display(str(next(iter(parents))))
            else:
                self._set_input_path_display(f"{len(self.files_list)} selected files")

    def _refresh_file_statuses(self):
        for f in self.files_list:
            fixed_file = f.parent / f"{f.stem}_FIXED.mp4"
            if fixed_file.exists():
                self.file_status_map[str(f)] = "FIXED"
            elif self.file_status_map.get(str(f)) not in ("PROCESSING", "ERROR"):
                self.file_status_map[str(f)] = "PENDING"

    def _restore_saved_files(self, saved_paths: list):
        """Restore an explicit file queue from config.json on startup."""
        restored = []
        seen = set()
        for raw in saved_paths:
            if not raw:
                continue
            p = Path(raw)
            if p.is_file():
                key = str(p.resolve())
                if key not in seen:
                    seen.add(key)
                    restored.append(p)
        self.files_list = restored
        self._refresh_file_statuses()
        self._sync_input_path_summary()
        if self.files_list:
            self.active_file = self.files_list[0]
            self._load_active_file_into_preview()
        self._render_files_list()

    def _on_target_changed(self):
        if self._suppress_target_trace:
            return
        if self.is_running:
            self._log("[Queue] Cannot modify queue while processing is running.")
            return
        target = self.input_path.get().strip()
        self.files_list = []
        if not target:
            self.active_file = None
            self._render_files_list()
            self._save_config()
            return

        p = Path(target)
        if p.is_file():
            self.files_list = [p]
        elif p.is_dir():
            self.files_list = [
                f for f in sorted(p.iterdir())
                if f.suffix.lower() in MEDIA_EXTENSIONS and not f.stem.endswith("_FIXED")
            ]

        self._refresh_file_statuses()

        if self.files_list:
            if not self.active_file or self.active_file not in self.files_list:
                self.active_file = self.files_list[0]
            self._load_active_file_into_preview()
        else:
            self.active_file = None

        self._render_files_list()
        self._save_config()

    def _remove_file_from_queue(self, file_path: Path):
        if self.is_running:
            return
        self.files_list = [f for f in self.files_list if f != file_path]
        if self.active_file == file_path:
            self._stop_preview_playback()
            self.active_file = self.files_list[0] if self.files_list else None
            if self.active_file:
                self._load_active_file_into_preview()
            else:
                self.lbl_active_video_name.configure(text="No video loaded")
        self._sync_input_path_summary()
        self._render_files_list()
        self._save_config()
        self._log(f"[Queue] Removed: {file_path.name}")

    def _clear_queue(self):
        if self.is_running or not self.files_list:
            return
        self._stop_preview_playback()
        self.files_list = []
        self.active_file = None
        self.lbl_active_video_name.configure(text="No video loaded")
        self._set_input_path_display("")
        self._render_files_list()
        self._save_config()
        self._log("[Queue] Cleared all files from queue.")

    def _select_file_for_preview(self, file_path: Path):
        if getattr(self, "_preview_rendering", False):
            self._log("[Preview] Please wait until the current sample finishes rendering.")
            return
        self._stop_preview_playback()
        self.active_file = file_path
        self._render_files_list()
        self._load_active_file_into_preview()
        self._log(f"[Queue] Active preview: {file_path.name}")

    def _format_file_size(self, file_path: Path) -> str:
        cached = self._file_size_cache.get(file_path)
        if cached is not None:
            return cached
        try:
            size_mb = file_path.stat().st_size / (1024 * 1024)
            text = f"{size_mb:.1f} MB" if size_mb < 1024 else f"{size_mb / 1024:.2f} GB"
        except Exception:
            text = ""
        self._file_size_cache[file_path] = text
        return text

    def _on_queue_tree_click(self, event):
        iid = self.tree_files.identify_row(event.y)
        col = self.tree_files.identify_column(event.x)
        target_f = self._tree_item_to_file.get(iid)
        if target_f is None:
            return "break"
        if col == "#5":
            if not self.is_running:
                self._remove_file_from_queue(target_f)
            return "break"
        if target_f != self.active_file:
            self._select_file_for_preview(target_f)
        return None

    def _on_queue_tree_motion(self, event):
        iid = self.tree_files.identify_row(event.y)
        cursor = "hand2" if iid in self._tree_item_to_file else ""
        if self.tree_files.cget("cursor") != cursor:
            self.tree_files.configure(cursor=cursor)

    def _on_queue_tree_delete(self, _event=None):
        if self.is_running:
            return "break"
        sel = self.tree_files.selection()
        if not sel:
            return "break"
        target_f = self._tree_item_to_file.get(sel[0])
        if target_f is not None:
            self._remove_file_from_queue(target_f)
        return "break"

    def _render_files_list(self):
        existing = self.tree_files.get_children()
        if existing:
            self.tree_files.delete(*existing)
        self._tree_item_to_file.clear()

        count = len(self.files_list)
        self.lbl_queue_count.configure(text=f"{count} file(s) found")

        if not self.files_list:
            self.tree_files.insert(
                "",
                "end",
                values=(
                    "",
                    "No files in queue. Drag & drop video/audio files or folders here, or click '+ Add Files' above.",
                    "",
                    "",
                    "",
                ),
                tags=("empty",),
            )
            return

        active_iid = None
        for idx, f in enumerate(self.files_list):
            is_active = (f == self.active_file)
            status = self.file_status_map.get(str(f), "PENDING")
            if status == "FIXED":
                badge_text = "✅ FIXED"
                status_tag = "fixed"
            elif status == "PROCESSING":
                badge_text = "⏳ PROCESSING"
                status_tag = "processing"
            elif status == "ERROR":
                badge_text = "❌ ERROR"
                status_tag = "error"
            else:
                badge_text = "⏸ PENDING"
                status_tag = "pending"

            action_text = "● Active" if is_active else "Preview"
            remove_text = "" if self.is_running else "✕"
            row_tag = "active" if is_active else status_tag
            iid = self.tree_files.insert(
                "",
                "end",
                values=(
                    f" {badge_text}",
                    f"{idx + 1}. {f.name}",
                    self._format_file_size(f),
                    action_text,
                    remove_text,
                ),
                tags=(row_tag,),
            )
            self._tree_item_to_file[iid] = f
            if is_active:
                active_iid = iid

        if active_iid is not None:
            self.tree_files.selection_set(active_iid)
            self.tree_files.see(active_iid)

    def _load_active_file_into_preview(self):
        if not self.active_file or not self.processor:
            return

        target_file = self.active_file
        self.lbl_active_video_name.configure(text=f"🎬 {target_file.name}")
        self.cached_stems_key = None
        self.cached_mod_key = None
        self.cached_bg_key = None

        def worker():
            try:
                dur = self.processor.get_media_duration(target_file)
                init_sec = min(120.0, dur * 0.05) if dur > 10 else 0.0

                def update_ui():
                    if self.active_file != target_file:
                        return
                    self.video_duration = dur
                    self.marker_time = init_sec
                    self.seek_seconds = init_sec
                    if self.is_playing:
                        self._stop_preview_playback()
                    self.slider_seek.configure(from_=0.0, to=max(1.0, dur))
                    self._set_slider_position(init_sec)
                    self._update_time_labels()
                    self._update_thumbnail_debounced()

                self._post_ui(update_ui)
            except Exception as e:
                self._log(f"[Media] Error reading duration: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def _browse_folder(self):
        if self.is_running:
            self._log("[Queue] Cannot modify queue while processing is running.")
            return
        f = filedialog.askdirectory(title="Select Folder Containing Video Files")
        if f:
            self.input_path.set(f)

    def _add_paths_to_queue(self, raw_paths, source: str = "Queue") -> int:
        if self.is_running:
            self._log(f"[{source}] Cannot modify queue while processing is running.")
            return 0

        new_files, dup_count, unsupported_count = expand_media_paths(
            raw_paths, self.files_list, MEDIA_EXTENSIONS
        )
        if new_files:
            self.files_list.extend(new_files)
            self._refresh_file_statuses()
            if not self.active_file or self.active_file not in self.files_list:
                self.active_file = self.files_list[0]
                self._load_active_file_into_preview()
            self._sync_input_path_summary()
            self._render_files_list()
            self._save_config()

            details = []
            if dup_count:
                details.append(f"{dup_count} duplicate(s) skipped")
            if unsupported_count:
                details.append(f"{unsupported_count} unsupported ignored")
            suffix = f" ({', '.join(details)})" if details else ""
            self._log(
                f"[{source}] Added {len(new_files)} file(s) to queue "
                f"(total: {len(self.files_list)}){suffix}."
            )
        elif dup_count or unsupported_count:
            self._log(
                f"[{source}] No new files added "
                f"({dup_count} duplicate(s), {unsupported_count} unsupported)."
            )
        return len(new_files)

    def _on_files_dropped(self, paths: list[str]):
        self._add_paths_to_queue(paths, source="Drag & Drop")

    def _browse_file(self):
        if self.is_running:
            self._log("[Queue] Cannot modify queue while processing is running.")
            return
        selected = filedialog.askopenfilenames(
            title="Add Video or Audio Files to Queue",
            filetypes=[("Media Files", "*.mp4 *.mkv *.avi *.mov *.wav *.mp3 *.flac"), ("All Files", "*.*")]
        )
        if not selected:
            return
        self._add_paths_to_queue(selected, source="Queue")


if __name__ == "__main__":
    app = PolishMovieAudioRepairGUI()
    app.mainloop()

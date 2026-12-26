"""Settings persistence mixin.

Config load/save (``config.json``), window geometry helpers, parameter
label updates, filter/defaults handling and the audio settings dialog
entry point.
"""
import json

from core.settings import ProcessingSettings

from ..audio_settings_dialog import open_audio_settings_dialog
from ..constants import CONFIG_FILE


class SettingsMixin:
    # ---------------- Settings Persistence ----------------
    def _load_config(self) -> dict:
        try:
            if CONFIG_FILE.exists():
                data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            print(f"[Config] Could not read {CONFIG_FILE.name}: {exc}")
        return {}

    def _save_config(self):
        data = {
            "window_geometry": self._current_geometry_string(),
            "float_geometry": self._capture_float_geometry() or self._float_geometry,
            "input_path": self.input_path.get(),
            "input_files": [str(f) for f in self.__dict__.get("files_list", [])],
            "bg_vol": round(float(self.bg_vol.get()), 3),
            "lufs": round(float(self.lufs.get()), 2),
            "compressor": self.compressor.get(),
            "keep_original": bool(self.keep_original.get()),
            "dehum": bool(self.dehum.get()),
            "declick": bool(self.declick.get()),
            "soft_expander": bool(self.soft_expander.get()),
            "denoise": bool(self.denoise_level.get() != "Off"),
            "denoise_level": self.denoise_level.get(),
            "background_filter": self.background_filter.get(),
            "mix_mode": self.mix_mode.get(),
            "preview_duration": self.preview_duration_var.get(),
            "audio_codec": self.audio_codec,
            "audio_sample_rate": int(self.audio_sample_rate),
            "audio_bitrate": self.audio_bitrate,
            "audio_settings_geometry": self._audio_settings_geometry,
        }
        user_defaults = self.__dict__.get("config", {}).get("user_defaults")
        if isinstance(user_defaults, dict):
            data["user_defaults"] = user_defaults
        try:
            CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[Config] Could not write {CONFIG_FILE.name}: {exc}")

    def _save_config_soon(self, delay_ms: int = 700):
        """Debounced save so slider drags do not hammer the disk."""
        if self._config_save_timer:
            self.after_cancel(self._config_save_timer)
        self._config_save_timer = self.after(delay_ms, self._save_config)

    def _restore_window_geometry(self):
        geom = self.config.get("window_geometry")
        if isinstance(geom, str) and geom.strip():
            try:
                self.geometry(geom)
            except Exception:
                pass

    def _update_param_labels(self):
        self.lbl_bg_val.configure(text=f"Background Volume: {int(self.bg_vol.get() * 100)}%")
        self.lbl_lufs_val.configure(text=f"Target Loudness: {self.lufs.get():.1f} LUFS")

    def _update_bg_label(self, val):
        self.lbl_bg_val.configure(text=f"Background Volume: {int(val * 100)}%")

    def _update_lufs_label(self, val):
        self.lbl_lufs_val.configure(text=f"Target Loudness: {val:.1f} LUFS")

    def _save_as_defaults(self):
        """Save current sliders, filters, and audio format as user defaults in config.json."""
        defaults = {
            "bg_vol": round(float(self.bg_vol.get()), 3),
            "lufs": round(float(self.lufs.get()), 2),
            "compressor": self.compressor.get(),
            "keep_original": bool(self.keep_original.get()),
            "dehum": bool(self.dehum.get()),
            "declick": bool(self.declick.get()),
            "soft_expander": bool(self.soft_expander.get()),
            "denoise_level": self.denoise_level.get(),
            "background_filter": self.background_filter.get(),
            "mix_mode": self.mix_mode.get(),
            "audio_codec": self.audio_codec,
            "audio_sample_rate": int(self.audio_sample_rate),
            "audio_bitrate": self.audio_bitrate,
        }
        if not isinstance(self.__dict__.get("config"), dict):
            self.config = {}
        self.config["user_defaults"] = defaults
        self._save_config()
        self._log(
            f"[Defaults] Saved custom defaults: BG={int(defaults['bg_vol']*100)}%, "
            f"LUFS={defaults['lufs']:.1f}, DeHum={'ON' if defaults['dehum'] else 'OFF'}, "
            f"DeClick={'ON' if defaults['declick'] else 'OFF'}, "
            f"DeNoise={defaults['denoise_level']}, BG Clean={defaults['background_filter']}"
        )

    def _reset_to_defaults(self):
        """Restore user-saved defaults (if present) or factory defaults."""
        saved = self.__dict__.get("config", {}).get("user_defaults")
        if isinstance(saved, dict):
            restored = ProcessingSettings.from_dict(
                saved,
                default_lufs=-14.7,
                default_soft_expander=False,
            )
            self.bg_vol.set(restored.bg_vol)
            self.lufs.set(restored.lufs)
            self.compressor.set(restored.compressor)
            self.keep_original.set(restored.keep_original)
            self.dehum.set(restored.dehum)
            self.declick.set(restored.declick)
            self.soft_expander.set(restored.soft_expander)
            dn = restored.denoise_level.value
            self.denoise_level.set(dn)
            self.denoise.set(dn != "Off")
            self.background_filter.set(restored.background_filter.value)
            mm = restored.mix_mode.value
            self.mix_mode.set(mm)
            if "audio_codec" in saved:
                self.audio_codec = restored.audio_codec
            if "audio_sample_rate" in saved:
                self.audio_sample_rate = restored.audio_sample_rate
            if "audio_bitrate" in saved:
                self.audio_bitrate = restored.audio_bitrate
            self.cached_mod_key = None
            self.cached_bg_key = None
            self._update_param_labels()
            self._log(
                f"[Defaults] Restored saved defaults: BG={int(self.bg_vol.get()*100)}%, "
                f"LUFS={self.lufs.get():.1f}, Mix={mm}, DeClick={'ON' if self.declick.get() else 'OFF'}, "
                f"DeNoise={dn}, BG Clean={self.background_filter.get()}"
            )
            self._save_config()
            return

        defaults = ProcessingSettings()
        self.bg_vol.set(defaults.bg_vol)
        self.lufs.set(defaults.lufs)
        self.compressor.set(defaults.compressor)
        self.keep_original.set(defaults.keep_original)
        self.dehum.set(defaults.dehum)
        self.declick.set(defaults.declick)
        self.soft_expander.set(defaults.soft_expander)
        self.denoise_level.set(defaults.denoise_level.value)
        self.denoise.set(defaults.denoise_level.value != "Off")
        self.background_filter.set(defaults.background_filter.value)
        self.mix_mode.set(defaults.mix_mode.value)
        self.audio_codec = defaults.audio_codec
        self.audio_sample_rate = defaults.audio_sample_rate
        self.audio_bitrate = defaults.audio_bitrate
        self.cached_mod_key = None
        self.cached_bg_key = None
        self._update_param_labels()
        self._log(
            f"[Defaults] Reset to defaults: BG Vol={int(defaults.bg_vol * 100)}%, "
            f"Loudness={defaults.lufs:.1f} LUFS, De-Hum={'ON' if defaults.dehum else 'OFF'}, "
            f"De-Noise={defaults.denoise_level.value}, BG Clean={defaults.background_filter.value}"
        )
        self._save_config()

    def _on_filter_changed(self):
        dh = self.dehum.get()
        dc = self.declick.get()
        se = self.soft_expander.get()
        dn_level = self.denoise_level.get()
        bg_flt = self.background_filter.get()
        mm = self.mix_mode.get()
        self.denoise.set(dn_level != "Off")
        self.cached_mod_key = None
        self.cached_bg_key = None
        self._log(f"[Audio Filters] Vocal: De-Hum={'ON' if dh else 'OFF'}, De-Click={'ON' if dc else 'OFF'}, SoftExp={'ON' if se else 'OFF'}, DeNoise={dn_level} | Background Clean: {bg_flt} | Mix: {mm}")
        self._save_config()

    def _current_geometry_string(self) -> str:
        try:
            return self.geometry()
        except Exception:
            return "940x920+100+100"

    def _valid_geometry(self, value):
        """Accept 'WxH+X+Y' only when it is a real, positioned window (1x1 = never mapped)."""
        if not isinstance(value, str):
            return None
        value = value.strip()
        if "+" not in value:
            return None
        try:
            w, h = (int(p) for p in value.partition("+")[0].split("x"))
        except ValueError:
            return None
        return value if w >= 80 and h >= 45 else None

    def _capture_float_geometry(self):
        if self.video_window is None:
            return None
        try:
            return self._valid_geometry(self.video_window.geometry())
        except Exception:
            return None

    def _open_audio_settings(self):
        """Output audio format window: codec, sample rate, bitrate. Saved to config.json."""
        open_audio_settings_dialog(self)

"""Behaviour mixins composed into the main GUI window.

The mixins only define methods (no ``__init__``), so they are composed
into ``PolishMovieAudioRepairGUI`` via multiple inheritance. All shared
constants come from :mod:`gui.constants`, so no mixin imports from
``app_gui`` (no circular imports).
"""
from .preview import PreviewPlayerMixin
from .settings import SettingsMixin
from .workers import ProcessingWorkerMixin

__all__ = ["SettingsMixin", "PreviewPlayerMixin", "ProcessingWorkerMixin"]

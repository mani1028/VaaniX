"""Telugu AI Speech Lab package."""

from __future__ import annotations

import os

__version__ = "0.2.3"


def _install_voices() -> None:
    """Download the Hima voices when this install only has Git LFS pointers."""
    if os.environ.get("VAANIX_NO_VOICE_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}:
        return
    try:
        from telugu_speech.tts.voices import _WEIGHT_MARKER, _usable_weight, ensure_voice_weights, pack_dir
    except Exception:
        return
    folder = pack_dir(None)
    if _usable_weight(folder / _WEIGHT_MARKER):
        return
    ensure_voice_weights()


_install_voices()

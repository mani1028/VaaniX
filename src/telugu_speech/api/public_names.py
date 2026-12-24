"""Neutral public names for API responses.

The installed voice engine and its pack folder keep their upstream names
internally (module names, engine ids, paths) so loading keeps working.
Responses shown to callers use VaaniX names instead.
"""

from __future__ import annotations

PUBLIC_TTS_ENGINE = "vaani-tts-nano"
PUBLIC_VOICE_PACK = "vaanix-voices"

_REPLACEMENTS = (
    ("lite/models/hima-tts-nano-te", "the VaaniX voice pack"),
    ("hima-tts-nano-te", PUBLIC_VOICE_PACK),
    ("hima-onnx-int8", PUBLIC_TTS_ENGINE),
    ("vaani-tts-hima", PUBLIC_TTS_ENGINE),
    ("hima-nano", PUBLIC_TTS_ENGINE),
)


def public_engine(name: object) -> str:
    """Map an internal engine/backend label to its public VaaniX name.

    hima-onnx-int8:Sravani becomes vaani-tts-nano:Sravani.
    """
    text = str(name)
    if "hima" not in text.lower():
        return text
    if ":" in text:
        _engine, _sep, speaker = text.partition(":")
        return f"{PUBLIC_TTS_ENGINE}:{speaker}"
    return PUBLIC_TTS_ENGINE


def public_model(name: object) -> str:
    """Map a model id shown in catalogues/headers to a neutral VaaniX name."""
    text = str(name)
    if "hima" in text.lower():
        return PUBLIC_TTS_ENGINE
    return text


def public_text(text: object) -> str:
    """Replace upstream pack paths/names inside a user-facing string."""
    value = str(text)
    for old, new in _REPLACEMENTS:
        lowered = value.lower()
        start = 0
        while True:
            index = lowered.find(old, start)
            if index < 0:
                break
            value = value[:index] + new + value[index + len(old):]
            lowered = value.lower()
            start = index + len(new)
    return value


def public_payload(value: object) -> object:
    """Recursively apply public_text to every string in a JSON-like payload."""
    if isinstance(value, str):
        return public_text(value)
    if isinstance(value, dict):
        return {public_text(k) if isinstance(k, str) else k: public_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [public_payload(v) for v in value]
    if isinstance(value, tuple):
        return [public_payload(v) for v in value]
    return value

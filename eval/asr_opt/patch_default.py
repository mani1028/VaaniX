from pathlib import Path

p = Path("src/telugu_speech/asr/indicconformer_onnx.py")
s = p.read_text()
if "class AccurateWithMicroFallback" not in s:
    s = s.rstrip() + '''


MICRO_MODEL_ALIASES = frozenset(
    {"micro", "lite", "low-memory", "low_memory", "vaani-asr-small", "vaani-asr", "telugu-asr-micro"}
)


def is_micro_model_name(name: str | None) -> bool:
    """True for names that select the low-memory faster-whisper micro recognizer."""
    if not name:
        return False
    value = name.strip().lower().rstrip("/")
    return value in MICRO_MODEL_ALIASES or value.endswith("models/telugu-asr-micro")


class AccurateWithMicroFallback(IndicConformerOnnxBackend):
    """Accurate backend that falls back to the micro recognizer if it cannot load.

    Used when accurate is the server default. If the accurate model is not
    cached and cannot be downloaded (offline, no network) or fails to load,
    transcription continues on the micro recognizer instead of failing.
    After a failure the accurate model is retried only after a cooldown, so
    an offline server does not retry a download on every request.
    """

    RETRY_AFTER_SECS = 300.0

    def __init__(self, micro_model: str = "models/telugu-asr-micro", **kwargs) -> None:
        super().__init__(**kwargs)
        self.name = "indicconformer-onnx:te-int8 (falls back to micro)"
        self.micro_model = micro_model
        self._micro = None
        self._fallback_since: float | None = None
        self._fallback_reason: str | None = None
        self._state_lock = threading.RLock()

    @property
    def using_fallback(self) -> bool:
        return self._fallback_since is not None

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def _micro_backend(self):
        if self._micro is None:
            from telugu_speech.asr.infer import FasterWhisperBackend

            self._micro = FasterWhisperBackend(self.micro_model)
        return self._micro

    def _accurate_usable(self) -> bool:
        import time

        with self._state_lock:
            if self._fallback_since is None:
                return True
            if time.monotonic() - self._fallback_since < self.RETRY_AFTER_SECS:
                return False
            self._fallback_since = None
            self._session = None
            return True

    def _mark_fallback(self, exc: Exception) -> None:
        import logging
        import time

        with self._state_lock:
            self._fallback_since = time.monotonic()
            self._fallback_reason = str(exc)
            self._session = None
        logging.getLogger("vaani").warning(
            "accurate ASR unavailable (%s); using the micro recognizer instead", exc
        )

    def _should_fallback(self, exc: Exception) -> bool:
        return isinstance(exc, (ModelUnavailable, ValueError, OSError)) or "onnxruntime" in type(exc).__module__

    def transcribe_with_segments(self, audio_path: Path) -> list[TranscribedSegment]:
        if self._accurate_usable():
            try:
                self._load()
                return super().transcribe_with_segments(audio_path)
            except Exception as exc:
                if not self._should_fallback(exc):
                    raise
                self._mark_fallback(exc)
        micro = self._micro_backend()
        if hasattr(micro, "transcribe_with_segments"):
            return micro.transcribe_with_segments(Path(audio_path))
        text = micro.transcribe(Path(audio_path))
        return [TranscribedSegment(text=text, start=0.0, end=0.0, quality=None)] if text else []

    def transcribe(self, audio_path: Path) -> str:
        if self._accurate_usable():
            try:
                self._load()
                return super().transcribe(audio_path)
            except Exception as exc:
                if not self._should_fallback(exc):
                    raise
                self._mark_fallback(exc)
        return self._micro_backend().transcribe(Path(audio_path))
'''
    p.write_text(s + "\n")
    print("wrapper added")

p = Path("src/telugu_speech/api/main.py")
s = p.read_text()
old = """    if is_accurate_model_name(chosen.whisper_model) or chosen.asr_backend == "indicconformer_onnx":
        app.state.asr_backend = IndicConformerOnnxBackend()
"""
new = """    # Default ASR: accurate (IndicConformer ONNX int8) with automatic fallback
    # to micro when the accurate model cannot be downloaded or loaded.
    # VAANI_ASR_MODEL=micro (or the micro model path) keeps the low-memory
    # micro recognizer. An explicit VAANI_ASR_MODEL=accurate uses accurate
    # without fallback.
    requested_asr = (os.environ.get("VAANI_ASR_MODEL") or os.environ.get("TELUGU_WHISPER_MODEL") or "").strip()
    if is_accurate_model_name(chosen.whisper_model) or chosen.asr_backend == "indicconformer_onnx":
        app.state.asr_backend = IndicConformerOnnxBackend()
    elif not requested_asr and chosen.asr_backend == "faster_whisper":
        app.state.asr_backend = AccurateWithMicroFallback()
"""
if "AccurateWithMicroFallback()" not in s:
    assert old in s
    s = s.replace(old, new, 1)
    s = s.replace(
        "from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, is_accurate_model_name",
        "from telugu_speech.asr.indicconformer_onnx import (\n    AccurateWithMicroFallback,\n    IndicConformerOnnxBackend,\n    is_accurate_model_name,\n)",
        1,
    )
    p.write_text(s)
    print("main patched")

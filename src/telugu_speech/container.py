"""Prepare mounted or cached models and start the VaaniX container."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _warn(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main() -> None:
    command = sys.argv[1:]
    if not command:
        raise SystemExit("error: no container command was given")
    if os.environ.get("VAANI_TTS_PACK"):
        raise SystemExit("error: VAANI_TTS_PACK is not supported. Mount the voice pack at lite/models/vaanix-voice-te.")

    if os.environ.get("VAANI_ASR_MODEL"):
        os.environ["TELUGU_WHISPER_MODEL"] = os.environ["VAANI_ASR_MODEL"]

    offline = os.environ.get("VAANI_OFFLINE") == "1"
    if offline:
        os.environ["VAANIX_NO_VOICE_DOWNLOAD"] = "1"
    previous = os.environ.get("VAANIX_NO_VOICE_DOWNLOAD")
    os.environ["VAANIX_NO_VOICE_DOWNLOAD"] = "1"

    from telugu_speech.tts import voices

    if previous is None:
        os.environ.pop("VAANIX_NO_VOICE_DOWNLOAD", None)
    else:
        os.environ["VAANIX_NO_VOICE_DOWNLOAD"] = previous

    cache = Path(os.environ.get("VAANI_CACHE_DIR", "/home/vaani/.cache/vaani"))
    cache.mkdir(parents=True, exist_ok=True)
    app = Path.cwd()
    for directory in (app / "models", app / "lite" / "models"):
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)

    asr = app / "models" / "telugu-asr-micro"
    if (cache / "telugu-asr-micro").is_dir() and not asr.exists():
        try:
            asr.symlink_to(cache / "telugu-asr-micro", target_is_directory=True)
        except OSError:
            pass  # Read-only mount.

    tts = app / voices.PACK
    candidates = [
        tts,
        app / voices.LEGACY_PACK,
        cache / voices.PACK.name,
        cache / voices.LEGACY_PACK_NAME,
        voices._bundled_pack(),
        voices._voice_cache(),
    ]
    selected = next((p for p in candidates if voices._usable_weight(p / voices._WEIGHT_MARKER)), None)
    disabled = os.environ.get("VAANIX_NO_VOICE_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}
    if selected is None:
        if disabled:
            raise SystemExit(f"error: voice pack missing. Mount it at {tts} or {cache / voices.PACK.name}.")
        _warn("Voice pack missing; downloading it into the cache volume...")
        if not os.environ.get("VAANIX_VOICE_DIR", "").strip():
            os.environ["VAANIX_VOICE_DIR"] = str(cache / voices.PACK.name)
        from telugu_speech.asr.infer import ModelUnavailable

        try:
            selected = voices.ensure_voice_weights()
        except ModelUnavailable as exc:
            raise SystemExit(f"error: {exc}") from exc

    if selected != tts and not tts.exists() and not tts.is_symlink():
        try:
            tts.symlink_to(selected, target_is_directory=True)
        except OSError:
            pass  # Read-only mount; the application still looks for legacy packs.

    selected_asr = os.environ.get("VAANI_ASR_MODEL") or os.environ.get("TELUGU_WHISPER_MODEL")
    selected_key = (selected_asr or "").strip().lower()
    accurate_names = {"accurate", "vaani-asr-accurate", "telugu-asr-accurate", "indicconformer-onnx"}
    micro_names = {"micro", "lite", "low-memory", "low_memory", "telugu-asr-micro", "vaani-asr-small", "vaani-asr"}
    # Default (unset) and "accurate" use the accurate model, which downloads
    # lazily on first transcription into the cache volume. Only the explicit
    # low-memory micro setting needs the micro directory at startup.
    wants_accurate = (not selected_key) or selected_key in accurate_names
    if selected_key in micro_names:
        selected_asr = str(asr)
    elif selected_asr and not Path(selected_asr).is_absolute():
        selected_asr = str(app / selected_asr)
    if wants_accurate:
        cache_accurate = cache / "telugu-asr-accurate"
        if (cache_accurate / "model.int8.onnx").is_file():
            pass  # cached from an earlier start
        elif os.environ.get("VAANI_OFFLINE") == "1":
            if Path(asr).is_dir():
                if selected_key:
                    _warn("warning: accurate ASR model is not cached and VAANI_OFFLINE=1; transcription stays unavailable until the model is cached.")
                else:
                    _warn("warning: accurate ASR model is not cached and VAANI_OFFLINE=1; transcription falls back to the micro recognizer.")
            else:
                _warn("warning: accurate ASR model is not cached, VAANI_OFFLINE=1 and no micro recognizer is mounted; transcription stays unavailable.")
    elif not Path(selected_asr or asr).is_dir():
        message = f"no speech recognizer at {selected_asr or asr}"
        if os.environ.get("VAANI_REQUIRE_ASR") == "1":
            raise SystemExit(f"error: {message} (or {cache / 'telugu-asr-micro'}).")
        _warn(f"warning: {message}. Text to speech works; transcription stays unavailable until you mount one.")

    # Containers listen on all interfaces: require a key unless the caller
    # explicitly allows unauthenticated access.
    if not os.environ.get("TELUGU_SPEECH_AUTH", "").strip():
        os.environ["TELUGU_SPEECH_AUTH"] = "required"
    if not os.environ.get("TELUGU_API_KEYS") and os.environ["TELUGU_SPEECH_AUTH"] != "local_open":
        _warn("warning: TELUGU_API_KEYS is empty; protected routes will return 503 to remote callers until keys are set.")

    os.execvp(command[0], command)


if __name__ == "__main__":
    main()

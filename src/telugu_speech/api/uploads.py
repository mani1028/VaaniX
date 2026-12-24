"""Shared audio upload checks (WAV and browser/mobile container formats)."""

from __future__ import annotations

from pathlib import Path
import wave

from fastapi import HTTPException, UploadFile

MAX_NAME_LENGTH = 200
SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".webm", ".flac", ".ogg"}
)


class UnreadableWav(ValueError):
    """The upload is named like a WAV (or audio file) but the bytes are unreadable or truncated."""


class UnreadableAudio(UnreadableWav):
    """The uploaded audio container is corrupt, truncated, or has no decodable audio stream."""


async def read_wav_upload(audio: UploadFile, max_bytes: int) -> bytes:
    payload = await audio.read()
    if len(payload) == 0:
        raise HTTPException(status_code=400, detail={"code": "invalid_audio", "message": "Upload a non-empty WAV file."})
    if len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail={"code": "upload_rejected", "message": "Audio exceeds the upload limit."})
    filename = Path(audio.filename or "audio.wav").name
    if not filename or len(filename) > MAX_NAME_LENGTH or not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail={"code": "invalid_audio", "message": "Upload a WAV file."})
    return payload


async def read_audio_upload(audio: UploadFile, max_bytes: int) -> tuple[bytes, str]:
    """Read an audio upload in any supported format (WAV, WebM, OGG, M4A, MP3, FLAC, etc.)."""
    payload = await audio.read()
    if len(payload) == 0:
        raise HTTPException(status_code=400, detail={"code": "invalid_audio", "message": "Upload a non-empty audio file."})
    if len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail={"code": "upload_rejected", "message": "Audio exceeds the upload limit."})
    filename = Path(audio.filename or "audio.wav").name
    suffix = Path(filename).suffix.lower()
    if not filename or len(filename) > MAX_NAME_LENGTH or suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "invalid_audio",
                "message": "Upload a supported audio file (wav, webm, ogg, m4a, mp3, flac, mp4, mpeg, mpga).",
            },
        )
    return payload, filename


def require_readable_wav(path: Path) -> None:
    """Validate WAV header AND verify the audio payload is not empty or severely truncated."""
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            framerate = handle.getframerate()
            sampwidth = handle.getsampwidth()
            nframes = handle.getnframes()
            if channels < 1 or framerate <= 0 or sampwidth not in {1, 2, 3, 4}:
                raise wave.Error("invalid wav parameters")
            if nframes <= 0:
                raise wave.Error("empty wav")
            frame_bytes = channels * sampwidth
            expected_bytes = nframes * frame_bytes
            sample = handle.readframes(nframes)
            if len(sample) < frame_bytes:
                raise wave.Error("truncated wav: no audio frames present")
            if expected_bytes > 0 and len(sample) < int(expected_bytes * 0.5):
                raise wave.Error("truncated wav: audio data cut off before declared length")
    except (wave.Error, EOFError, OSError) as exc:
        raise UnreadableWav("Upload a readable WAV file.") from exc


def require_readable_audio(path: Path) -> None:
    """Validate any supported audio file (WAV via wave, others via PyAV)."""
    if path.suffix.lower() == ".wav":
        require_readable_wav(path)
        return
    try:
        import av  # type: ignore[import-untyped]
    except ImportError as exc:
        raise UnreadableAudio("Non-WAV audio validation requires PyAV (av<19).") from exc
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise UnreadableAudio("Audio file contains no audio stream.")
            decoded_any = False
            for frame in container.decode(audio=0):
                if getattr(frame, "samples", 0) > 0:
                    decoded_any = True
                    break
            if not decoded_any:
                raise UnreadableAudio("Audio file contains no decodable audio frames.")
    except UnreadableAudio:
        raise
    except Exception as exc:
        raise UnreadableAudio("Upload a readable, complete audio file.") from exc

"""Shared audio upload checks (WAV and browser/mobile container formats)."""

from __future__ import annotations

from pathlib import Path
import wave

from fastapi import HTTPException, UploadFile

MAX_NAME_LENGTH = 200
SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".webm", ".flac", ".ogg", ".opus"}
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
                "message": "Upload a supported audio file (wav, webm, ogg, opus, m4a, mp3, flac, mp4, mpeg, mpga).",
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


def _require_readable_via_pyav(path: Path, *, wav_error: bool = False) -> None:
    try:
        import av  # type: ignore[import-untyped]
    except ImportError as exc:
        if wav_error:
            raise UnreadableWav("Upload a readable WAV file.") from exc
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
        if wav_error:
            raise UnreadableWav("Upload a readable WAV file.")
        raise
    except Exception as exc:
        if wav_error:
            raise UnreadableWav("Upload a readable WAV file.") from exc
        raise UnreadableAudio("Upload a readable, complete audio file.") from exc


_CONTENT_SUFFIXES = (
    (b"RIFF", ".wav"),
    (b"RF64", ".wav"),
    (b"fLaC", ".flac"),
    (b"OggS", ".ogg"),
    (b"ID3", ".mp3"),
    (b"FORM", ".aiff"),
)


def sniff_audio_suffix(path: Path) -> str | None:
    """Guess the container from the first bytes, ignoring the file name. None if unknown."""
    try:
        with path.open("rb") as handle:
            head = handle.read(12)
    except OSError:
        return None
    for magic, suffix in _CONTENT_SUFFIXES:
        if head.startswith(magic):
            if magic == b"RIFF" and head[8:12] != b"WAVE":
                continue
            return suffix
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return ".m4a"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        return ".mp3"
    return None


def content_named_path(path: Path) -> Path:
    """Return a path whose suffix matches the file content, renaming inside the same temp dir if needed.

    Browsers and apps sometimes upload an MP3 or WebM recording as "clip.wav".
    Decoders that pick a format by extension would reject it, so the stored
    temp file gets the suffix of its actual content.
    """
    detected = sniff_audio_suffix(path)
    if detected is None:
        return path
    suffix = path.suffix.lower()
    same = {".ogg", ".opus"} if detected == ".ogg" else {".m4a", ".mp4"} if detected == ".m4a" else {detected}
    if suffix in same:
        return path
    renamed = path.with_name(path.stem + ".content" + detected)
    path.rename(renamed)
    return renamed


def require_readable_audio(path: Path) -> None:
    """Validate any supported audio file (PCM WAV via wave, float/extensible WAV and others via PyAV)."""
    detected = sniff_audio_suffix(path)
    looks_like_wav = detected == ".wav" if detected is not None else path.suffix.lower() == ".wav"
    if looks_like_wav:
        try:
            require_readable_wav(path)
            return
        except UnreadableWav as exc:
            # Python's stdlib wave module only handles uncompressed PCM (format tag 1).
            # IEEE float32 (tag 3), a-law/u-law, and extensible WAVs are valid and
            # widely produced by browsers and datasets like FLEURS; validate those via PyAV.
            cause = exc.__cause__
            if isinstance(cause, wave.Error) and "unknown format" in str(cause).lower():
                _require_readable_via_pyav(path, wav_error=True)
                return
            raise
    _require_readable_via_pyav(path)

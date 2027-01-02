"""Telugu voices that stay clean enough to play.

The Hima pack's extra middle seed carried a noise floor about ten times louder
than the trained speakers, so it is not offered.

v2 Part 1 (2026-11-21): this file is UNCHANGED in behaviour — every function
below keeps its original signature and return value. What was added is a
registry layer on top: ``backend_for_voice()`` and ``list_installed_voices()``
first consult the core voice registry (``core/registry.py``), so a voice
pack plugged in as a folder + ``manifest.yaml`` with a non-Hima engine
(Piper, ONNX-VITS) works with no code change. Hima voices (Srinivas /
Sravani) take the original path exactly as before, including the shared
int8 pack, speaker names, seed 0, 24 kHz, and ``conversational`` only.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from pathlib import Path

from telugu_speech.asr.infer import ModelUnavailable

log = logging.getLogger("vaani.tts.voices")


def _say(message: str, *args: object) -> None:
    """Log progress and also show it on the terminal when nothing configures logging."""
    import sys

    log.info(message, *args)
    if not logging.getLogger("vaani").hasHandlers() and not logging.getLogger().hasHandlers():
        print("vaanix: " + (message % args if args else message), file=sys.stderr, flush=True)

PACK = Path("lite/models/vaanix-voice-te")
# Older checkouts and caches used this folder name; still read it.
LEGACY_PACK_NAME = "hima-tts-nano-te"
LEGACY_PACK = Path("lite/models") / LEGACY_PACK_NAME
SAMPLE_DIR = Path("lite/voices/samples")
DOWNLOAD_ID = "vaanix-voice-te"
ENGINE_ID = "vaanix-voice-onnx-int8"
VOICES = {
    "telugu_srinivas": {
        "speaker": "Srinivas",
        "seed": 0,
        "gender": "male",
        "sample": "srinivas.wav",
        "note": "Deep trained male, about 100 to 115 Hz.",
    },
    "telugu_sravani": {
        "speaker": "Sravani",
        "seed": 0,
        "gender": "female",
        "sample": "sravani.wav",
        "note": "Trained female, about 185 to 225 Hz.",
    },
}

# v2: the registry is the source of truth for plugged-in voices; the
# dict above stays as the legacy fallback for the two shipped Hima voices.
DEFAULT_VOICE = "telugu_sravani"


def cpu_threads() -> int:
    raw = os.environ.get("TELUGU_CPU_THREADS", "2")
    try:
        threads = int(raw)
    except ValueError:
        return 2
    return min(4, max(1, threads))


def _pack_bytes(base: Path) -> int | None:
    path = pack_dir(base if base != Path(".") else None)
    if not path.is_dir():
        return None
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _bundled_pack() -> Path:
    folder = Path(__file__).resolve().parents[1] / "_voices"
    current = folder / PACK.name
    legacy = folder / LEGACY_PACK_NAME
    if not _usable_weight(current / _WEIGHT_MARKER) and _usable_weight(legacy / _WEIGHT_MARKER):
        return legacy
    return current


def _bundled_samples() -> Path:
    return Path(__file__).resolve().parents[1] / "_voices" / "samples"


def _choose_pack(base: Path) -> Path:
    current = base / PACK
    legacy = base / LEGACY_PACK
    if not _usable_weight(current / _WEIGHT_MARKER) and _usable_weight(legacy / _WEIGHT_MARKER):
        return legacy
    return current


def pack_dir(root: Path | None = None) -> Path:
    """Voice folder.

    Order: an explicit ``root``; ``VAANI_VOICE_DIR`` (or the older
    ``VAANIX_VOICE_DIR``); a project checkout (``lite/models/vaanix-voice-te``);
    voices bundled in an older wheel; the user cache (including the older
    folder name). When none of them has the files, the checkout path is
    returned and the first speech call downloads the voices into the cache.
    """
    if root is not None:
        return _choose_pack(root)
    marker = _WEIGHT_MARKER
    explicit = _explicit_voice_dir()
    if explicit is not None and _usable_weight(explicit / marker):
        return explicit
    chosen = _choose_pack(Path("."))
    if _usable_weight(chosen / marker):
        return chosen
    bundled = _bundled_pack()
    if _usable_weight(bundled / marker):
        return bundled
    cached = _voice_cache()
    if _usable_weight(cached / marker):
        return cached
    if explicit is not None:
        return explicit
    return chosen


def sample_dir(root: Path | None = None) -> Path:
    if root is not None:
        return root / SAMPLE_DIR
    local = Path(".") / SAMPLE_DIR
    if local.is_dir():
        return local
    bundled = _bundled_samples()
    if bundled.is_dir():
        return bundled
    return local


_WEIGHT_MARKER = Path("onnx") / "voices" / "step_int8.onnx"
# Files the speech engine needs. onnx/base is the graph used when no speaker
# is named; it is part of the download so that path keeps working.
_REQUIRED_FILES = (
    "hima_onnx/__init__.py",
    "text/normalize.py",
    "text/indic_languages.py",
    "tokenizer.model",
    "prefix.safetensors",
    "voices/voices.json",
    "voices/voices.safetensors",
    "onnx/decoder_int8.onnx",
    "onnx/voices/frame_int8.onnx",
    "onnx/voices/step_int8.onnx",
)

# Voice pack published as a GitHub release asset (see scripts/build_voice_pack.py).
VOICE_PACK_TAG = "voices-v1"
VOICE_PACK_FILENAME = "vaanix-voice-te.tar.gz"
DEFAULT_VOICE_URL = (
    "https://github.com/mani1028/VaaniX/releases/download/"
    f"{VOICE_PACK_TAG}/{VOICE_PACK_FILENAME}"
)
VOICE_PACK_SHA256 = "ee7d234a280565959c72c7dc85577b65860f8caf78bdb80e366f9fa12a11b16f"
VOICE_PACK_DOWNLOAD_MB = 139


# Kept for the release workflow, which copies these files when needed.
_WEIGHT_FILES = (
    "config.yaml",
    "prefix.safetensors",
    "tokenizer.model",
    "requirements.txt",
    "hima_onnx/__init__.py",
    "text/indic_languages.py",
    "text/normalize.py",
    "voices/voices.json",
    "voices/voices.safetensors",
    "onnx/decoder_int8.onnx",
    "onnx/voices/frame_int8.onnx",
    "onnx/voices/step_int8.onnx",
)


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    try:
        head = path.read_bytes()[:80]
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def _usable_weight(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0 and not _is_lfs_pointer(path)


def _explicit_voice_dir() -> Path | None:
    for name in ("VAANI_VOICE_DIR", "VAANIX_VOICE_DIR"):
        value = os.environ.get(name, "").strip()
        if value:
            return Path(value).expanduser()
    return None


def _cache_root() -> Path:
    override = os.environ.get("VAANI_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "vaanix"


def _voice_cache() -> Path:
    """Where downloaded voices live (or the explicit voice folder)."""
    explicit = _explicit_voice_dir()
    if explicit is not None:
        return explicit
    base = _cache_root()
    current = base / PACK.name
    legacy = base / LEGACY_PACK_NAME
    if not _usable_weight(current / _WEIGHT_MARKER) and _usable_weight(legacy / _WEIGHT_MARKER):
        return legacy
    # Older releases downloaded into ~/.cache/vaanix even when VAANI_CACHE_DIR was set.
    old = Path.home() / ".cache" / "vaanix" / LEGACY_PACK_NAME
    if not _usable_weight(current / _WEIGHT_MARKER) and _usable_weight(old / _WEIGHT_MARKER):
        return old
    return current


def _download_disabled() -> str | None:
    if os.environ.get("VAANI_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return "VAANI_OFFLINE is set"
    if os.environ.get("VAANIX_NO_VOICE_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}:
        return "VAANIX_NO_VOICE_DOWNLOAD is set"
    return None


def _pack_complete(folder: Path) -> bool:
    return all(_usable_weight(folder / name) for name in _REQUIRED_FILES)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _DirLock:
    """A lock that works across processes and threads (atomic mkdir)."""

    def __init__(self, path: Path, timeout: float = 1800.0) -> None:
        self.path = path
        self.timeout = timeout

    def __enter__(self) -> "_DirLock":
        import time

        deadline = time.monotonic() + self.timeout
        waited = False
        while True:
            try:
                self.path.mkdir(parents=False)
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    continue
                if age > 3600:  # left behind by a crashed process
                    try:
                        self.path.rmdir()
                    except OSError:
                        pass
                    continue
                if not waited:
                    _say("waiting for another VaaniX process to finish downloading the voices")
                    waited = True
                if time.monotonic() > deadline:
                    raise ModelUnavailable(
                        f"Timed out waiting for the voice download lock {self.path}. "
                        "If no other VaaniX process is running, delete that folder."
                    )
                time.sleep(0.5)

    def __exit__(self, *exc: object) -> None:
        try:
            self.path.rmdir()
        except OSError:
            pass


def _safe_extract(archive: Path, dest: Path) -> None:
    import tarfile

    dest = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            target = (dest / name).resolve()
            if name.startswith("/") or (target != dest and dest not in target.parents):
                raise ModelUnavailable(f"Voice archive has an unsafe path: {name}")
            if not (member.isfile() or member.isdir()):
                raise ModelUnavailable(f"Voice archive has an unsupported entry: {name}")
        try:
            tar.extractall(dest, filter="data")  # Python 3.11.4+
        except TypeError:
            tar.extractall(dest)


def download_voice_pack(dest: Path | None = None, url: str | None = None, force: bool = False) -> Path:
    """Download, check and unpack the voice pack into ``dest`` (default: the cache).

    The archive is checked against its SHA-256 and unpacked into a temporary
    folder that is renamed into place only when complete, so a failed or
    interrupted download never leaves a half-installed pack.
    """
    import shutil
    import tempfile
    import time

    dest = Path(dest) if dest is not None else _voice_cache()
    if not force and _pack_complete(dest):
        return dest
    reason = _download_disabled()
    custom_url = url or os.environ.get("VAANI_VOICE_URL", "").strip()
    url = custom_url or DEFAULT_VOICE_URL
    expected = os.environ.get("VAANI_VOICE_SHA256", "").strip().lower() or VOICE_PACK_SHA256
    if reason:
        raise ModelUnavailable(
            f"The VaaniX voices are not installed and cannot be downloaded because {reason}. "
            "Connect to the internet and run `vaanix download-voices`, or copy the voice pack "
            "folder and point VAANI_VOICE_DIR at it."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock = dest.parent / f".{dest.name}.download-lock"
    with _DirLock(lock):
        if not force and _pack_complete(dest):
            return dest
        work = Path(tempfile.mkdtemp(prefix=f".{dest.name}.download-", dir=dest.parent))
        archive = work / VOICE_PACK_FILENAME
        try:
            _say("Downloading the VaaniX voices (about %s MB) from %s", VOICE_PACK_DOWNLOAD_MB, url)
            request = urllib.request.Request(url, headers={"User-Agent": "vaanix"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as out:
                    total = int(response.headers.get("Content-Length") or 0)
                    done = 0
                    step = max(total // 10, 8 * 1024 * 1024)
                    next_report = step
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if done >= next_report:
                            if total:
                                _say("voice download %d%% (%d of %d MB)", done * 100 // total, done >> 20, total >> 20)
                            else:
                                _say("voice download %d MB", done >> 20)
                            next_report += step
            except OSError as exc:
                raise ModelUnavailable(
                    f"Could not download the VaaniX voices from {url} ({exc}). "
                    "Check the internet connection, or run `vaanix download-voices` later. "
                    "Offline computers can copy the voice pack and set VAANI_VOICE_DIR."
                ) from exc
            actual = _sha256(archive)
            if actual != expected:
                raise ModelUnavailable(
                    f"The downloaded voice pack failed its checksum check (expected {expected[:12]}..., "
                    f"got {actual[:12]}...). Nothing was installed; try again."
                )
            unpacked = work / "unpacked"
            unpacked.mkdir()
            _safe_extract(archive, unpacked)
            source = unpacked / PACK.name
            if not source.is_dir():
                source = unpacked
            if not _pack_complete(source):
                raise ModelUnavailable("The downloaded voice pack is incomplete. Nothing was installed.")
            if dest.exists() or dest.is_symlink():
                old = dest.parent / f".{dest.name}.old-{os.getpid()}-{int(time.time())}"
                dest.rename(old)
                if old.is_symlink() or old.is_file():
                    old.unlink()
                else:
                    shutil.rmtree(old, ignore_errors=True)
            source.rename(dest)
            _say("VaaniX voices installed in %s", dest)
            return dest
        finally:
            shutil.rmtree(work, ignore_errors=True)


def ensure_voice_weights() -> Path:
    """Return a folder with the voice files, downloading them on first use."""
    folder = pack_dir(None)
    if _usable_weight(folder / _WEIGHT_MARKER):
        return folder
    return download_voice_pack(_voice_cache())


def pack_ready(root: Path | None = None) -> bool:
    path = pack_dir(root)
    marker = path / _WEIGHT_MARKER
    return _usable_weight(marker) and (path / "voices" / "voices.json").is_file() and not _is_lfs_pointer(path / "voices" / "voices.json")


SUPPORTED_STYLES = frozenset({"conversational"})


def sample_names() -> set[str]:
    return {spec["sample"] for spec in VOICES.values()}


def _marker(root: Path) -> dict[str, object]:
    path = root / "voice_pack.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def selected_voices(root: Path | None = None) -> frozenset[str] | None:
    """Voices a downloaded folder may speak. None means every installed voice."""
    payload = _marker(root or Path("."))
    listed = payload.get("voices")
    if isinstance(listed, list):
        chosen = [item for item in listed if isinstance(item, str) and item in VOICES]
        if chosen:
            return frozenset(chosen)
    voice = str(payload.get("voice", ""))
    if voice in VOICES:
        return frozenset(VOICES)
    return None


def is_known_voice(voice: str, root: Path | None = None) -> bool:
    if voice not in VOICES:
        return _registry_has(voice)
    allowed = selected_voices(root)
    return allowed is None or voice in allowed


def list_installed_voices(root: Path | None = None) -> list[dict[str, object]]:
    base = root or Path(".")
    allowed = selected_voices(base)
    ready = pack_ready(root)
    weights = pack_dir(root)
    sample_root = sample_dir(root)
    voices: list[dict[str, object]] = []
    # v2: registry packs first (plugged-in voices, any engine).
    for pack in _registry_packs():
        if pack.id in VOICES:
            continue  # shipped Hima voices are listed below, unchanged
        voices.append(
            {
                "id": pack.id,
                "name": pack.name,
                "speaker": pack.name,
                "language": pack.language,
                "accent": "unlabeled",
                "tier": "registry",
                "gender": pack.gender,
                "styles": ["conversational"],
                "license": pack.licence,
                "backend": pack.engine,
                "model_path": str(pack.model_path),
                "model_version": pack.version,
                "size_bytes": pack.model_path.stat().st_size if pack.model_path.is_file() else None,
                "compatibility": [pack.engine],
                "available": pack.model_path.is_file() and pack.config_path.is_file(),
                "shared_weights": False,
                "download_id": None,
                "samples": [],
                "note": "Voice pack registered in the voice registry.",
                "paths": [str(pack.pack_dir)],
            }
        )
    for voice_id, spec in VOICES.items():
        if allowed is not None and voice_id not in allowed:
            continue
        sample = spec["sample"]
        voices.append(
            {
                "id": voice_id,
                "name": spec["speaker"],
                "speaker": spec["speaker"] or voice_id.removeprefix("telugu_"),
                "language": "te",
                "accent": "unlabeled",
                "tier": "lite",
                "gender": spec["gender"],
                "styles": ["conversational"],
                "license": "other (see lite/models/vaanix-voice-te/README.md)",
                "backend": ENGINE_ID,
                "model_path": str(weights),
                "model_version": "int8",
                "size_bytes": _pack_bytes(base),
                "compatibility": [ENGINE_ID],
                "available": ready,
                "shared_weights": True,
                "download_id": DOWNLOAD_ID,
                "samples": [sample] if (sample_root / sample).is_file() else [],
                "note": spec["note"] + " Both default voices share this one int8 pack. Not a Grok or Sarvam voice.",
                "paths": [str(weights)],
            }
        )
    return voices


_DECODE_CHUNK_FRAMES = 56
_DECODE_OVERLAP_FRAMES = 8
_SAMPLES_PER_FRAME = 1920  # 24000 Hz / 12.5 fps


def _build_low_memory_onnx_tts(root: Path, threads: int) -> object:
    """Build OnnxTTS with bounded decoder memory and chunked overlap-add decode.

    The codec decoder (decoder_int8.onnx) uses self-attention whose intermediate
    tensors grow quadratically with frame count, and ONNX Runtime's default
    BFCArena retains peak dynamic-shape buffers indefinitely. Disabling the CPU
    arena/mem_pattern on the decoder session and decoding long sequences in
    overlapping 56-frame windows keeps peak memory flat without changing short
    outputs or perceptible audio quality (~30 dB SNR vs unchunked).
    """
    import sys

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        import numpy as np
        import onnxruntime as ort
        from hima_onnx import OnnxTTS
    except Exception as exc:
        raise ModelUnavailable(
            "The voice pack needs onnxruntime, numpy, safetensors, sentencepiece, and pyyaml."
        ) from exc

    class _LowMemoryOnnxTTS(OnnxTTS):
        def _session(self, path):
            so = ort.SessionOptions()
            so.intra_op_num_threads = self._threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            is_decoder = os.path.basename(path).startswith("decoder")
            if is_decoder:
                so.enable_cpu_mem_arena = False
                so.enable_mem_pattern = False
                so.enable_mem_reuse = True
            return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

        def decode(self, frames):
            n = len(frames)
            if n == 0:
                return np.zeros(0, np.float32)
            if n <= _DECODE_CHUNK_FRAMES:
                return super().decode(frames)
            hop = _DECODE_CHUNK_FRAMES - _DECODE_OVERLAP_FRAMES
            out = np.zeros(n * _SAMPLES_PER_FRAME, dtype=np.float32)
            weight = np.zeros(n * _SAMPLES_PER_FRAME, dtype=np.float32)
            pos = 0
            while pos < n:
                end = min(n, pos + _DECODE_CHUNK_FRAMES)
                wav = super().decode(frames[pos:end])
                start_s = pos * _SAMPLES_PER_FRAME
                end_s = min(start_s + len(wav), len(out))
                wav = wav[: end_s - start_s]
                w = np.ones(len(wav), dtype=np.float32)
                fade = min(_DECODE_OVERLAP_FRAMES * _SAMPLES_PER_FRAME, len(wav) // 2)
                if pos > 0 and fade > 0:
                    w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if end < n and fade > 0:
                    w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
                out[start_s:end_s] += wav * w
                weight[start_s:end_s] += w
                if end == n:
                    break
                pos += hop
            return np.divide(out, np.maximum(weight, 1e-6))

    try:
        return _LowMemoryOnnxTTS(root_str, precision="int8", threads=threads)
    except FileNotFoundError as exc:
        raise ModelUnavailable(
            f"The VaaniX Telugu voice pack is incomplete (missing {exc.filename})."
        ) from exc


class HimaTeluguBackend:
    """One shipped Telugu voice, either a named speaker or a stable seed."""

    def __init__(self, checkpoint: str, speaker: str | None, seed: int) -> None:
        self.checkpoint = checkpoint
        self.speaker = speaker
        self.seed = seed
        label = speaker if speaker else f"seed{seed}"
        self.name = f"{ENGINE_ID}:{label}"
        self.requires_reference = False
        self.sample_rate_hz = 24000
        self._engine = None

    def _load(self):
        root = Path(self.checkpoint)
        if not (root / "onnx" / "voices" / "step_int8.onnx").is_file():
            raise ModelUnavailable("The VaaniX Telugu voice pack is not installed (expected in lite/models/vaanix-voice-te).")
        from telugu_speech.tts.runtime import shared_engine

        threads = cpu_threads()
        self._engine = shared_engine(
            ("vaanix-voice-int8", str(root.resolve()), threads),
            lambda: _build_low_memory_onnx_tts(root, threads),
        )
        return self._engine

    def synthesize(self, text: str, reference_audio: Path | None, reference_text: str, output_path: Path) -> Path:
        del reference_audio, reference_text
        root = Path(self.checkpoint)
        if not (root / "onnx" / "voices" / "step_int8.onnx").is_file():
            raise ModelUnavailable("The VaaniX Telugu voice pack is not installed (expected in lite/models/vaanix-voice-te).")
        from telugu_speech.tts.chunks import write_chunked_speech
        from telugu_speech.tts.runtime import borrow_engine

        threads = cpu_threads()
        with borrow_engine(
            ("vaanix-voice-int8", str(root.resolve()), threads),
            lambda: _build_low_memory_onnx_tts(root, threads),
        ) as engine:
            chunks = list(self._speak(engine, text))
        return write_chunked_speech(chunks, self.sample_rate_hz, output_path)

    def iter_pcm(self, text: str):
        """Yield float32 audio for each piece while the engine stays loaded."""
        root = Path(self.checkpoint)
        if not (root / "onnx" / "voices" / "step_int8.onnx").is_file():
            raise ModelUnavailable("The VaaniX Telugu voice pack is not installed (expected in lite/models/vaanix-voice-te).")
        from telugu_speech.tts.runtime import borrow_engine

        threads = cpu_threads()
        with borrow_engine(
            ("vaanix-voice-int8", str(root.resolve()), threads),
            lambda: _build_low_memory_onnx_tts(root, threads),
        ) as engine:
            yield from self._speak(engine, text)

    def _speak(self, engine: object, text: str):
        from telugu_speech.tts.chunks import SPEECH_PIECE_LIMIT, speech_pieces

        try:
            from telugu_speech.core.config import get_config

            limit = int(get_config().max_chunk_chars)
        except Exception:
            limit = SPEECH_PIECE_LIMIT
        for piece in speech_pieces(text, limit=limit):
            yield self._say_present(engine, piece)

    def _say_present(self, engine: object, piece: str):
        """Speak one piece again when the take is silent or far too short.

        The Hima sampler sometimes stops after the first word. The same seed
        repeats that take, so a short take is spoken again with the next seed
        and the longer take is kept. A take that is already long enough stays
        on the original seed, so a good line does not change.
        """
        import numpy as np

        letters = sum(1 for char in piece if not char.isspace())
        rate = self.sample_rate_hz
        # About 90 ms per letter is a normal take. Much shorter means the
        # sampler stopped. A longer take is not better: it often says other words.
        expected = int(0.09 * max(letters, 1) * rate)
        floor = int(0.02 * max(letters, 1) * rate)
        best = np.zeros(0, np.float32)
        best_distance = 10**12
        for attempt in range(3):
            if self.speaker:
                audio = engine.say(piece, voice=self.speaker, seed=self.seed + attempt)  # type: ignore[attr-defined]
            else:
                audio = engine.say(piece, seed=self.seed + attempt)  # type: ignore[attr-defined]
            taken = np.asarray(audio, dtype=np.float32).reshape(-1)
            distance = abs(taken.size - expected) if taken.size >= floor else 10**12
            if distance < best_distance:
                best = taken
                best_distance = distance
            if attempt == 0 and floor <= taken.size <= int(expected * 1.6):
                return taken
        return best


def preferred_voice(root: Path | None = None) -> str:
    """Voice a download should speak first.

    The full tree (no voice_pack.json choice) uses the configured default
    voice: tts.default_voice / VAANI_DEFAULT_VOICE, Sravani unless
    changed.
    """
    base = root or Path(".")
    payload = _marker(base)
    allowed = selected_voices(base)
    voice = str(payload.get("voice", ""))
    listed = payload.get("voices")
    if isinstance(listed, list) and allowed is not None:
        chosen = [item for item in listed if isinstance(item, str) and item in allowed]
        if voice in chosen:
            return voice
        if chosen:
            return chosen[0]
    if allowed is not None and voice in allowed:
        return voice
    return configured_default_voice(base)


def configured_default_voice(root: Path | None = None) -> str:
    """The configured default voice id, if it is one this folder can speak."""
    wanted = DEFAULT_VOICE
    try:
        from telugu_speech.core.config import get_config

        wanted = str(get_config().default_voice).strip() or DEFAULT_VOICE
    except Exception:
        wanted = DEFAULT_VOICE
    allowed = selected_voices(root or Path("."))
    if wanted in VOICES and (allowed is None or wanted in allowed):
        return wanted
    if allowed:
        for voice_id in VOICES:
            if voice_id in allowed:
                return voice_id
    return DEFAULT_VOICE if DEFAULT_VOICE in VOICES else "telugu_srinivas"


# ---------------------------------------------------------------------------
# v2 Part 1 — registry layer (additive only; nothing above changed)
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _registry_packs() -> list:
    """Registered voice packs, or [] if the registry cannot be read.

    Never raises: a registry failure must not break the legacy voice list.
    """
    try:
        from telugu_speech.core.registry import get_registry

        return get_registry(_project_root()).list_voices()
    except Exception:
        log.exception("voice registry unavailable; using legacy voices only")
        return []


def _registry_has(voice_id: str) -> bool:
    return any(pack.id == voice_id for pack in _registry_packs())


class _LegacyFileAdapter:
    """Wrap a core provider backend in the legacy file-based interface.

    Legacy callers (api/main.py warmup, routes) call
    ``synthesize(text, reference_audio, reference_text, output_path) -> Path``.
    A plugged-in non-Hima voice speaks through the core engine pool instead,
    so this adapter writes the pool's audio bytes to ``output_path``.
    """

    def __init__(self, pack, pool) -> None:
        self.pack = pack
        self._pool = pool
        self.name = f"{pack.engine}:{pack.id}"
        self.requires_reference = False
        self.sample_rate_hz = pack.sample_rate

    def synthesize(self, text: str, reference_audio: Path | None, reference_text: str, output_path: Path) -> Path:
        del reference_audio, reference_text
        audio = self._pool.synthesize(text, self.pack.id, "conversational")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(audio)
        return output_path

    def iter_pcm(self, text: str):
        """Yield float32 audio per piece, like HimaTeluguBackend.iter_pcm.

        The pool streams WAV bytes per chunk; decode each chunk's frames
        back to float32 so Part 2's SSE path (which expects float32
        arrays, as Hima's iter_pcm yields) works unchanged.
        """
        import io
        import wave

        import numpy as np

        for chunk in self._pool.synthesize_stream(text, self.pack.id, "conversational"):
            with wave.open(io.BytesIO(chunk), "rb") as wav:
                frames = wav.readframes(wav.getnframes())
            pcm16 = np.frombuffer(frames, dtype=np.int16)
            yield (pcm16.astype(np.float32) / 32767.0)


def backend_for_voice(voice: str, root: Path | None = None):
    """Return a shipped-pack backend. telugu_default follows the installed pack.

    Unchanged for the two Hima voices (returns ``HimaTeluguBackend`` or
    ``None`` exactly as before). A registry pack with a non-Hima engine
    returns a ``_LegacyFileAdapter`` over the core engine pool instead.
    """
    base = root or Path(".")
    if voice == "telugu_default":
        voice = preferred_voice(base)
    # v2: plugged-in voice with a non-Hima engine.
    for pack in _registry_packs():
        if pack.id == voice and pack.engine != "vaanix-voice":
            from telugu_speech.core.engine import get_pool

            return _LegacyFileAdapter(pack, get_pool())
    allowed = selected_voices(base)
    if allowed is not None and voice not in allowed:
        return None
    spec = VOICES.get(voice)
    if spec is None:
        return None
    folder = pack_dir(root)
    if not _usable_weight(folder / _WEIGHT_MARKER):
        if root is not None:
            return None
        folder = ensure_voice_weights()
    return HimaTeluguBackend(str(folder), spec["speaker"], int(spec["seed"]))


def default_voice() -> str:
    """v2 helper: the default voice id (Sravani unless configured otherwise)."""
    return preferred_voice()

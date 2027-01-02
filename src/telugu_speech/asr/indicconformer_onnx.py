"""MIT-licensed Telugu IndicConformer ONNX int8 ASR backend (CPU, lazy download).

Uses OpenVoiceOS/ai4bharat-indicconformer-te-onnx (MIT licence, converted
from ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large), running pure
onnxruntime + numpy on CPU with no PyTorch or NeMo dependency.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING

import numpy as np

from telugu_speech.asr.decode import greedy_ctc
from telugu_speech.asr.infer import ModelUnavailable, TranscribedSegment
from telugu_speech.text.postprocess import clean_transcript

if TYPE_CHECKING:
    import onnxruntime as ort

ACCURATE_HF_REPO = "OpenVoiceOS/ai4bharat-indicconformer-te-onnx"
ACCURATE_FILES = ("config.json", "vocab.txt", "model.int8.onnx")
ACCURATE_MODEL_ALIASES = frozenset(
    {"accurate", "vaani-asr-accurate", "telugu-asr-accurate", "indicconformer-onnx"}
)

_SAMPLE_RATE = 16000
_N_FFT = 512
_HOP_LENGTH = 160
_WIN_LENGTH = 400
_N_MELS = 80
_PREEMPHASIS = 0.97
_LOG_GUARD = 2.0 ** -24
_MAX_CHUNK_SECONDS = 25.0


def is_accurate_model_name(name: str | None) -> bool:
    return bool(name and name.strip().lower() in ACCURATE_MODEL_ALIASES)


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    f = np.asarray(freq, dtype=np.float64)
    mel = f / f_sp
    mask = f >= min_log_hz
    mel[mask] = min_log_mel + np.log(f[mask] / min_log_hz) / logstep
    return mel


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    m = np.asarray(mel, dtype=np.float64)
    hz = m * f_sp
    mask = m >= min_log_mel
    hz[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
    return hz


def _slaney_mel_filterbank(
    sr: int = _SAMPLE_RATE,
    n_fft: int = _N_FFT,
    n_mels: int = _N_MELS,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs)
    m_min = _hz_to_mel_slaney(np.array([fmin]))[0]
    m_max = _hz_to_mel_slaney(np.array([fmax]))[0]
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _hann_window_512() -> np.ndarray:
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_WIN_LENGTH, dtype=np.float32) / _WIN_LENGTH)
    window = np.zeros(_N_FFT, dtype=np.float32)
    offset = (_N_FFT - _WIN_LENGTH) // 2
    window[offset : offset + _WIN_LENGTH] = hann
    return window


def _load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode WAV or any PyAV-supported audio format to 16 kHz mono float32."""
    if audio_path.suffix.lower() == ".wav":
        try:
            import soundfile as sf

            audio, sr = sf.read(str(audio_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr == _SAMPLE_RATE:
                return np.ascontiguousarray(audio, dtype=np.float32)
        except Exception:
            pass
    import av

    chunks: list[np.ndarray] = []
    resampler = av.AudioResampler(format="flt", layout="mono", rate=_SAMPLE_RATE)
    with av.open(str(audio_path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {audio_path}")
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.reshape(-1)
                chunks.append(arr.astype(np.float32, copy=False))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            chunks.append(arr.astype(np.float32, copy=False))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def _has_weights(directory: Path) -> bool:
    return (directory / "model.int8.onnx").is_file() and (directory / "vocab.txt").is_file()


def resolve_accurate_model_dir(explicit_dir: str | Path | None = None) -> Path:
    """Return an existing local dir if present, otherwise the default cache dir."""
    if explicit_dir:
        return Path(explicit_dir)
    env_dir = os.environ.get("VAANI_ASR_ACCURATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    project_root = Path(__file__).resolve().parents[3]
    for candidate in (
        project_root / "models" / "telugu-asr-accurate",
        project_root / "eval" / ".cache" / "models" / "indicconformer-te-onnx-int8",
    ):
        if _has_weights(candidate):
            return candidate
    cache_root = Path(os.environ.get("VAANI_CACHE_DIR", Path.home() / ".cache" / "vaani"))
    return cache_root / "telugu-asr-accurate"


def ensure_accurate_model_dir(
    explicit_dir: str | Path | None = None,
    repo_id: str = ACCURATE_HF_REPO,
) -> Path:
    """Ensure the MIT IndicConformer ONNX int8 files exist locally (lazy download)."""
    target = resolve_accurate_model_dir(explicit_dir)
    if _has_weights(target):
        return target
    if os.environ.get("VAANI_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        raise ModelUnavailable(
            f"Accurate ASR model not found at {target} and VAANI_OFFLINE is enabled."
        )
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        raise ModelUnavailable(
            "huggingface_hub is required to download the accurate ASR model."
        ) from exc
    target.mkdir(parents=True, exist_ok=True)
    try:
        for filename in ACCURATE_FILES:
            if not (target / filename).is_file():
                hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(target))
    except Exception as exc:
        raise ModelUnavailable(
            f"Failed to download accurate ASR model from {repo_id}: {exc}"
        ) from exc
    return target


def _cpu_mem_arena_enabled() -> bool:
    """onnxruntime CPU arena is off unless VAANI_ASR_ACCURATE_MEM_ARENA=1."""
    return os.environ.get("VAANI_ASR_ACCURATE_MEM_ARENA", "").strip().lower() in {"1", "true", "yes"}


class IndicConformerOnnxBackend:
    """CPU ONNX int8 Telugu IndicConformer CTC backend (MIT licence, lazy download)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        repo_id: str = ACCURATE_HF_REPO,
        cpu_threads: int = 2,
        restore_english: bool = True,
    ) -> None:
        self.name = "indicconformer-onnx:te-int8"
        self.model_dir = Path(model_dir) if model_dir else None
        self.repo_id = repo_id
        self.cpu_threads = max(1, min(4, int(cpu_threads)))
        self.restore_english = restore_english
        self._session: ort.InferenceSession | None = None
        self._vocab: dict[int, str] = {}
        self._blank_id: int = 256
        self._mel_fb: np.ndarray | None = None
        self._window: np.ndarray | None = None
        self._infer_lock = threading.RLock()
        self._lm = None
        self._lm_failed = False

    def _load(self):
        with self._infer_lock:
            if self._session is not None:
                return self._session
            try:
                import onnxruntime as ort
            except Exception as exc:
                raise ModelUnavailable(
                    "onnxruntime is required for the accurate ASR backend."
                ) from exc
            weights_dir = ensure_accurate_model_dir(self.model_dir, repo_id=self.repo_id)
            vocab: dict[int, str] = {}
            blank_id = 256
            for line in (weights_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                token, idx_str = line.rsplit(" ", 1)
                idx = int(idx_str)
                vocab[idx] = token
                if token == "<blk>":
                    blank_id = idx
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.cpu_threads
            opts.inter_op_num_threads = 1
            # The CPU memory arena keeps the largest activation buffers of
            # recent runs allocated. Disabling it returns them to the OS after
            # each run: same transcripts, lower peak and much lower idle memory
            # (measured on the 120-clip held-out set; see docs/BENCHMARK.md).
            opts.enable_cpu_mem_arena = _cpu_mem_arena_enabled()
            self._session = ort.InferenceSession(
                str(weights_dir / "model.int8.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._vocab = vocab
            self._blank_id = blank_id
            self._mel_fb = _slaney_mel_filterbank()
            self._window = _hann_window_512()
            return self._session

    def _extract_features(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if audio.size == 0:
            return np.zeros((1, _N_MELS, 1), dtype=np.float32), np.array([1], dtype=np.int64)
        if audio.size > 1:
            audio = np.concatenate([audio[:1], audio[1:] - _PREEMPHASIS * audio[:-1]])
        pad = _N_FFT // 2
        padded = np.pad(audio, (pad, pad), mode="constant")
        n_frames = 1 + max(0, (len(padded) - _N_FFT) // _HOP_LENGTH)
        idx = np.arange(_N_FFT)[None, :] + (np.arange(n_frames) * _HOP_LENGTH)[:, None]
        frames = padded[idx]
        spec = np.fft.rfft(frames * self._window[None, :], n=_N_FFT, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = power @ self._mel_fb.T
        log_mel = np.log(mel + _LOG_GUARD)
        mean = log_mel.mean(axis=0, keepdims=True)
        std = (
            np.sqrt(((log_mel - mean) ** 2).sum(axis=0, keepdims=True) / max(1, log_mel.shape[0] - 1))
            + 1e-5
        )
        feats = ((log_mel - mean) / std).T[None, :, :].astype(np.float32)
        return feats, np.array([feats.shape[2]], dtype=np.int64)

    def _decode_chunk(self, audio: np.ndarray) -> str:
        sess = self._load()
        feats, lengths = self._extract_features(audio)
        logprobs = sess.run(None, {"audio_signal": feats, "length": lengths})[0][0]
        token_ids = greedy_ctc(np.argmax(logprobs, axis=-1).tolist(), self._blank_id)
        pieces = [self._vocab.get(tid, "") for tid in token_ids]
        lm = self._lm_decoder()
        if lm is not None:
            try:
                from telugu_speech.asr.lm_decode import active_custom_words

                hot = [w for w in active_custom_words() if not w.isascii()]
                return lm.decode(logprobs, hotwords=hot or None).strip()
            except Exception:
                pass  # fall back to greedy CTC on any decoder error
        token_ids = greedy_ctc(np.argmax(logprobs, axis=-1).tolist(), self._blank_id)
        pieces = [self._vocab.get(tid, "") for tid in token_ids]
        return "".join(pieces).replace("\u2581", " ").strip()

    def _lm_decoder(self):
        """Lazily build the LM beam decoder (default on; VAANI_ASR_LM=0 disables); None means greedy."""
        from telugu_speech.asr import lm_decode

        if not lm_decode.lm_enabled():
            return None
        if self._lm is not None:
            return self._lm
        if self._lm_failed:
            return None
        import logging

        path = lm_decode.resolve_lm_path(download=False)
        if path is None:
            missing = lm_decode.missing_lm_packages()
            if missing:
                self._lm_failed = True
                logging.getLogger(__name__).warning(
                    "Language-model decoding is off because %s not installed; using greedy decoding. "
                    'Install it with: pip install "vaanix[lm]".',
                    " and ".join(missing),
                )
                return None
            path = lm_decode.resolve_lm_path()
        if path is None:
            self._lm_failed = True
            logging.getLogger(__name__).warning(
                "No Telugu language model file available; using greedy decoding."
            )
            return None
        try:
            labels = lm_decode.labels_from_vocab(self._vocab, self._blank_id)
            self._lm = lm_decode.LmBeamDecoder(labels, path)
            logging.getLogger(__name__).info("Language-model decoding on (Telugu 3-gram, %s).", path.name)
        except Exception as exc:
            self._lm_failed = True
            logging.getLogger(__name__).warning(
                "Language-model decoding unavailable (%s); using greedy decoding.", exc
            )
            return None
        return self._lm

    def transcribe_with_segments(self, audio_path: Path) -> list[TranscribedSegment]:
        audio = _load_audio_16k_mono(Path(audio_path))
        if audio.size == 0:
            return []
        chunk_samples = int(_MAX_CHUNK_SECONDS * _SAMPLE_RATE)
        segments: list[TranscribedSegment] = []
        with self._infer_lock:
            self._load()
            for start_idx in range(0, audio.size, chunk_samples):
                chunk = audio[start_idx : start_idx + chunk_samples]
                if chunk.size < 320:
                    continue
                raw = self._decode_chunk(chunk)
                cleaned = clean_transcript(raw, restore_english=self.restore_english)
                cleaned = self._apply_custom_words(cleaned)
                if cleaned:
                    segments.append(
                        TranscribedSegment(
                            text=cleaned,
                            start=round(start_idx / _SAMPLE_RATE, 3),
                            end=round((start_idx + chunk.size) / _SAMPLE_RATE, 3),
                            quality=None,
                        )
                    )
        return segments

    @staticmethod
    def _apply_custom_words(text: str) -> str:
        from telugu_speech.asr.lm_decode import active_custom_words, apply_custom_words

        words = active_custom_words()
        return apply_custom_words(text, words) if words else text

    def transcribe(self, audio_path: Path) -> str:
        return self._apply_custom_words(
            clean_transcript(
                " ".join(seg.text for seg in self.transcribe_with_segments(audio_path)),
                restore_english=self.restore_english,
            )
        )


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


"""Regression tests for low-memory TTS/STT runtime optimizations."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from telugu_speech.api.main import _disable_macos_large_malloc_cache
from telugu_speech.api.routes_openai import _transcribe_file
from telugu_speech.asr.infer import FasterWhisperBackend
from telugu_speech.tts.runtime import speech_slots
from telugu_speech.tts.voices import (
    _DECODE_CHUNK_FRAMES,
    _DECODE_OVERLAP_FRAMES,
    _SAMPLES_PER_FRAME,
    _build_low_memory_onnx_tts,
)


def test_speech_slots_honours_vaani_env_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VAANI_TTS_SLOTS", raising=False)
    monkeypatch.delenv("TELUGU_SPEECH_SLOTS", raising=False)
    assert speech_slots() == 2

    monkeypatch.setenv("VAANI_TTS_SLOTS", "1")
    assert speech_slots() == 1

    monkeypatch.setenv("VAANI_TTS_SLOTS", "99")
    assert speech_slots() == 4

    monkeypatch.delenv("VAANI_TTS_SLOTS", raising=False)
    monkeypatch.setenv("TELUGU_SPEECH_SLOTS", "3")
    assert speech_slots() == 3


def test_disable_macos_large_malloc_cache_respects_existing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    called = []
    monkeypatch.setenv("MallocLargeCache", "0")
    monkeypatch.setattr(os, "execv", lambda *args: called.append(args))
    _disable_macos_large_malloc_cache()
    assert called == []


def test_transcribe_file_serializes_with_infer_lock(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFF")

    active = 0
    max_active = 0
    guard = threading.Lock()

    class _FakeModel:
        def transcribe(self, *_args, **_kwargs):
            def _gen():
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.05)
                with guard:
                    active -= 1
                yield SimpleNamespace(
                    id=0,
                    seek=0,
                    start=0.0,
                    end=0.5,
                    text="నమస్కారం",
                    tokens=[],
                    temperature=0.0,
                    avg_logprob=-0.1,
                    compression_ratio=1.0,
                    no_speech_prob=0.0,
                    words=[],
                )

            return _gen(), SimpleNamespace(duration=0.5)

    backend = FasterWhisperBackend("fake-model")
    backend._model = _FakeModel()

    errors: list[Exception] = []

    def worker() -> None:
        try:
            text, dur, segs, _words = _transcribe_file(wav_path, backend)
            assert text == "నమస్కారం"
            assert dur == 0.5
            assert len(segs) == 1
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert max_active == 1


def test_low_memory_onnx_tts_decoder_arena_disabled_and_chunked_decode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorded_opts: list[tuple[str, bool, bool]] = []
    decode_calls: list[int] = []

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.graph_optimization_level = None
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.enable_mem_reuse = True

    class _FakeORT:
        SessionOptions = _FakeSessionOptions
        GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="ALL")

        @staticmethod
        def InferenceSession(path: str, so: _FakeSessionOptions, providers=None):
            recorded_opts.append((os.path.basename(path), so.enable_cpu_mem_arena, so.enable_mem_pattern))
            return SimpleNamespace(path=path, so=so)

    class _FakeOnnxTTS:
        def __init__(self, model_dir: str, precision: str = "int8", threads: int = 2) -> None:
            self._threads = threads
            self._dec = self._session(os.path.join(model_dir, "onnx", "decoder_int8.onnx"))
            self._step = self._session(os.path.join(model_dir, "onnx", "voices", "step_int8.onnx"))

        def _session(self, path: str):
            raise AssertionError("subclass must override _session")

        def decode(self, frames):
            decode_calls.append(len(frames))
            return np.ones(len(frames) * _SAMPLES_PER_FRAME, dtype=np.float32) * 0.5

    import sys

    fake_mod = SimpleNamespace(OnnxTTS=_FakeOnnxTTS)
    monkeypatch.setitem(sys.modules, "hima_onnx", fake_mod)
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeORT)

    engine = _build_low_memory_onnx_tts(tmp_path, threads=2)

    # Decoder must disable arena & mem_pattern; step keeps defaults.
    assert ("decoder_int8.onnx", False, False) in recorded_opts
    assert ("step_int8.onnx", True, True) in recorded_opts

    # Short input (<= chunk size) runs in one call.
    short_frames = np.zeros((20, 32), dtype=np.float32)
    short_wav = engine.decode(short_frames)
    assert decode_calls == [20]
    assert len(short_wav) == 20 * _SAMPLES_PER_FRAME
    assert np.allclose(short_wav, 0.5)

    # Long input (> chunk size) splits into overlapping chunks with exact length and constant amplitude.
    decode_calls.clear()
    n_long = _DECODE_CHUNK_FRAMES * 2 + 10
    long_frames = np.zeros((n_long, 32), dtype=np.float32)
    long_wav = engine.decode(long_frames)
    assert len(decode_calls) >= 3
    assert all(c <= _DECODE_CHUNK_FRAMES for c in decode_calls)
    assert len(long_wav) == n_long * _SAMPLES_PER_FRAME
    assert np.allclose(long_wav, 0.5, atol=1e-5)

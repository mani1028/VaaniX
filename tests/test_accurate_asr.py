"""Tests for the opt-in MIT IndicConformer ONNX int8 accurate ASR mode."""
from __future__ import annotations

import io
from pathlib import Path
import wave

from fastapi.testclient import TestClient
import pytest

from telugu_speech.api.main import configure
from telugu_speech.asr.indicconformer_onnx import (
    IndicConformerOnnxBackend,
    ensure_accurate_model_dir,
    is_accurate_model_name,
)
from telugu_speech.asr.infer import FasterWhisperBackend, ModelUnavailable, build_backend
from telugu_speech.core.fallback import load_asr_backend, probe_asr_entry, resolve_asr_model


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(bytes(3200))
    return buf.getvalue()


def test_accurate_model_aliases() -> None:
    for alias in ("accurate", "vaani-asr-accurate", "telugu-asr-accurate", "indicconformer-onnx"):
        assert is_accurate_model_name(alias)
    assert not is_accurate_model_name("models/telugu-asr-micro")
    assert not is_accurate_model_name(None)


def test_offline_mode_refuses_lazy_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAANI_OFFLINE", "1")
    with pytest.raises(ModelUnavailable, match="VAANI_OFFLINE"):
        ensure_accurate_model_dir(explicit_dir=tmp_path / "missing")


def test_lazy_download_fetches_missing_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VAANI_OFFLINE", raising=False)
    fetched: list[str] = []

    def fake_download(repo_id: str, filename: str, local_dir: str) -> str:
        fetched.append(filename)
        dst = Path(local_dir) / filename
        dst.write_bytes(b"ok")
        return str(dst)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    target = tmp_path / "acc"
    resolved = ensure_accurate_model_dir(explicit_dir=target)
    assert resolved == target
    assert set(fetched) == {"config.json", "vocab.txt", "model.int8.onnx"}


def test_fallback_probe_and_resolve_accurate() -> None:
    assert resolve_asr_model("accurate") == "telugu-asr-accurate"
    assert resolve_asr_model("vaani-asr-accurate") == "telugu-asr-accurate"
    attempt = probe_asr_entry("telugu-asr-accurate")
    assert attempt.ok
    backend = load_asr_backend("telugu-asr-accurate")
    assert isinstance(backend, IndicConformerOnnxBackend)
    built = build_backend({"backend": "indicconformer_onnx"})
    assert isinstance(built, IndicConformerOnnxBackend)


def test_openai_transcription_routes_to_accurate_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELUGU_SPEECH_AUTH", "local_open")
    monkeypatch.delenv("VAANI_ASR_MODEL", raising=False)
    app = configure()

    class _FakeAccurate(IndicConformerOnnxBackend):
        def transcribe(self, audio_path: Path) -> str:
            return "నమస్కారం test"

    app.state.accurate_asr_backend = _FakeAccurate()
    client = TestClient(app)

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    model_ids = {m["id"] for m in models_resp.json()["data"]}
    assert "vaani-asr-accurate" in model_ids

    resp = client.post(
        "/v1/audio/transcriptions",
        data={"model": "vaani-asr-accurate", "language": "te"},
        files={"file": ("clip.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "నమస్కారం test"

def test_configure_defaults_to_accurate_with_micro_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from telugu_speech.asr.indicconformer_onnx import AccurateWithMicroFallback

    monkeypatch.delenv("VAANI_ASR_MODEL", raising=False)
    monkeypatch.delenv("TELUGU_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("VAANI_ASR_BACKEND", raising=False)
    monkeypatch.delenv("TELUGU_ASR_BACKEND", raising=False)
    app_default = configure()
    assert isinstance(app_default.state.asr_backend, AccurateWithMicroFallback)

    monkeypatch.setenv("VAANI_ASR_MODEL", "accurate")
    app_acc = configure()
    assert isinstance(app_acc.state.asr_backend, IndicConformerOnnxBackend)
    assert not isinstance(app_acc.state.asr_backend, AccurateWithMicroFallback)

    for low_memory in ("micro", "models/telugu-asr-micro", "lite"):
        monkeypatch.setenv("VAANI_ASR_MODEL", low_memory)
        app_micro = configure()
        assert isinstance(app_micro.state.asr_backend, FasterWhisperBackend)
        assert Path(app_micro.state.asr_backend.model_size).name == "telugu-asr-micro"

    # Restore default state for subsequent tests
    monkeypatch.delenv("VAANI_ASR_MODEL", raising=False)
    configure()


def test_accurate_session_disables_cpu_mem_arena(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("onnxruntime")
    from telugu_speech.asr.indicconformer_onnx import resolve_accurate_model_dir

    if not (resolve_accurate_model_dir() / "model.int8.onnx").is_file():
        pytest.skip("accurate model not cached")
    monkeypatch.delenv("VAANI_ASR_ACCURATE_MEM_ARENA", raising=False)
    session = IndicConformerOnnxBackend()._load()
    assert session.get_session_options().enable_cpu_mem_arena is False
    monkeypatch.setenv("VAANI_ASR_ACCURATE_MEM_ARENA", "1")
    session_arena = IndicConformerOnnxBackend()._load()
    assert session_arena.get_session_options().enable_cpu_mem_arena is True


def test_default_falls_back_to_micro_when_accurate_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from telugu_speech.asr.indicconformer_onnx import AccurateWithMicroFallback

    monkeypatch.setenv("VAANI_OFFLINE", "1")
    monkeypatch.setenv("VAANI_ASR_ACCURATE_DIR", str(tmp_path / "missing"))
    backend = AccurateWithMicroFallback()
    calls: list[Path] = []

    class _FakeMicro:
        def transcribe(self, audio_path: Path) -> str:
            calls.append(Path(audio_path))
            return "micro text"

    backend._micro = _FakeMicro()
    assert backend.transcribe(tmp_path / "clip.wav") == "micro text"
    assert backend.using_fallback
    assert "VAANI_OFFLINE" in (backend.fallback_reason or "")
    # Second call stays on micro during the cooldown (no repeated download attempt).
    assert backend.transcribe(tmp_path / "clip.wav") == "micro text"
    assert len(calls) == 2


def test_default_endpoint_uses_accurate_and_micro_setting_uses_micro(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELUGU_SPEECH_AUTH", "local_open")
    monkeypatch.delenv("VAANI_ASR_MODEL", raising=False)
    monkeypatch.delenv("TELUGU_WHISPER_MODEL", raising=False)
    app = configure()

    class _FakeAccurate(type(app.state.asr_backend)):
        def transcribe(self, audio_path: Path) -> str:
            return "accurate default"

    app.state.asr_backend = _FakeAccurate()
    client = TestClient(app)
    resp = client.post(
        "/v1/audio/transcriptions",
        data={"language": "te"},
        files={"file": ("clip.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "accurate default"


def test_docker_entrypoint_accepts_accurate_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    from telugu_speech import container

    source = inspect.getsource(container)
    assert "wants_accurate" in source
    assert "micro_names" in source

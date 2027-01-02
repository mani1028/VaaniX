"""Regression tests for the 0.3.2 audit fixes."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import wave

from fastapi.testclient import TestClient
import pytest

from telugu_speech.api.auth import Settings
from telugu_speech.api.main import app, configure

ROOT = Path(__file__).resolve().parents[1]
REMOTE = ("203.0.113.9", 40000)
KEY = {"Authorization": "Bearer secret123"}


def _settings(mode: str) -> Settings:
    keys = frozenset({"secret123"}) if mode == "required" else frozenset()
    return Settings(mode, keys, 20000000, "faster_whisper", "ctc", "models/telugu-asr-micro", "mms-micro")


def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x01" * 16000)
    return buffer.getvalue()


# --- 1. voice download routes need a key in required mode -------------------

@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/tts/voices/download/telugu_sravani",
        "/api/v1/tts/voices/download?voices=telugu_sravani",
    ],
)
def test_voice_download_requires_key_for_remote_callers(url: str) -> None:
    configure(_settings("required"))
    remote = TestClient(app, client=REMOTE)
    assert remote.get(url).status_code == 401
    assert remote.get(url, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = remote.get(url, headers=KEY)
    assert ok.status_code in {200, 404}  # 404 only when the pack is absent (no LFS weights)
    if ok.status_code == 200:
        assert ok.headers["content-type"].startswith("application/zip")


# --- 5. voice list ----------------------------------------------------------

def test_native_voice_list_requires_key_and_hides_paths() -> None:
    configure(_settings("required"))
    remote = TestClient(app, client=REMOTE)
    assert remote.get("/api/v1/tts/voices").status_code == 401
    response = remote.get("/api/v1/tts/voices", headers=KEY)
    assert response.status_code == 200
    body = response.json()
    ids = sorted(v["id"] for v in body["voices"])
    assert ids == ["telugu_sravani", "telugu_srinivas"]
    text = json.dumps(body, ensure_ascii=False)
    for item in body["voices"]:
        assert "model_path" not in item and "paths" not in item
    for name in ("Karthik", "Pranay", "Bhavana", "Lakshmi"):
        assert name not in text
    assert str(ROOT) not in text


def test_native_voice_list_open_locally() -> None:
    configure(_settings("local_open"))
    assert TestClient(app).get("/api/v1/tts/voices").status_code == 200


# --- 3. health --------------------------------------------------------------

def test_health_reports_accurate_default_without_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VAANI_ASR_MODEL", raising=False)
    monkeypatch.delenv("TELUGU_WHISPER_MODEL", raising=False)
    configure(_settings("local_open"))
    body = TestClient(app).get("/api/v1/health").json()
    asr = body["components"]["asr"]
    assert asr["default"] == "telugu-asr-accurate"
    assert asr["status"] == "ok"
    # Overall status can be "degraded" when a checkout has no voice weights (CI without Git LFS).
    text = json.dumps(body)
    assert str(ROOT) not in text
    assert "/Users/" not in text and "/home/" not in text and "site-packages" not in text


def test_health_reports_micro_when_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAANI_ASR_MODEL", "micro")
    configure(_settings("local_open"))
    asr = TestClient(app).get("/api/v1/health").json()["components"]["asr"]
    assert asr["default"] == "telugu-asr-micro"


# --- 4. word model ----------------------------------------------------------

def test_lm_not_downloaded_when_decoder_packages_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from telugu_speech.asr import lm_decode
    from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend

    monkeypatch.setattr(lm_decode, "missing_lm_packages", lambda: ["pyctcdecode"])
    called = []
    real = lm_decode.resolve_lm_path

    def spy(*args, **kwargs):
        called.append(kwargs.get("download", args[0] if args else True))
        return real(*args, **kwargs)

    monkeypatch.setattr(lm_decode, "resolve_lm_path", spy)
    backend = IndicConformerOnnxBackend()
    assert backend._lm_decoder() is None
    assert True not in called  # never asked to download


# --- 7. CLI -----------------------------------------------------------------

def test_api_main_help_exits() -> None:
    code = "import sys; from telugu_speech.api.main import main; sys.argv = ['telugu-api', '--help']; main()"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=ROOT
    )
    assert result.returncode == 0
    assert "usage:" in result.stdout


def test_bhasha_catalog_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "bhasha_platform", "--help"], capture_output=True, text=True, timeout=60, cwd=ROOT
    )
    assert result.returncode == 0
    from bhasha_platform.catalog import load_registry

    assert "product_name" in load_registry()


# --- 13. content-based format detection ------------------------------------

def test_sniff_audio_suffix(tmp_path: Path) -> None:
    from telugu_speech.api.uploads import content_named_path, sniff_audio_suffix

    mp3 = tmp_path / "clip.wav"
    mp3.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32)
    assert sniff_audio_suffix(mp3) == ".mp3"
    renamed = content_named_path(mp3)
    assert renamed.suffix == ".mp3" and renamed.is_file()
    wav = tmp_path / "real.wav"
    wav.write_bytes(_wav_bytes())
    assert sniff_audio_suffix(wav) == ".wav"
    assert content_named_path(wav) == wav


def test_mp3_uploaded_as_wav_is_accepted() -> None:
    configure(_settings("local_open"))

    class FakeAsr:
        name = "fake-asr"

        def transcribe(self, audio_path) -> str:
            return "నమస్కారం"

    app.state.asr_backend = FakeAsr()
    client = TestClient(app)
    mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    response = client.post(
        "/api/v1/asr/transcribe", files={"audio": ("clip.wav", mp3, "audio/wav")}
    )
    # Not rejected as an unreadable WAV; a fake decoder accepts any bytes.
    assert response.status_code != 400 or "WAV" not in response.text

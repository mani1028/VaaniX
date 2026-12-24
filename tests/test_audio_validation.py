"""Tests for audio upload validation and multi-format STT support."""

from __future__ import annotations

import io
import wave

from fastapi.testclient import TestClient

from telugu_speech.api.auth import Settings
from telugu_speech.api.main import app, configure


class _FakeAsr:
    name = "fake-asr"

    def transcribe(self, audio_path) -> str:
        return "నమస్కారం"


def _valid_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def _truncated_wav_bytes() -> bytes:
    # Header declares 1600 frames (3200 bytes) but payload is cut off at 10 bytes.
    return _valid_wav_bytes()[:54]


def _client() -> TestClient:
    configure(Settings("local_open", frozenset(), 20000000, "indicconformer", "ctc", "small", "indicf5"))
    app.state.asr_backend = _FakeAsr()
    return TestClient(app)


def test_truncated_wav_rejected_on_all_stt_routes() -> None:
    client = _client()
    trunc = _truncated_wav_bytes()

    r_stt = client.post("/api/v1/stt", files={"audio": ("cut.wav", trunc, "audio/wav")})
    assert r_stt.status_code == 400
    assert r_stt.json()["detail"]["code"] == "invalid_audio"

    r_asr = client.post("/api/v1/asr/transcribe", files={"audio": ("cut.wav", trunc, "audio/wav")})
    assert r_asr.status_code == 400
    assert r_asr.json()["detail"]["code"] == "invalid_audio"

    r_v1 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("cut.wav", trunc, "audio/wav")},
        data={"model": "vaani-asr-small", "language": "te"},
    )
    assert r_v1.status_code == 400
    assert r_v1.json()["error"]["code"] == "invalid_audio"


def test_corrupt_webm_rejected_with_400_on_native_and_v1_routes() -> None:
    client = _client()
    garbage = b"not a valid webm container at all 1234567890"

    r_stt = client.post("/api/v1/stt", files={"audio": ("bad.webm", garbage, "audio/webm")})
    assert r_stt.status_code == 400
    assert r_stt.json()["detail"]["code"] == "invalid_audio"

    r_asr = client.post("/api/v1/asr/transcribe", files={"audio": ("bad.ogg", garbage, "audio/ogg")})
    assert r_asr.status_code == 400
    assert r_asr.json()["detail"]["code"] == "invalid_audio"


def test_valid_ogg_accepted_on_native_stt_routes() -> None:
    import av
    import numpy as np

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000)
        samples = np.zeros((1, 960), dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    ogg_bytes = buf.getvalue()

    client = _client()
    r_stt = client.post("/api/v1/stt", files={"audio": ("clip.ogg", ogg_bytes, "audio/ogg")})
    assert r_stt.status_code == 200
    assert r_stt.json()["text"] == "నమస్కారం"

    r_asr = client.post("/api/v1/asr/transcribe", files={"audio": ("clip.ogg", ogg_bytes, "audio/ogg")})
    assert r_asr.status_code == 200
    assert r_asr.json()["text"] == "నమస్కారం"

"""Public voice-engine names are VaaniX names; older names stay accepted."""

from __future__ import annotations

import hashlib
import json
import os

import pytest
from fastapi.testclient import TestClient

from telugu_speech.api.auth import Settings
from telugu_speech.api.main import app, configure
from telugu_speech.core.config import load_config
from telugu_speech.core.fallback import resolve_tts_engine
from telugu_speech.core.registry import VoiceRegistry, canonical_engine

OLD_ENGINE_NAMES = ("hima-nano", "hima-onnx-int8", "vaani-tts-hima")


def _client() -> TestClient:
    configure(Settings("local_open", frozenset(), 20000000, "faster_whisper", "ctc", "small", "lite"))
    return TestClient(app)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/audio/voices",
        "/api/v1/tts/voices",
        "/v1/config",
        "/health",
        "/v1/health",
        "/api/v1/health",
        "/v1/models",
        "/api/v1/models",
        "/openapi.json",
    ],
)
def test_public_payloads_never_say_hima(path: str) -> None:
    response = _client().get(path)
    assert response.status_code == 200, response.text
    assert "hima" not in response.text.lower(), response.text[:500]
    assert "hima" not in json.dumps(dict(response.headers)).lower()


def test_voice_catalog_uses_vaanix_engine_names() -> None:
    client = _client()
    voices = client.get("/api/v1/tts/voices").json()
    for voice in voices["voices"]:
        assert voice["backend"] == "vaanix-voice-onnx-int8"
        assert voice["compatibility"] == ["vaanix-voice-onnx-int8"]
    assert voices["providers"][0]["id"] == "vaanix-voice-onnx-int8"
    listed = client.get("/v1/audio/voices").json()["data"]
    # Without the Git LFS voice weights the registry rejects the packs, so the
    # list can be empty in CI; whatever is listed must use the VaaniX name.
    assert {item["engine"] for item in listed} <= {"vaanix-voice"}
    config = client.get("/v1/config").json()["tts"]
    assert config["chain"] == ["vaanix-voice"]
    assert config["default_engine"] == "vaanix-voice"


def test_speech_response_headers_use_vaanix_names() -> None:
    from telugu_speech.tts.voices import pack_ready

    if not pack_ready():
        pytest.skip("voice pack weights not present (e.g. CI checkout without Git LFS)")
    response = _client().post(
        "/v1/audio/speech",
        json={"model": "vaani-tts", "input": "నమస్కారం", "voice": "sravani", "response_format": "wav"},
    )
    assert response.status_code == 200
    assert "hima" not in json.dumps(dict(response.headers)).lower()


@pytest.mark.parametrize("old", OLD_ENGINE_NAMES)
def test_old_engine_names_still_work_as_aliases(old: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert canonical_engine(old) == "vaanix-voice"
    assert resolve_tts_engine(old) == "vaanix-voice"
    monkeypatch.setenv("VAANI_TTS_CHAIN", old)
    monkeypatch.setenv("VAANI_DEFAULT_ENGINE", old)
    cfg = load_config(env=dict(os.environ))
    assert list(cfg.tts_chain) == ["vaanix-voice"]
    assert cfg.default_engine == "vaanix-voice"


@pytest.mark.parametrize("engine", ["hima-nano", "vaanix-voice"])
def test_manifest_engine_names_are_accepted(tmp_path, engine: str) -> None:
    pack_dir = tmp_path / "voices" / "telugu_demo"
    pack_dir.mkdir(parents=True)
    model = pack_dir / "model.onnx"
    model.write_bytes(b"demo")
    (pack_dir / "config.json").write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(b"demo").hexdigest()
    (pack_dir / "manifest.yaml").write_text(
        "\n".join(
            [
                "id: telugu_demo",
                "name: Demo",
                "gender: female",
                "language: te",
                f"engine: {engine}",
                "model_path: model.onnx",
                "config_path: config.json",
                "sample_rate: 24000",
                "licence: other",
                "licence_url: https://example.invalid/licence",
                f'sha256: "{digest}"',
                'version: "1.0.0"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    pack = VoiceRegistry(project_root=tmp_path).load_pack(pack_dir)
    assert pack.engine == "vaanix-voice"

"""Tests for optional LM decoding and custom words on the accurate ASR engine."""
from __future__ import annotations

import io
from pathlib import Path
import sys
import wave

import numpy as np
import pytest

from telugu_speech.asr import lm_decode
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend
from telugu_speech.asr.lm_decode import (
    active_custom_words,
    apply_custom_words,
    labels_from_vocab,
    parse_word_list,
    request_custom_words,
)


def test_parse_word_list_splits_and_dedupes() -> None:
    assert parse_word_list("hospital, dental\ncreams; hospital") == ("hospital", "dental", "creams")
    assert parse_word_list("Google Maps, హైదరాబాద్") == ("Google Maps", "హైదరాబాద్")
    assert parse_word_list(None) == ()


def test_telugu_custom_word_near_miss_is_corrected() -> None:
    assert apply_custom_words("నేను హైదరబాద్ వెళ్ళాను", ["హైదరాబాద్"]) == "నేను హైదరాబాద్ వెళ్ళాను"


def test_short_words_and_distant_words_are_not_changed() -> None:
    assert apply_custom_words("ఇది మంచిది", ["అది"]) == "ఇది మంచిది"
    assert apply_custom_words("నేను ఇంటికి వెళ్తున్నాను", ["హైదరాబాద్"]) == "నేను ఇంటికి వెళ్తున్నాను"


def test_english_custom_words_match_telugu_script_spellings() -> None:
    assert apply_custom_words("నేను హాస్పిటల్ కి వెళ్ళాను", ["hospital"]) == "నేను hospital కి వెళ్ళాను"
    assert apply_custom_words("బనానాస్ చర్స్", ["bananas", "chairs"]) == "bananas chairs"


def test_english_custom_words_avoid_false_positives() -> None:
    # native Telugu words and 'point' must not be rewritten
    assert apply_custom_words("పాయింట్ పైన గ్రేట్", ["paint", "green"]) == "పాయింట్ పైన గ్రేట్"
    # tokens already written in Latin are left alone
    assert apply_custom_words("sorry like", ["lorry", "life"]) == "sorry like"


def test_punctuation_is_preserved() -> None:
    assert apply_custom_words("హాస్పిటల్.", ["hospital"]) == "hospital."


def test_request_words_and_server_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "words.txt"
    f.write_text("# comment\nవిజయవాడ\npharmacy\n", encoding="utf-8")
    monkeypatch.setenv("VAANI_CUSTOM_WORDS", str(f))
    assert active_custom_words() == ("విజయవాడ", "pharmacy")
    with request_custom_words("hospital, dental", None):
        assert active_custom_words() == ("విజయవాడ", "pharmacy", "hospital", "dental")
    assert active_custom_words() == ("విజయవాడ", "pharmacy")
    monkeypatch.delenv("VAANI_CUSTOM_WORDS")
    assert active_custom_words() == ()


def test_labels_from_vocab_blank() -> None:
    labels = labels_from_vocab({0: "<unk>", 1: "\u2581క", 2: "<blk>"}, 2)
    assert labels == ["<unk>", "\u2581క", ""]


class _FakeSession:
    def __init__(self) -> None:
        # 3 frames, vocab of 3: prefer token 1
        self.lp = np.log(np.array([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]], dtype=np.float32))

    def run(self, _outs, _inputs):
        return [self.lp[None, :, :]]


def _backend() -> IndicConformerOnnxBackend:
    b = IndicConformerOnnxBackend()
    b._session = _FakeSession()
    b._vocab = {0: "<unk>", 1: "\u2581క", 2: "<blk>"}
    b._blank_id = 2
    b._mel_fb = np.zeros((80, 257), dtype=np.float32)
    b._window = np.zeros(512, dtype=np.float32)
    b._load = lambda: b._session  # type: ignore[method-assign]
    return b


def test_lm_off_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAANI_ASR_LM", "0")
    b = _backend()
    assert b._lm_decoder() is None
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "క క"


def test_lm_falls_back_to_greedy_when_file_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VAANI_ASR_LM", "1")
    monkeypatch.setenv("VAANI_ASR_LM_PATH", str(tmp_path / "missing.bin"))
    b = _backend()
    assert b._lm_decoder() is None
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "క క"


def test_lm_falls_back_to_greedy_when_pyctcdecode_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lm = tmp_path / "lm.bin"
    lm.write_bytes(b"not a real lm")
    monkeypatch.setenv("VAANI_ASR_LM", "1")
    monkeypatch.setenv("VAANI_ASR_LM_PATH", str(lm))
    monkeypatch.setitem(sys.modules, "pyctcdecode", None)
    b = _backend()
    assert b._lm_decoder() is None
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "క క"


def test_lm_decoder_used_when_available(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lm = tmp_path / "lm.bin"
    lm.write_bytes(b"x")
    monkeypatch.setenv("VAANI_ASR_LM", "1")
    monkeypatch.setenv("VAANI_ASR_LM_PATH", str(lm))

    class FakeDecoder:
        def __init__(self, labels, path):
            assert labels == ["<unk>", "\u2581క", ""]

        def decode(self, logprobs, hotwords=None):
            return "ఎల్ఎమ్"

    monkeypatch.setattr(lm_decode, "LmBeamDecoder", FakeDecoder)
    b = _backend()
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "ఎల్ఎమ్"


def test_backend_applies_custom_words(monkeypatch: pytest.MonkeyPatch) -> None:
    b = _backend()
    monkeypatch.setattr(b, "transcribe_with_segments", lambda p: [])
    with request_custom_words("hospital"):
        assert b._apply_custom_words("హాస్పిటల్") == "hospital"
    assert b._apply_custom_words("హాస్పిటల్") == "హాస్పిటల్"


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(bytes(3200))
    return buf.getvalue()


def test_transcription_route_passes_vocabulary_and_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from telugu_speech.api.main import configure

    seen: list[tuple[str, ...]] = []

    class FakeBackend:
        name = "fake-accurate"

        def transcribe(self, path):
            seen.append(active_custom_words())
            return "ok"

    monkeypatch.setenv("VAANI_ASR_MODEL", "accurate")
    app = configure()
    app.state.asr_backend = FakeBackend()
    app.state.accurate_asr_backend = FakeBackend()
    client = TestClient(app)
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", _wav(), "audio/wav")},
        data={"model": "vaani-asr-accurate", "vocabulary": "hospital, dental", "prompt": "creams"},
    )
    assert r.status_code == 200, r.text
    assert seen and set(seen[-1]) >= {"hospital", "dental", "creams"}
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", _wav(), "audio/wav")},
        data={"model": "vaani-asr-accurate"},
    )
    assert r.status_code == 200
    assert "hospital" not in seen[-1]


def test_lm_on_by_default_when_file_present(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lm = tmp_path / "lm.bin"
    lm.write_bytes(b"x")
    monkeypatch.delenv("VAANI_ASR_LM", raising=False)
    monkeypatch.setenv("VAANI_ASR_LM_PATH", str(lm))

    class FakeDecoder:
        def __init__(self, labels, path):
            pass

        def decode(self, logprobs, hotwords=None):
            return "ఎల్ఎమ్"

    monkeypatch.setattr(lm_decode, "LmBeamDecoder", FakeDecoder)
    b = _backend()
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "ఎల్ఎమ్"


def test_lm_default_falls_back_when_download_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("VAANI_ASR_LM", raising=False)
    monkeypatch.delenv("VAANI_ASR_LM_PATH", raising=False)
    monkeypatch.setenv("VAANI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(lm_decode, "resolve_lm_path", lambda download=True: None)
    b = _backend()
    assert b._lm_decoder() is None
    assert b._decode_chunk(np.zeros(1600, dtype=np.float32)) == "క క"


def test_download_respects_offline_and_missing_asset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VAANI_OFFLINE", "1")
    assert lm_decode.download_lm("https://example.invalid/lm.bin", tmp_path / "a.bin") is None
    monkeypatch.delenv("VAANI_OFFLINE")
    lm_decode._download_failed_at.clear()
    assert lm_decode.download_lm("file:///nonexistent/telugu_3gram.bin", tmp_path / "b.bin") is None
    assert not (tmp_path / "b.bin").exists()
    assert not (tmp_path / "b.bin.part").exists()


def test_download_caches_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"k" * 4096)
    monkeypatch.delenv("VAANI_OFFLINE", raising=False)
    got = lm_decode.download_lm(src.as_uri(), tmp_path / "cache" / "telugu_3gram.bin")
    assert got is not None and got.read_bytes() == src.read_bytes()

"""Dropped UTF-8 lead bytes in Whisper tokens are restored only when unambiguous."""

from __future__ import annotations

from pathlib import Path

import pytest

from telugu_speech.asr.utf8_repair import repair_utf8_bytes
from telugu_speech.text.postprocess import clean_transcript

# Token bytes actually emitted for "రేపు ఉదయం ...": the first token is the
# lone continuation byte B0 (the tail of ర = E0 B0 B0); its lead token E0 B0
# was not emitted.
_REPU = bytes([0xB0]) + "ేపు ఉదయం".encode("utf-8")


def test_single_orphan_byte_restores_unique_telugu_letter() -> None:
    assert repair_utf8_bytes(_REPU) == "రేపు ఉదయం"
    assert clean_transcript(repair_utf8_bytes(_REPU)) == "రేపు ఉదయం"


def test_two_orphan_bytes_restore_exact_character() -> None:
    assert repair_utf8_bytes(bytes([0xB0, 0xB0]) + "ేపు".encode("utf-8")) == "రేపు"


def test_orphan_byte_before_vowel_sign_prefers_base_letter() -> None:
    # 0x87 ends both ఇ (letter) and ే (vowel sign); a following vowel sign
    # can only follow a base letter, so ఇ is chosen.
    assert repair_utf8_bytes(bytes([0x87]) + "ా".encode("utf-8")) == "ఇా"


def test_ambiguous_orphan_byte_is_not_guessed() -> None:
    # 0x87 followed by a base letter: ఇ or ే are both possible, so nothing
    # is invented and only the marker remains (removed later by postprocess).
    repaired = repair_utf8_bytes(bytes([0x87]) + "క".encode("utf-8"))
    assert repaired == "\ufffdక"
    assert clean_transcript(repaired) == "క"


def test_valid_text_is_unchanged() -> None:
    for text in ("రేపు ఉదయం తొమ్మిది గంటలకు మీటింగ్ ఉంది", "Google Maps తెరువు", ""):
        assert repair_utf8_bytes(text.encode("utf-8")) == text


def test_truncated_lead_byte_stays_replacement_char() -> None:
    assert repair_utf8_bytes(b"\xe0\xb0" + b" x") == "\ufffd x"


_MODEL = Path("models/telugu-asr-micro")


@pytest.mark.skipif(not (_MODEL / "model.bin").exists(), reason="local ASR model not installed")
def test_repair_segments_restores_leading_letter_from_tokens() -> None:
    from faster_whisper import WhisperModel

    from telugu_speech.asr.utf8_repair import repair_segments

    model = WhisperModel(str(_MODEL), device="cpu", compute_type="int8", local_files_only=True)

    class Word:
        def __init__(self, word: str) -> None:
            self.word = word

    class Segment:
        text = "\ufffdేపు ఉదయం"
        tokens = [50364, 108, 36667, 229, 19135, 103, 36667, 223, 220, 19135, 231, 19135, 99, 19135, 107, 19135, 224]
        words = [Word("\ufffdేపు"), Word(" ఉదయం")]

    segment = Segment()
    repair_segments([segment], model)
    assert segment.text == "రేపు ఉదయం"
    assert [w.word for w in segment.words] == ["రేపు", " ఉదయం"]

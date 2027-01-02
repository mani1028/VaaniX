"""Expanded English restoration: extra dictionary, plurals, strict variants."""

import pytest

from telugu_speech.text.english_extra import EXTRA_ENGLISH_LOANWORDS
from telugu_speech.text.postprocess import ENGLISH_LOANWORD_MAP, clean_transcript, restore_extra_english


def test_extra_dictionary_is_substantial_and_disjoint() -> None:
    assert len(EXTRA_ENGLISH_LOANWORDS) >= 400
    assert not (set(EXTRA_ENGLISH_LOANWORDS) & set(ENGLISH_LOANWORD_MAP))
    for te, en in EXTRA_ENGLISH_LOANWORDS.items():
        assert en.isascii() and en.strip() == en and en


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("పక్కన బాటిల్ ఉంది", "పక్కన bottle ఉంది"),
        ("చాలా వెరైటీ రకమైనవి", "చాలా variety రకమైనవి"),
        ("ఫేస్ వాష్ హ్యాండ్ వాష్", "face wash hand wash"),
        ("ఫైవ్ స్టార్", "five star"),
    ],
)
def test_extra_dictionary_restores_common_tenglish(spoken: str, expected: str) -> None:
    assert clean_transcript(spoken, restore_english=True) == expected


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("కలర్లు కూడా", "colors కూడా"),
        ("చాలా బిల్డింగ్లు ఉన్నాయి", "చాలా buildings ఉన్నాయి"),
        ("టేబుళ్లు", "tables"),
        ("మోడల్లో అయినా", "model లో అయినా"),
        ("వాల్కి", "wall కి"),
    ],
)
def test_plural_and_case_suffixes(spoken: str, expected: str) -> None:
    assert clean_transcript(spoken, restore_english=True) == expected


def test_strict_spelling_variants() -> None:
    assert restore_extra_english("రేంబో") == "rainbow"
    assert restore_extra_english("బ్లక్") == "black"


def test_native_words_and_names_are_not_converted() -> None:
    for text in ["గుడ్లు పెడతాయి", "చిన్న పిల్లలు", "కార్లను", "జేమ్స్", "స్ప్రింగ్ బాక్స్ తమ", "ఉన్నాయి ఇక్కడ"]:
        assert restore_extra_english(text) == text


def test_extra_restoration_respects_disable_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAANI_RESTORE_ENGLISH", "0")
    assert clean_transcript("పక్కన బాటిల్ ఉంది") == "పక్కన బాటిల్ ఉంది"
    assert clean_transcript("పక్కన బాటిల్ ఉంది", restore_english=False) == "పక్కన బాటిల్ ఉంది"


def test_extra_restoration_is_idempotent() -> None:
    once = clean_transcript("కలర్లు బాటిల్ మోడల్లో", restore_english=True)
    assert clean_transcript(once, restore_english=True) == once

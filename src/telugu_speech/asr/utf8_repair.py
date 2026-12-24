"""Repair Telugu characters whose leading UTF-8 bytes the decoder dropped.

The Telugu Whisper checkpoints in this project use a byte-level BPE
vocabulary in which the lead byte of most Telugu letters (0xE0) is its
own token, e.g. ర = E0 B0 B0 is the token for E0 B0 plus the token B0.
Occasionally the decoder emits the continuation byte(s) without that
lead token. Decoding then yields U+FFFD followed by the rest of the
word: "రేపు ఉదయం" came back as "\ufffdేపు ఉదయం".

The missing letter is still recoverable from the token ids, which the
decoded string has lost. This module re-reads the segment tokens as
bytes and, where a run of continuation bytes has no lead byte, restores
the character only when exactly one Telugu character can produce those
bytes:

* two continuation bytes b2 b3: E0 b2 b3 is the only possibility;
* one continuation byte b3: only Telugu characters (U+0C00-U+0C7F)
  whose UTF-8 ends in b3 are considered; when the next character is a
  dependent vowel sign, virama or other combining mark, only a base
  letter can precede it, so combining marks are excluded.

If more than one candidate remains, nothing is invented: the U+FFFD
stays, and text.postprocess removes only that marker.

Word texts are repaired from their own token spans (faster-whisper's
split_to_word_tokens). If those spans cannot be matched to the
segment's words, the segment is left unchanged.
"""

from __future__ import annotations

import re
import unicodedata

_TIMESTAMP = re.compile(r"<\|[^|]*\|>")
_EOT = 50257

_BYTE_DECODER: dict[str, int] | None = None
_TELUGU_BY_LAST_BYTE: dict[int, list[str]] | None = None


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode map used by byte-level BPE."""
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTE_DECODER = {chr(c): b for b, c in zip(bs, cs)}
    return _BYTE_DECODER


def _telugu_by_last_byte() -> dict[int, list[str]]:
    global _TELUGU_BY_LAST_BYTE
    if _TELUGU_BY_LAST_BYTE is None:
        table: dict[int, list[str]] = {}
        for cp in range(0x0C00, 0x0C80):
            char = chr(cp)
            if unicodedata.category(char) == "Cn":
                continue
            table.setdefault(char.encode("utf-8")[2], []).append(char)
        _TELUGU_BY_LAST_BYTE = table
    return _TELUGU_BY_LAST_BYTE


def _is_telugu_combining(char: str) -> bool:
    return "\u0c00" <= char <= "\u0c7f" and unicodedata.category(char) in {"Mn", "Mc"}


def _is_telugu_base(char: str) -> bool:
    return "\u0c00" <= char <= "\u0c7f" and unicodedata.category(char) in {"Lo", "Nd"}


def token_bytes(token_ids: list[int], id_to_token) -> bytes:
    """Raw bytes of the text tokens; timestamps and special tokens are skipped."""
    decoder = _byte_decoder()
    out = bytearray()
    for token in token_ids:
        if token >= _EOT:
            continue
        piece = id_to_token(int(token))
        if not piece:
            continue
        try:
            out.extend(decoder[ch] for ch in piece)
        except KeyError:
            continue
    return bytes(out)


def _restore_run(run: bytes, following: bytes) -> str | None:
    """The Telugu character an orphan continuation run stands for, if unique."""
    if len(run) == 2:
        try:
            char = (b"\xe0" + run).decode("utf-8")
        except UnicodeDecodeError:
            return None
        return char if "\u0c00" <= char <= "\u0c7f" and unicodedata.category(char) != "Cn" else None
    if len(run) != 1:
        return None
    candidates = list(_telugu_by_last_byte().get(run[0], ()))
    if following:
        try:
            next_char = following[:3].decode("utf-8")[:1]
        except UnicodeDecodeError:
            next_char = ""
        if next_char and _is_telugu_combining(next_char):
            candidates = [c for c in candidates if _is_telugu_base(c)]
    return candidates[0] if len(candidates) == 1 else None


def repair_utf8_bytes(data: bytes) -> str:
    """Decode UTF-8, restoring Telugu characters that lost their lead byte."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if 0x80 <= b <= 0xBF:
            j = i
            while j < n and 0x80 <= data[j] <= 0xBF:
                j += 1
            restored = _restore_run(data[i:j], data[j : j + 3])
            out.extend(restored.encode("utf-8") if restored else b"\xef\xbf\xbd")
            i = j
            continue
        if b >= 0xF0:
            length = 4
        elif b >= 0xE0:
            length = 3
        elif b >= 0xC0:
            length = 2
        else:
            length = 1
        chunk = data[i : i + length]
        if length > 1 and (len(chunk) < length or any(not 0x80 <= c <= 0xBF for c in chunk[1:])):
            # Lead byte without all its continuation bytes: the character
            # cannot be recovered. Drop the partial sequence as one marker
            # so its leftover bytes are not mistaken for an orphan tail.
            out.extend(b"\xef\xbf\xbd")
            i += 1
            j = i
            while j < n and 0x80 <= data[j] <= 0xBF and j - i < length - 1:
                j += 1
            i = j
            continue
        out.extend(chunk)
        i += length
    return out.decode("utf-8", errors="replace")


def repair_tokens(token_ids: list[int], id_to_token) -> str:
    return repair_utf8_bytes(token_bytes(list(token_ids), id_to_token))


def _split_words(tokenizer, tokens: list[int]) -> list[tuple[str, list[int]]]:
    words, word_tokens = tokenizer.split_to_word_tokens(list(tokens))
    pieces: list[tuple[str, list[int]]] = []
    for word, ids in zip(words, word_tokens):
        if ids and all(t >= tokenizer.timestamp_begin for t in ids):
            continue
        pieces.append((_TIMESTAMP.sub("", word), list(ids)))
    return pieces


def repair_segments(segments: list, model) -> list:
    """Repair dropped lead bytes in faster-whisper segments, in place.

    Only segments whose decoded text contains U+FFFD are touched.
    Returns the same list.
    """
    broken = [s for s in segments if "\ufffd" in str(getattr(s, "text", ""))]
    if not broken:
        return segments
    hf_tokenizer = getattr(model, "hf_tokenizer", None)
    if hf_tokenizer is None:
        return segments
    from faster_whisper.tokenizer import Tokenizer

    tokenizer = Tokenizer(hf_tokenizer, model.model.is_multilingual, task="transcribe", language="te")
    id_to_token = hf_tokenizer.id_to_token
    for segment in broken:
        tokens = list(getattr(segment, "tokens", None) or [])
        if not tokens:
            continue
        words = getattr(segment, "words", None) or []
        pieces = _split_words(tokenizer, tokens) if words else []
        aligned = bool(words) and len(pieces) == len(words) and all(
            piece.strip() == str(word.word).strip() for (piece, _ids), word in zip(pieces, words)
        )
        if words and not aligned:
            continue
        for (piece, ids), word in zip(pieces, words):
            if "\ufffd" in piece:
                fixed = repair_tokens(ids, id_to_token)
                lead = piece[: len(piece) - len(piece.lstrip())]
                trail = piece[len(piece.rstrip()) :]
                word.word = lead + fixed.strip() + trail
        if "\ufffd" in segment.text:
            fixed_text = repair_tokens(tokens, id_to_token)
            lead = segment.text[: len(segment.text) - len(segment.text.lstrip())]
            segment.text = lead + fixed_text.strip()
    return segments

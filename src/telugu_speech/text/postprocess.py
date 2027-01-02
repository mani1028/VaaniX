"""Telugu post-processing, applied AFTER ASR and BEFORE TTS input validation.

Two rules govern everything here:

1. Nothing is silently rewritten. ``postprocess()`` always returns both
   ``raw_text`` (exactly what the recogniser / caller gave, NFC-normalised
   only) and ``corrected_text``. A caller that wants the raw transcript
   uses ``raw_text``; a caller that wants the cleaned one uses
   ``corrected_text`` and can diff the two.
2. No invented corrections. The correction table ships EMPTY. A
   correction may only be added after it is counted on bench data
   (see ``docs/ACCURACY.md``) and the entry records its source.
   ``EXAMPLE_CORRECTIONS`` below are examples of the *shape* of an
   entry, clearly marked as NOT validated and NOT applied by default.

What post-processing does do by default (all measurable by the bench):
NFC normalisation, numeral/punctuation normalisation for scoring (via
``text.normalization.normalize_text``), and preserving Latin code-mixed
words instead of dropping them — the 20 Nov 2026 Andhra check recalled
0 of 53 marked English words, and dropping them is the single biggest
measured error class after script errors.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re

from telugu_speech.text.normalization import (
    CodeMixSpan,
    NormalizationConfig,
    find_code_mix_spans,
    normalize_text,
    prepare_tts_text,
)
from telugu_speech.text.unicode import is_telugu_char, to_nfc

MAX_TTS_CHARS = 2000
MAX_TTS_CHUNK_CHARS = 180

# Telugu sentence-enders. A chunk boundary may only fall on one of these
# (or on a hard length cap, in which case it falls on a word boundary).
_SENTENCE_END = re.compile(r"[।.?!\u0964]")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Correction:
    """One explicit, bench-validated script correction.

    ``source`` must name the bench set + clip count that justified it,
    e.g. ``"fleurs-te n=200: 14 occurrences, 12 fixed, 0 broken"``.
    An entry without a source is not a correction, it is a guess.
    """

    wrong: str
    right: str
    source: str


# The live correction table. EMPTY by design — see the module docstring.
# Add entries only after counting them on bench data.
CORRECTIONS: tuple[Correction, ...] = ()

# Shape examples only. NOT validated, NOT applied by default. Do not
# move these into CORRECTIONS without bench evidence per entry.
EXAMPLE_CORRECTIONS: tuple[Correction, ...] = (
    Correction(wrong="EXAMPLE", right="EXAMPLE", source="EXAMPLE — not validated, do not apply"),
    Correction(wrong="EXAMPLE", right="EXAMPLE", source="EXAMPLE — not validated, do not apply"),
    Correction(wrong="EXAMPLE", right="EXAMPLE", source="EXAMPLE — not validated, do not apply"),
)


@dataclass(frozen=True)
class PostProcessResult:
    raw_text: str
    corrected_text: str
    normalized_text: str
    code_mix_spans: tuple[CodeMixSpan, ...] = ()
    corrections_applied: tuple[str, ...] = ()

    @property
    def has_code_mix(self) -> bool:
        return bool(self.code_mix_spans)


def apply_corrections(text: str, corrections: tuple[Correction, ...] = CORRECTIONS) -> tuple[str, tuple[str, ...]]:
    """Apply whole-token corrections only. Returns (text, applied wrong-forms)."""
    applied: list[str] = []
    result = text
    for correction in corrections:
        if not correction.source or correction.source.startswith("EXAMPLE"):
            continue
        pattern = re.compile(rf"(?<!\S){re.escape(correction.wrong)}(?!\S)")
        if pattern.search(result):
            result = pattern.sub(correction.right, result)
            applied.append(correction.wrong)
    return result, tuple(applied)



# U+FFFD marks bytes the decoder could not turn into a character. When the
# recogniser drops the lead byte of a Telugu letter, the letter's own vowel
# sign or consonant bytes follow the marker, so deleting anything besides
# U+FFFD itself would delete recognised speech ("\ufffdేపు" would become
# "పు"). The letter is restored earlier, from the token bytes, by
# telugu_speech.asr.utf8_repair when that is unambiguous.


# Common English words/commands frequently spoken in Telugu-English code-mix
# (e.g. smart-glasses voice commands) that Whisper writes in Telugu script.
# Ordered longest-first at match time; only unambiguous loanwords are listed
# so native Telugu vocabulary is never altered. Disable with
# VAANI_RESTORE_ENGLISH=0 or restore_english=False.
ENGLISH_LOANWORD_MAP: dict[str, str] = {
    "గూగుల్ మ్యాప్స్": "Google Maps",
    "గూగుల్ మ్యాప్": "Google Maps",
    "వాషింగ్ మెషిన్": "washing machine",
    "గూగుల్": "Google",
    "యూట్యూబ్": "YouTube",
    "వాట్సాప్": "WhatsApp",
    "వైఫై": "WiFi",
    "బ్లూటూత్": "Bluetooth",
    "కెమెరా": "camera",
    "బ్యాటరీ": "battery",
    "వాల్యూమ్": "volume",
    "వాల్యూం": "volume",
    "ఫోన్": "phone",
    "మొబైల్": "mobile",
    "ఈమెయిల్": "email",
    "పాస్వర్డ్": "password",
    "అప్డేట్": "update",
    "డౌన్లోడ్": "download",
    "అప్లోడ్": "upload",
    "ఇంటర్నెట్": "internet",
    "స్క్రీన్": "screen",
    "ఛార్జర్": "charger",
    "చార్జర్": "charger",
    "ఛార్జింగ్": "charging",
    "చార్జింగ్": "charging",
    "స్పీకర్": "speaker",
    "మైక్రోఫోన్": "microphone",
    "హెడ్ఫోన్స్": "headphones",
    "స్టేటస్": "status",
    "పర్సెంటేజ్": "percentage",
    "అపాయింట్మెంట్": "appointment",
    "హాస్పిటల్": "hospital",
    "హాస్పటల్": "hospital",
    "డాక్టర్": "doctor",
    "ఆఫీస్": "office",
    "ఆఫీసు": "office",
    "మార్నింగ్": "morning",
    "టైమ్": "time",
    "టైం": "time",
    "మూవీ": "movie",
    "ట్రైలర్": "trailer",
    "బ్యాంక్": "bank",
    "టికెట్": "ticket",
    "హోటల్": "hotel",
    "రెస్టారెంట్": "restaurant",
    "అడ్రస్": "address",
    "నంబర్": "number",
    "నంబరు": "number",
    "నెంబర్": "number",
    "నెంబరు": "number",
    "క్యాలెండర్": "calendar",
    "రిమైండర్": "reminder",
    "కాంటాక్ట్": "contact",
    "ప్రొఫైల్": "profile",
    "అకౌంట్": "account",
    "లింక్": "link",
    "వెబ్సైట్": "website",
    "యాప్": "app",
    "లాప్టాప్": "laptop",
    "కంప్యూటర్": "computer",
    "మీటింగ్": "meeting",
    "మెసేజ్": "message",
    "లొకేషన్": "location",
    "నావిగేషన్": "navigation",
    "నోటిఫికేషన్": "notification",
    "సెట్టింగ్స్": "settings",
    "ఓపెన్": "open",
    "క్లోజ్": "close",
    "స్టార్ట్": "start",
    "స్టాప్": "stop",
    "పాజ్": "pause",
    "ప్లే": "play",
    "నెక్స్ట్": "next",
    "సెర్చ్": "search",
    "ఫోటో": "photo",
    "ఫొటో": "photo",
    "ఫోటోస్": "photos",
    "ఫోటోలు": "photos",
    "వీడియో": "video",
    "వీడియోస్": "videos",
    "వీడియోలు": "videos",
    "టైమర్": "timer",
    "అలారం": "alarm",
    "అలాం": "alarm",
    "అలార్మ్": "alarm",
    "అలారమ్": "alarm",
    "ప్లీజ్": "please",
    "థాంక్యూ": "thank you",
    "సారీ": "sorry",
    "ఓకే": "OK",
    # Everyday & noisy Tenglish loanwords verified against Telugu benchmarks
    "కలర్": "color",
    "కలరు": "color",
    "కలర్స్": "colors",
    "రోడ్": "road",
    "రోడ్డు": "road",
    "రోడ్స్": "roads",
    "షాప్": "shop",
    "షాపు": "shop",
    "షాప్స్": "shops",
    "చైర్": "chair",
    "చైర్స్": "chairs",
    "టేబుల్": "table",
    "టేబుల్స్": "tables",
    "వైట్": "white",
    "బ్లాక్": "black",
    "గ్రీన్": "green",
    "బ్లూ": "blue",
    "రెడ్": "red",
    "యెల్లో": "yellow",
    "ఎల్లో": "yellow",
    "పింక్": "pink",
    "ఆరెంజ్": "orange",
    "బ్రౌన్": "brown",
    "గ్రే": "grey",
    "ప్లేస్": "place",
    "ప్లేసెస్": "places",
    "బిల్డింగ్": "building",
    "బిల్డింగ్స్": "buildings",
    "ఫ్యామిలీ": "family",
    "కార్": "car",
    "కార్స్": "cars",
    "బైక్": "bike",
    "బైక్స్": "bikes",
    "లారీ": "lorry",
    "బస్": "bus",
    "బస్సు": "bus",
    "ఆటో": "auto",
    "ట్రైన్": "train",
    "ట్రాఫిక్": "traffic",
    "పార్కింగ్": "parking",
    "డెకరేషన్": "decoration",
    "డెకరేట్": "decorate",
    "గ్లాసెస్": "glasses",
    "జిమ్": "gym",
    "నేచర్": "nature",
    "సైడ్": "side",
    "సైడు": "side",
    "లైట్": "light",
    "లైట్స్": "lights",
    "లైట్లు": "lights",
    "లైటింగ్": "lighting",
    "రూమ్": "room",
    "రూం": "room",
    "రూమ్స్": "rooms",
    "గేట్": "gate",
    "గేటు": "gate",
    "బోర్డ్": "board",
    "బోర్డు": "board",
    "వాటర్": "water",
    "పెట్రోల్": "petrol",
    "సోఫా": "sofa",
    "టీవీ": "TV",
    "మెమొరీ": "memory",
    "మెమరీ": "memory",
    "జాబ్": "job",
    "జాబ్స్": "jobs",
    "ఎంప్లాయిస్": "employees",
    "ఎంప్లాయీస్": "employees",
    "ఫిష్": "fish",
    "మార్కెట్": "market",
    "ఫంక్షన్": "function",
    "డోర్": "door",
    "డోర్స్": "doors",
    "డోర్సు": "doors",
    "స్కూల్": "school",
    "స్కూలు": "school",
    "కాలేజ్": "college",
    "కాలేజీ": "college",
    "మెడికల్": "medical",
    "పోలీస్": "police",
    "స్టేషన్": "station",
    "ఎయిర్పోర్ట్": "airport",
    "ప్యాక్": "pack",
    "డెవలప్": "develop",
    "ఓన్లీ": "only",
    "అండ్": "and",
    "చెక్": "check",
    "కాల్": "call",
    "సెండ్": "send",
    "షేర్": "share",
    "సేవ్": "save",
    "డిలీట్": "delete",
    "క్యాన్సిల్": "cancel",
    "కన్ఫర్మ్": "confirm",
    "రికార్డ్": "record",
    "బెలూన్స్": "balloons",
    "సెలబ్రేషన్": "celebration",
    "ప్రాక్టీస్": "practice",
    "బ్యూటిఫుల్": "beautiful",
    "హ్యాపీ": "happy",
    "డిజైన్": "design",
    "సైజ్": "size",
    "ప్రైస్": "price",
    "క్వాలిటీ": "quality",
    "సర్వీస్": "service",
    "కస్టమర్": "customer",
    "మేనేజర్": "manager",
    "టీచర్": "teacher",
    "స్టూడెంట్స్": "students",
    "ఫ్రెండ్": "friend",
    "ఫ్రెండ్స్": "friends",
    "పార్క్": "park",
    "గార్డెన్": "garden",
    "ఫ్లవర్స్": "flowers",
    "ఫుడ్": "food",
    "కాఫీ": "coffee",
    "టీ": "tea",
    "టిఫిన్": "tiffin",
    "లంచ్": "lunch",
    "డిన్నర్": "dinner",
    "బ్రేక్ఫాస్ట్": "breakfast",
    "కిచెన్": "kitchen",
    "బెడ్రూమ్": "bedroom",
    "బాత్రూమ్": "bathroom",
    "ఫ్లోర్": "floor",
    "విండో": "window",
    "మిర్రర్": "mirror",
    "ఫ్యాన్": "fan",
    "ఏసీ": "AC",
    "ఫ్రిజ్": "fridge",
    "మెషిన్": "machine",
    "బటన్": "button",
    "నెట్వర్క్": "network",
    "సిగ్నల్": "signal",
    "డేటా": "data",
    "సిమ్": "SIM",
    "జీపీఎస్": "GPS",
    "యూపీఐ": "UPI",
    "ఓటీపీ": "OTP",
    "పీడీఎఫ్": "PDF",
    "ఆన్లైన్": "online",
    "ఆఫ్లైన్": "offline",
    "సిస్టమ్": "system",
    "సాఫ్ట్వేర్": "software",
    "హార్డ్వేర్": "hardware",
    "ప్రాబ్లమ్": "problem",
    "ప్రాబ్లం": "problem",
    "ఇష్యూ": "issue",
    "సొల్యూషన్": "solution",
    "ఐడియా": "idea",
    "ప్లాన్": "plan",
    "ప్రాజెక్ట్": "project",
    "రిపోర్ట్": "report",
    "ఫైల్": "file",
    "ఫోల్డర్": "folder",
    "వాయిస్": "voice",
    "ఆడియో": "audio",
    "టెక్స్ట్": "text",
    "లాంగ్వేజ్": "language",
    "ఇంగ్లీష్": "English",
    "ట్రాన్స్లేట్": "translate",
    "టైప్": "type",
    "క్లిక్": "click",
    "స్క్రోల్": "scroll",
    "జూమ్": "zoom",
    "బ్యాక్": "back",
    "హోమ్": "home",
    "మెనూ": "menu",
    "ఆప్షన్": "option",
    "లిస్ట్": "list",
    "ఆర్డర్": "order",
    "డెలివరీ": "delivery",
    "పేమెంట్": "payment",
    "బిల్": "bill",
    "బిల్లు": "bill",
    "డిస్కౌంట్": "discount",
    "ఆఫర్": "offer",
    "బుక్": "book",
    "బుకింగ్": "booking",
    "క్యాబ్": "cab",
    "డ్రైవర్": "driver",
    "రూట్": "route",
    "లెఫ్ట్": "left",
    "రైట్": "right",
    "స్ట్రెయిట్": "straight",
    "వెదర్": "weather",
    "టెంపరేచర్": "temperature",
    "న్యూస్": "news",
    "మ్యూజిక్": "music",
    "సాంగ్": "song",
    "సాంగ్స్": "songs",
    "గేమ్": "game",
    "గేమ్స్": "games",
    "క్రికెట్": "cricket",
    "మ్యాచ్": "match",
    "స్కోర్": "score",
    "టీమ్": "team",
    "గ్రూప్": "group",
    "చాట్": "chat",
    "పోస్ట్": "post",
    "లైక్": "like",
    "కామెంట్": "comment",
    "సబ్స్క్రైబ్": "subscribe",
    "ఛానల్": "channel",
    "ఛానెల్": "channel",
    "పాస్పోర్ట్": "passport",
    "వీసా": "visa",
    "ఫ్లైట్": "flight",
    "బ్యాగ్": "bag",
    "బ్యాగ్స్": "bags",
    "షూస్": "shoes",
    "షర్ట్": "shirt",
    "టీ-షర్ట్": "t-shirt",
    "టీషర్ట్": "t-shirt",
    "ప్యాంట్": "pant",
    "డ్రెస్": "dress",
    "వాచ్": "watch",
    "రింగ్": "ring",
    "గోల్డ్": "gold",
    "సిల్వర్": "silver",
    "ప్లాస్టిక్": "plastic",
    "గ్లాస్": "glass",
    "మెటల్": "metal",
    "పేపర్": "paper",
    "పెన్": "pen",
    "పెన్సిల్": "pencil",
    "నోట్బుక్": "notebook",
    "నోట్స్": "notes",
    # Noisy Andhra phone code-mix (eval/manifest.jsonl, 240 clips): each entry
    # was checked on the saved VaaniX predictions; together they lower overall
    # WER, CER and script-normalized WER. "క్రీమ్స్" also catches the drifted
    # spelling "క్రిమ్స్" through the phonetic fallback.
    "క్రీమ్స్": "creams",
    "డెంటల్": "dental",
    "వెజిటేబుల్స్": "vegetables",
}

# Native Telugu words that look phonetically close to English loanwords and
# must NEVER be rewritten by exact or fuzzy loanword restoration.
_AMBIGUOUS_TELUGU_BLOCKLIST: frozenset[str] = frozenset(
    {
        "పీస్",
        "కారు",
        "కాలు",
        "పాలు",
        "బాలు",
        "మాల",
        "కాలం",
        "పాఠం",
        "రాగం",
        "గారం",
        "కల",
        "నెల",
        "వెల",
    }
)

_TELUGU_CASE_SUFFIXES = ("నుంచి", "నుండి", "పైన", "లో", "తో", "కి", "కు", "ని", "ను", "పై")
_LOANWORD_SUFFIX_GROUP = "|".join(re.escape(s) for s in _TELUGU_CASE_SUFFIXES)

_LOANWORD_PATTERN = re.compile(
    r"(?<!\S)("
    + "|".join(re.escape(k) for k in sorted(ENGLISH_LOANWORD_MAP, key=len, reverse=True))
    + r")(" + _LOANWORD_SUFFIX_GROUP + r")?(?=$|[\s,.?!।])"
)

_PHONETIC_TRANS = str.maketrans(
    {
        "ీ": "ి",
        "ూ": "ు",
        "ే": "ె",
        "ో": "ొ",
        "ఖ": "క",
        "ఘ": "గ",
        "ఛ": "చ",
        "ఝ": "జ",
        "ఠ": "ట",
        "ఢ": "డ",
        "థ": "త",
        "ధ": "ద",
    }
)
_TRAILING_PUNCT = re.compile(r"^([^\s,.?!।]*)([,.?!।]*)$")


def _phonetic_loanword_key(token: str) -> str:
    """Normalise noisy Telugu vowel-length / aspiration / virama / anusvara drift."""
    key = token.translate(_PHONETIC_TRANS)
    if key.endswith("మ్"):
        key = key[:-2] + "ం"
    elif key.endswith("ము"):
        key = key[:-2] + "ం"
    if key.endswith(("ు", "్")) and len(key) >= 4:
        key = key[:-1]
    return key


def _build_fuzzy_loanword_table(mapping: dict[str, str]) -> dict[str, str]:
    """Build an unambiguous phonetic lookup table for single-word loanwords (>=4 chars)."""
    buckets: dict[str, set[str]] = {}
    blocked_keys = {_phonetic_loanword_key(w) for w in _AMBIGUOUS_TELUGU_BLOCKLIST}
    for te, en in mapping.items():
        if " " in te or len(te) < 4:
            continue
        k = _phonetic_loanword_key(te)
        if len(k) < 4 or k in blocked_keys:
            continue
        buckets.setdefault(k, set()).add(en)
    return {k: next(iter(vals)) for k, vals in buckets.items() if len(vals) == 1}


_FUZZY_LOANWORD_MAP: dict[str, str] = _build_fuzzy_loanword_table(ENGLISH_LOANWORD_MAP)


def _restore_fuzzy_tokens(text: str, fuzzy_table: dict[str, str]) -> str:
    """Apply conservative phonetic fallback for noisy Telugu-script English tokens."""
    if not fuzzy_table or not text:
        return text
    lines_out: list[str] = []
    for line in text.split(chr(10)):
        tokens_out: list[str] = []
        for raw_tok in line.split(" "):
            if not raw_tok or raw_tok.isascii():
                tokens_out.append(raw_tok)
                continue
            m = _TRAILING_PUNCT.match(raw_tok)
            if not m:
                tokens_out.append(raw_tok)
                continue
            body, punct = m.group(1), m.group(2)
            if len(body) < 4 or body in _AMBIGUOUS_TELUGU_BLOCKLIST:
                tokens_out.append(raw_tok)
                continue
            hit = fuzzy_table.get(_phonetic_loanword_key(body))
            if hit is not None:
                tokens_out.append(f"{hit}{punct}")
                continue
            matched = False
            for suf in _TELUGU_CASE_SUFFIXES:
                if body.endswith(suf) and len(body) - len(suf) >= 4:
                    stem = body[: -len(suf)]
                    if stem in _AMBIGUOUS_TELUGU_BLOCKLIST:
                        break
                    hit = fuzzy_table.get(_phonetic_loanword_key(stem))
                    if hit is not None:
                        tokens_out.append(f"{hit} {suf}{punct}")
                        matched = True
                        break
            if not matched:
                tokens_out.append(raw_tok)
        lines_out.append(" ".join(tokens_out))
    return chr(10).join(lines_out)


# ---------------------------------------------------------------------------
# Expanded English restoration (extra dictionary, strict spelling variants,
# plural and case suffixes). Runs after the original loanword restoration.
# ---------------------------------------------------------------------------
from telugu_speech.text.english_extra import EXTRA_ENGLISH_LOANWORDS

_EXTRA_LOOKUP: dict[str, str] = {
    k: v for k, v in {**ENGLISH_LOANWORD_MAP, **EXTRA_ENGLISH_LOANWORDS}.items() if " " not in k
}
_EXTRA_MARKS = frozenset("ఫషథధభఘఛఝఠఢ")
_PLURAL_SUFFIXES = ("ల్లు", "ళ్లు", "ళ్ళు", "లు")
_EXTRA_CASE_SUFFIXES = ("ల్లో", "లలో", "లో", "కి", "కు", "తో", "పై", "ని", "ను", "లా", "గా")
_PLURAL_BLOCK = frozenset({"గుడ్", "గుడు", "పిల్"})
_IRREGULAR_PLURALS = {"టేబుళ్లు": "tables", "టేబుళ్ళు": "tables"}
# బాక్స్ right after స్ప్రింగ్ is part of the name Springboks, not "box".
_CONTEXT_BLOCK = {"బాక్స్": {"స్ప్రింగ్", "స్ప్రింగ్‌"}}


def _extra_marker(token: str) -> bool:
    return "్" in token or "ై" in token or any(c in _EXTRA_MARKS for c in token)


def _extra_latin(token: str) -> str:
    from telugu_speech.asr.lm_decode import telugu_to_latin, _latin_key

    return _latin_key(telugu_to_latin(token))


def _build_variant_table() -> dict[str, str]:
    buckets: dict[str, set[str]] = {}
    for te, en in _EXTRA_LOOKUP.items():
        if len(te) < 4 or not _extra_marker(te):
            continue
        # Keyed by the first Telugu letter too, so జేమ్స్ never matches గేమ్స్.
        buckets.setdefault(te[0] + "|" + _extra_latin(te), set()).add(en)
    return {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}


_VARIANT_TABLE: dict[str, str] | None = None


def _variant_table() -> dict[str, str]:
    global _VARIANT_TABLE
    if _VARIANT_TABLE is None:
        _VARIANT_TABLE = _build_variant_table()
    return _VARIANT_TABLE


def _english_plural(en: str) -> str:
    if " " in en or not en.isalpha() or not en.islower():
        return en
    if en.endswith(("s", "x", "ch", "sh")):
        return en + "es"
    if en.endswith("y") and len(en) > 1 and en[-2] not in "aeiou":
        return en[:-1] + "ies"
    return en + "s"


def _plural_stem(stem: str) -> str | None:
    cands = [stem] if stem.endswith("్") else [stem + "్", stem]
    for c in cands:
        if c in _EXTRA_LOOKUP and len(c) >= 4 and c not in _PLURAL_BLOCK and (c.endswith("్") or len(c) >= 5):
            return c
    return None


def _restore_extra_token(body: str) -> str | None:
    if body in EXTRA_ENGLISH_LOANWORDS:
        return EXTRA_ENGLISH_LOANWORDS[body]
    if body in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[body]
    if len(body) < 4 or body in _AMBIGUOUS_TELUGU_BLOCKLIST:
        return None
    # plural: కలర్లు -> colors
    for suf in _PLURAL_SUFFIXES:
        if body.endswith(suf):
            stem = _plural_stem(body[: -len(suf)])
            if stem is not None:
                return _english_plural(_EXTRA_LOOKUP[stem])
            break
    # case suffix: మోడల్లో -> model లో
    for suf in _EXTRA_CASE_SUFFIXES:
        if body.endswith(suf) and len(body) - len(suf) >= 4:
            stem = body[: -len(suf)]
            if stem in _EXTRA_LOOKUP and (stem.endswith("్") or len(stem) >= 5):
                return f"{_EXTRA_LOOKUP[stem]} {suf}"
            for ps in _PLURAL_SUFFIXES:
                if stem.endswith(ps):
                    st2 = _plural_stem(stem[: -len(ps)])
                    if st2 is not None:
                        return f"{_english_plural(_EXTRA_LOOKUP[st2])} {suf}"
                    break
            break
    # strict spelling variant: identical transliteration, same first letter
    if _extra_marker(body):
        hit = _variant_table().get(body[0] + "|" + _extra_latin(body))
        if hit is not None:
            return hit
    return None


def restore_extra_english(text: str) -> str:
    """Restore additional English loanwords left in Telugu script."""
    if not text:
        return text
    lines_out: list[str] = []
    for line in text.split("\n"):
        tokens = line.split(" ")
        out: list[str] = []
        prev = ""
        for raw_tok in tokens:
            if not raw_tok or raw_tok.isascii():
                out.append(raw_tok)
                prev = raw_tok
                continue
            m = _TRAILING_PUNCT.match(raw_tok)
            if not m:
                out.append(raw_tok)
                prev = raw_tok
                continue
            body, punct = m.group(1), m.group(2)
            blocked = prev.strip(",.?!") in _CONTEXT_BLOCK.get(body, set())
            hit = None if blocked else _restore_extra_token(body)
            out.append(f"{hit}{punct}" if hit is not None else raw_tok)
            prev = body
        lines_out.append(" ".join(out))
    return "\n".join(lines_out)



def strip_broken_utf8(text: str) -> str:
    """Remove U+FFFD replacement characters, and nothing else."""
    if "�" not in text:
        return text
    return text.replace("�", "")


def restore_english_loanwords(
    text: str,
    mapping: dict[str, str] | None = None,
) -> str:
    """Convert common English commands/terms written in Telugu script to Latin.

    Matches whole tokens/phrases longest-first, then applies a conservative
    phonetic fallback for noisy Telugu-script spellings (vowel length,
    aspiration, anusvara, and trailing -u/virama drift) on tokens of 4+ chars.
    Ambiguous native Telugu words (such as 'పీస్' and 'కారు') are never
    rewritten.
    """
    if not text:
        return text

    def _replace(match: re.Match[str], table: dict[str, str]) -> str:
        word = table[match.group(1)]
        suffix = match.group(2)
        return f"{word} {suffix}" if suffix else word

    if mapping is None:
        replaced = _LOANWORD_PATTERN.sub(lambda m: _replace(m, ENGLISH_LOANWORD_MAP), text)
        return _restore_fuzzy_tokens(replaced, _FUZZY_LOANWORD_MAP)
    if not mapping:
        return text
    pattern = re.compile(
        r"(?<!\S)("
        + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
        + r")(" + _LOANWORD_SUFFIX_GROUP + r")?(?=$|[\s,.?!।])"
    )
    replaced = pattern.sub(lambda m: _replace(m, mapping), text)
    return _restore_fuzzy_tokens(replaced, _build_fuzzy_loanword_table(mapping))


def _restore_english_enabled() -> bool:
    raw = os.environ.get("VAANI_RESTORE_ENGLISH", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def clean_transcript(
    text: str,
    corrections: tuple[Correction, ...] = CORRECTIONS,
    *,
    restore_english: bool | None = None,
) -> str:
    """Clean one ASR transcript for the API response (and the bench).

    Applies NFC normalisation, strips broken UTF-8 replacement artifacts
    (U+FFFD), collapses per-line whitespace, removes empty lines, applies
    the correction table, and optionally restores unambiguous English
    loanwords/commands written in Telugu script (controlled by
    restore_english or VAANI_RESTORE_ENGLISH, default on).

    Digits, existing Latin code-mixed words, and punctuation are kept as
    spoken. Sentence-per-line structure is preserved and the function is
    idempotent.
    """
    do_restore = _restore_english_enabled() if restore_english is None else restore_english
    lines: list[str] = []
    for line in strip_broken_utf8(to_nfc(text)).split("\n"):
        cleaned = _WHITESPACE.sub(" ", line).strip()
        if do_restore:
            cleaned = restore_english_loanwords(cleaned)
            cleaned = restore_extra_english(cleaned)
        cleaned, _applied = apply_corrections(cleaned, corrections)
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def postprocess(text: str, corrections: tuple[Correction, ...] = CORRECTIONS) -> PostProcessResult:
    """NFC-normalise, apply the (empty-by-default) correction table, score-normalise.

    Latin tokens are preserved exactly — they are never dropped,
    transliterated, or lower-cased here (scoring lower-cases via the
    normalizer; the raw/corrected text keeps the caller's casing).
    """
    raw = _WHITESPACE.sub(" ", to_nfc(text)).strip()
    corrected, applied = apply_corrections(raw, corrections)
    _raw_norm, normalized = normalize_text(corrected, NormalizationConfig())
    return PostProcessResult(
        raw_text=raw,
        corrected_text=corrected,
        normalized_text=normalized,
        code_mix_spans=find_code_mix_spans(corrected),
        corrections_applied=applied,
    )


@dataclass(frozen=True)
class TextSpan:
    text: str
    script: str  # "telugu" | "latin" | "other"
    start: int
    end: int


def split_telugu_latin_spans(text: str) -> tuple[TextSpan, ...]:
    """Split text into Telugu / Latin / other spans for TTS.

    Latin words are spoken with a Latin fallback instead of being
    mangled by the Telugu voice or dropped. Honest limit: no English
    TTS voice is installed, so the fallback is the same Telugu voice
    reading Latin letters — documented in docs/ACCURACY.md, not hidden.
    The split itself is exact and lossless: concatenating the spans
    reproduces the input.
    """
    spans: list[TextSpan] = []
    current_script: str | None = None
    start = 0
    for index, char in enumerate(text):
        if "A" <= char <= "Z" or "a" <= char <= "z":
            script = "latin"
        elif is_telugu_char(char):
            script = "telugu"
        elif char.isspace() or char.isdigit() or char in "।.?!" :
            script = current_script or "other"
        else:
            script = "other"
        if current_script is None:
            current_script, start = script, index
        elif script != current_script:
            spans.append(TextSpan(text[start:index], current_script, start, index))
            current_script, start = script, index
    if current_script is not None:
        spans.append(TextSpan(text[start:], current_script, start, len(text)))
    return tuple(spans)


def chunk_for_tts(text: str, max_chars: int = MAX_TTS_CHUNK_CHARS) -> list[str]:
    """Split spoken Telugu text into <=180-char chunks.

    Boundaries fall on Telugu sentence-enders first, then on word
    boundaries — never mid-word. Numbers/dates/money are expanded via
    the existing ``prepare_tts_text`` (lakh/crore, ₹, ordinals); that
    logic is delegated, not re-implemented here. Raises ValueError on
    empty input and on text over 2000 chars, naming the limit.
    """
    if not text or not text.strip():
        raise ValueError("empty text: nothing to speak")
    if len(text) > MAX_TTS_CHARS:
        raise ValueError(f"text is {len(text)} chars, max is {MAX_TTS_CHARS}")
    if max_chars < 1 or max_chars > MAX_TTS_CHARS:
        raise ValueError(f"max_chars must be 1..{MAX_TTS_CHARS}")
    spoken = prepare_tts_text(text)
    chunks: list[str] = []
    current = ""
    for sentence in _split_sentences(spoken):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip() if current else sentence
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(sentence) <= max_chars:
            current = sentence
            continue
        # One long sentence: split on word boundaries only.
        for word in sentence.split(" "):
            if not word:
                continue
            if len(current) + len(word) + 1 <= max_chars:
                current = f"{current} {word}".strip() if current else word
            else:
                if current:
                    chunks.append(current)
                current = word
    if current:
        chunks.append(current)
    return chunks


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        parts.append(text[start : match.end()])
        start = match.end()
    if start < len(text):
        parts.append(text[start:])
    return parts

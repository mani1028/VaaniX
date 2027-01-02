"""N-gram language-model decoding and custom-word correction for the accurate ASR engine.

Language model (on by default, ``VAANI_ASR_LM=0`` turns it off):
  CTC beam search (pyctcdecode) rescored by a 3-gram word KenLM trained on
  CC0-1.0 Telugu text (AI4Bharat IndicCorp v2). Needs the optional packages
  ``kenlm`` and ``pyctcdecode`` and the LM file. If anything is missing the
  engine keeps greedy CTC decoding.

Custom words (opt-in):
  ``VAANI_CUSTOM_WORDS`` points at a UTF-8 file with one word or phrase per
  line. A request can add words with the ``vocabulary`` form field, or with
  OpenAI's ``prompt`` field (comma-separated words or phrases). Near-miss
  Telugu-script words in the transcript are rewritten to the given spelling.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
from pathlib import Path
import re
import threading
import unicodedata

_LOG = logging.getLogger(__name__)

LM_FILENAME = "telugu_3gram.bin"
DEFAULT_ALPHA = 0.2
DEFAULT_BETA = 0.8
DEFAULT_UNK_OFFSET = -2.0
DEFAULT_BEAM_WIDTH = 32

_request_words: ContextVar[tuple[str, ...]] = ContextVar("vaani_request_custom_words", default=())


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def lm_enabled() -> bool:
    """LM beam search is on by default; VAANI_ASR_LM=0 turns it off."""
    raw = os.environ.get("VAANI_ASR_LM", "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        _LOG.warning("Ignoring invalid %s=%r", name, raw)
        return default


# Default download location. The user uploads the built file as a release asset
# (see docs/BENCHMARK.md). A missing asset just means greedy decoding.
DEFAULT_LM_URL = (
    "https://github.com/mani1028/VaaniX/releases/download/asr-lm-v1/telugu_3gram.bin"
)
_download_failed_at: dict[str, float] = {}
_DOWNLOAD_RETRY_SECS = 600.0


def _cache_lm_path() -> Path:
    cache_root = Path(os.environ.get("VAANI_CACHE_DIR", Path.home() / ".cache" / "vaani"))
    return cache_root / "telugu-asr-lm" / LM_FILENAME


def download_lm(url: str | None = None, dest: Path | None = None, timeout: float = 60.0) -> Path | None:
    """Download the LM into the cache. Returns None on any failure (quiet fallback)."""
    import time
    import urllib.request

    url = url or os.environ.get("VAANI_ASR_LM_URL", "").strip() or DEFAULT_LM_URL
    dest = dest or _cache_lm_path()
    if os.environ.get("VAANI_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return None
    last = _download_failed_at.get(url)
    if last is not None and time.time() - last < _DOWNLOAD_RETRY_SECS:
        return None
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "vaanix-asr-lm"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fout:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        if tmp.stat().st_size < 1024:
            raise OSError("downloaded language model is too small")
        tmp.replace(dest)
        _download_failed_at.pop(url, None)
        return dest
    except Exception as exc:
        _download_failed_at[url] = time.time()
        tmp.unlink(missing_ok=True)
        _LOG.info("Telugu language model not downloaded from %s (%s); using greedy decoding.", url, exc)
        return None


def missing_lm_packages() -> list[str]:
    """Names of the optional LM decoder packages that are not installed."""
    import importlib.util

    missing = []
    if importlib.util.find_spec("pyctcdecode") is None:
        missing.append("pyctcdecode")
    if importlib.util.find_spec("kenlm") is None:
        missing.append("a KenLM module (camel-kenlm)")
    return missing


def resolve_lm_path(download: bool = True) -> Path | None:
    explicit = os.environ.get("VAANI_ASR_LM_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    project_root = Path(__file__).resolve().parents[3]
    cache_root = Path(os.environ.get("VAANI_CACHE_DIR", Path.home() / ".cache" / "vaani"))
    for candidate in (
        project_root / "models" / "telugu-asr-lm" / LM_FILENAME,
        cache_root / "telugu-asr-lm" / LM_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    if download:
        return download_lm()
    return None


class LmBeamDecoder:
    """pyctcdecode beam search with a KenLM word n-gram model."""

    def __init__(self, labels: list[str], lm_path: Path) -> None:
        import pyctcdecode  # optional dependency

        self.alpha = _float_env("VAANI_ASR_LM_ALPHA", DEFAULT_ALPHA)
        self.beta = _float_env("VAANI_ASR_LM_BETA", DEFAULT_BETA)
        self.unk_offset = _float_env("VAANI_ASR_LM_UNK", DEFAULT_UNK_OFFSET)
        self.beam_width = max(1, int(_float_env("VAANI_ASR_LM_BEAM", DEFAULT_BEAM_WIDTH)))
        self.hotword_weight = _float_env("VAANI_CUSTOM_WORDS_HOTWORD_WEIGHT", 0.0)
        self._decoder = pyctcdecode.build_ctcdecoder(
            labels,
            kenlm_model_path=str(lm_path),
            alpha=self.alpha,
            beta=self.beta,
            unk_score_offset=self.unk_offset,
        )
        self.lm_path = lm_path

    def decode(self, logprobs, hotwords: list[str] | None = None) -> str:
        kwargs = {}
        if hotwords and self.hotword_weight > 0:
            kwargs = {"hotwords": list(hotwords), "hotword_weight": self.hotword_weight}
        return self._decoder.decode(logprobs, beam_width=self.beam_width, **kwargs)


def labels_from_vocab(vocab: dict[int, str], blank_id: int) -> list[str]:
    labels = [""] * (max(max(vocab), blank_id) + 1)
    for idx, tok in vocab.items():
        labels[idx] = "" if (tok == "<blk>" or idx == blank_id) else tok
    labels[blank_id] = ""
    return labels


# ---------------------------------------------------------------------------
# Custom words
# ---------------------------------------------------------------------------

_SPLIT_RE = re.compile(r"[,;\n\r]+")
_PUNCT_STRIP = ".,!?;:\"'()[]{}…"


def parse_word_list(text: str | None) -> tuple[str, ...]:
    if not text:
        return ()
    out: list[str] = []
    for part in _SPLIT_RE.split(text):
        w = unicodedata.normalize("NFC", " ".join(part.split())).strip()
        if w and not w.startswith("#") and w not in out:
            out.append(w)
    return tuple(out[:500])


_file_cache: dict[str, tuple[float, tuple[str, ...]]] = {}
_file_lock = threading.Lock()


def server_custom_words() -> tuple[str, ...]:
    path = os.environ.get("VAANI_CUSTOM_WORDS", "").strip()
    if not path:
        return ()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return ()
    with _file_lock:
        hit = _file_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
    try:
        words = parse_word_list(Path(path).read_text(encoding="utf-8"))
    except OSError:
        words = ()
    with _file_lock:
        _file_cache[path] = (mtime, words)
    return words


@contextmanager
def request_custom_words(*texts: str | None):
    words: list[str] = []
    for t in texts:
        for w in parse_word_list(t):
            if w not in words:
                words.append(w)
    token = _request_words.set(tuple(words))
    try:
        yield
    finally:
        _request_words.reset(token)


def active_custom_words() -> tuple[str, ...]:
    words = list(server_custom_words())
    for w in _request_words.get():
        if w not in words:
            words.append(w)
    return tuple(words)


def _levenshtein(a: str, b: str, limit: int) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            best = min(best, v)
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def _max_edits(target: str) -> int:
    n = len(target)
    if n < 4:
        return 0
    if n < 7:
        return 1
    return 2


def _core(token: str) -> tuple[str, str, str]:
    start = 0
    end = len(token)
    while start < end and token[start] in _PUNCT_STRIP:
        start += 1
    while end > start and token[end - 1] in _PUNCT_STRIP:
        end -= 1
    return token[:start], token[start:end], token[end:]


def apply_custom_words(text: str, words) -> str:
    """Rewrite near-miss spans to the custom spelling. Conservative by design."""
    if not text or not words:
        return text
    singles = [w for w in words if " " not in w]
    english = _english_words(words)
    english_keys = {w: _latin_key(w) for w in english}
    phrases = sorted((w for w in words if " " in w), key=lambda w: -len(w.split()))
    exact = {unicodedata.normalize("NFC", w) for w in words}
    lines_out = []
    for line in text.split("\n"):
        toks = line.split(" ")
        cores = [_core(t) for t in toks]
        used = [False] * len(toks)
        removed = [False] * len(toks)
        for phrase in phrases:
            k = len(phrase.split())
            target = phrase.replace(" ", "")
            limit = _max_edits(target)
            if limit == 0:
                continue
            for i in range(0, len(toks) - k + 1):
                if any(used[i : i + k]) or any(not cores[j][1] for j in range(i, i + k)):
                    continue
                span = "".join(cores[j][1] for j in range(i, i + k))
                joined = " ".join(cores[j][1] for j in range(i, i + k))
                if joined == phrase:
                    for j in range(i, i + k):
                        used[j] = True
                    continue
                if _levenshtein(span, target, limit) <= limit:
                    toks[i] = cores[i][0] + phrase + cores[i + k - 1][2]
                    for j in range(i + 1, i + k):
                        removed[j] = True
                    for j in range(i, i + k):
                        used[j] = True
        for i in range(len(toks)):
            if used[i]:
                continue
            pre, core, post = _core(toks[i])
            if not core or core in exact:
                continue
            if core.isascii():
                continue  # already Latin: leave the model's spelling alone
            best = None
            best_d = 10**6
            ties = 0
            for w in singles:
                if core.isascii() and w[:1].lower() != core[:1].lower():
                    continue
                limit = _max_edits(w)
                if limit == 0:
                    continue
                d = _levenshtein(core, w, limit)
                if d <= limit:
                    if d < best_d:
                        best, best_d, ties = w, d, 1
                    elif d == best_d:
                        ties += 1
            if best is not None and ties == 1:
                toks[i] = pre + best + post
            elif best is None and english and _is_telugu(core):
                rom = telugu_to_latin(core)
                key = _latin_key(rom)
                if len(key) >= 4:
                    eb, ed, et = None, 10**6, 0
                    for w, wk in english_keys.items():
                        if len(wk) < 4 or wk[0] != key[0] or (wk == key and core == w):
                            continue
                        # A Telugu token ending in a vowel is usually a native word;
                        # do not map it onto an English word ending in a consonant.
                        if rom[-1:] in "aeiou" and wk[-1:] not in "aeiou":
                            continue
                        # 'point' (పాయింట్) must not become 'paint'.
                        if "yi" in rom and "y" not in wk:
                            continue
                        limit = 0 if len(wk) < 5 else 1
                        d = _levenshtein(key, wk, limit)
                        if False and d > limit and len(wk) >= 5:
                            sk, sw = _skeleton(key), _skeleton(wk)
                            if len(sw) >= 3 and sk == sw:
                                d = limit
                        if d <= limit:
                            if d < ed:
                                eb, ed, et = w, d, 1
                            elif d == ed:
                                et += 1
                    if eb is not None and et == 1 and core.lower() != eb.lower():
                        toks[i] = pre + eb + post
        lines_out.append(" ".join(t for t, rm in zip(toks, removed) if not rm))
    return "\n".join(lines_out)


# ---------------------------------------------------------------------------
# English custom words: compare a rough Latin transliteration of Telugu-script
# tokens with the Latin custom word (after English restoration has run).
# ---------------------------------------------------------------------------

_TE_VOWELS = {
    "అ": "a", "ఆ": "a", "ఇ": "i", "ఈ": "i", "ఉ": "u", "ఊ": "u", "ఋ": "ru",
    "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
}
_TE_SIGNS = {
    "ా": "a", "ి": "i", "ీ": "i", "ు": "u", "ూ": "u", "ృ": "ru",
    "ె": "e", "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au",
}
_TE_CONS = {
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "n",
    "చ": "ch", "ఛ": "ch", "జ": "j", "ఝ": "jh", "ఞ": "n",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
    "ప": "p", "ఫ": "f", "బ": "b", "భ": "bh", "మ": "m",
    "య": "y", "ర": "r", "ఱ": "r", "ల": "l", "ళ": "l", "వ": "v",
    "శ": "s", "ష": "sh", "స": "s", "హ": "h",
}
_VIRAMA = "్"
_NASAL = {"ం": "n", "ఁ": "n", "ః": "h"}


def telugu_to_latin(text: str) -> str:
    out: list[str] = []
    chars = list(text)
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch in _TE_CONS:
            out.append(_TE_CONS[ch])
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt == _VIRAMA:
                i += 2
                continue
            if nxt in _TE_SIGNS:
                out.append(_TE_SIGNS[nxt])
                i += 2
                continue
            out.append("a")
            i += 1
            continue
        if ch in _TE_VOWELS:
            out.append(_TE_VOWELS[ch])
        elif ch in _NASAL:
            out.append(_NASAL[ch])
        elif ch.isascii():
            out.append(ch.lower())
        i += 1
    return "".join(out)


def _latin_key(text: str) -> str:
    s = text.lower()
    s = s.replace("sch", "sk").replace("ph", "f").replace("ck", "k")
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = re.sub(r"g(?=[eiy])", "j", s)
    for a, b in (("c", "k"), ("q", "k"), ("x", "ks"), ("w", "v"), ("z", "j"), ("sh", "s")):
        s = s.replace(a, b)
    s = re.sub(r"[^a-z]", "", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    if len(s) > 3 and s.endswith("e"):
        s = s[:-1]
    return s


def _skeleton(key: str) -> str:
    return re.sub(r"[aeiou]", "", key)


def _is_telugu(text: str) -> bool:
    return any("\u0C00" <= c <= "\u0C7F" for c in text)


def _english_words(words) -> list[str]:
    return [w for w in words if w.isascii() and any(c.isalpha() for c in w)]

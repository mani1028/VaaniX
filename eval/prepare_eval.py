#!/usr/bin/env python3
"""Build the 240-clip VaaniX Telugu & Tenglish evaluation set.

Sources (all openly licensed):
1. IISc Vaani Project — Andhra Pradesh (SujithPulikodan/Vaani-sample-data), CC-BY-4.0
   120 clips: noisy real-world phone-recorded Telugu + Tenglish code-mix (95 with
   marked English words + 25 noisy conversational Telugu), max 2 clips/speaker.
2. Google FLEURS te_in test split (google/fleurs), CC-BY-4.0
   60 clips: clean read-speech Telugu benchmark.
3. OpenSLR 66 Telugu (openslr.org/66, mirrored at deboleen6/telugu_OpenSLR), CC-BY-SA-4.0
   60 clips: crowdsourced everyday Telugu speech.

Audio is extracted as 16 kHz mono PCM16 WAV under eval/.cache/audio/ (gitignored).
The manifest is written to eval/manifest.jsonl.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import tarfile
import tempfile
import urllib.request
import wave
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
AUDIO_DIR = EVAL_DIR / ".cache" / "audio"
MANIFEST_PATH = EVAL_DIR / "manifest.jsonl"

VAANI_LOCAL_PARQUET = (
    REPO_ROOT / "data" / "raw" / "research" / "vaani-andhra" / "audio" / "train-00000-of-00001.parquet"
)
VAANI_PARQUET_URL = (
    "https://huggingface.co/datasets/SujithPulikodan/Vaani-sample-data/resolve/main/"
    "audio/train-00000-of-00001.parquet"
)
FLEURS_TSV_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/te_in/test.tsv"
FLEURS_TAR_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/te_in/audio/test.tar.gz"
OPENSLR66_HF_PARQUET = (
    "https://huggingface.co/datasets/deboleen6/telugu_OpenSLR/resolve/main/"
    "data/train-00000-of-00002.parquet"
)

_TAGS = re.compile(
    r"</?(?:noise|pause|talking|static_noise|child_yelling|phone_ringing|music|laughter|cough|applause|babble|unintelligible)[^>]*>",
    re.IGNORECASE,
)
_BRACKETS = re.compile(r"\[[^\]]*\]")
_BRACES = re.compile(r"\{([^}]*)\}")
_ASCII_WORD = re.compile(r"^[A-Za-z][A-Za-z0-9_'\- ]*$")


def decode_to_wav16k(raw_bytes: bytes, out_path: Path) -> float:
    """Decode any audio bytes via PyAV to 16 kHz mono PCM16 WAV. Returns duration in seconds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(io.BytesIO(raw_bytes))
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.reshape(-1))
    container.close()
    if not chunks:
        raise ValueError("empty audio after decode")
    pcm = np.concatenate(chunks).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())
    return len(pcm) / 16000.0


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "VaaniX-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
    return dest


def parse_vaani_transcript(raw: str) -> tuple[str, list[str], list[list[str]]]:
    cleaned = _TAGS.sub(" ", raw)
    cleaned = _BRACKETS.sub(" ", cleaned)
    cleaned = cleaned.replace("--", " ")

    gloss_pairs: list[list[str]] = []
    english_words: list[str] = []
    tokens = cleaned.split()
    last_telugu: str | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("{"):
            group = [tok]
            while not group[-1].endswith("}") and i + 1 < len(tokens):
                i += 1
                group.append(tokens[i])
            inner = " ".join(group).strip("{}").strip()
            inner_norm = inner.replace("_", " ").strip()
            if inner_norm and _ASCII_WORD.match(inner_norm):
                eng_low = inner_norm.lower()
                for part in eng_low.split():
                    part = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", part)
                    if part:
                        english_words.append(part)
                if last_telugu:
                    gloss_pairs.append([last_telugu, eng_low])
        else:
            stripped = re.sub(r"[.,?!।\"'()]+", "", tok).strip()
            if stripped and any("\u0c00" <= ch <= "\u0c7f" for ch in stripped):
                last_telugu = stripped
        i += 1

    ref = _BRACES.sub(" ", cleaned)
    ref = re.sub(r"\s+", " ", ref).strip()
    return ref, english_words, gloss_pairs


def prepare_vaani(rng: random.Random, target_total: int = 120, target_codemix: int = 95) -> list[dict]:
    parquet_path = VAANI_LOCAL_PARQUET
    tmp_parquet: Path | None = None
    if not parquet_path.exists():
        print(f"Downloading Vaani Andhra parquet from {VAANI_PARQUET_URL} ...", flush=True)
        tmp_parquet = Path(tempfile.mkdtemp(prefix="vaani_dl_")) / "train.parquet"
        download_file(VAANI_PARQUET_URL, tmp_parquet)
        parquet_path = tmp_parquet

    table = pq.read_table(parquet_path)
    codemix_rows: list[int] = []
    pure_rows: list[int] = []
    for idx in range(table.num_rows):
        dur = float(table["duration"][idx].as_py() or 0.0)
        raw_tr = str(table["transcript"][idx].as_py() or "")
        if not (3.0 <= dur <= 13.0) or not raw_tr.strip():
            continue
        ref, eng_words, _pairs = parse_vaani_transcript(raw_tr)
        if len(ref.split()) < 4:
            continue
        if eng_words:
            codemix_rows.append(idx)
        else:
            pure_rows.append(idx)

    rng.shuffle(codemix_rows)
    rng.shuffle(pure_rows)

    selected: list[int] = []
    spk_counts: dict[str, int] = defaultdict(int)
    for pool, limit in ((codemix_rows, target_codemix), (pure_rows, target_total - target_codemix)):
        picked = 0
        for idx in pool:
            spk = str(table["speakerID"][idx].as_py() or "unknown")
            if spk_counts[spk] >= 2:
                continue
            selected.append(idx)
            spk_counts[spk] += 1
            picked += 1
            if picked >= limit:
                break

    entries: list[dict] = []
    for i, idx in enumerate(selected):
        uid = f"vaani_{i:03d}"
        out_wav = AUDIO_DIR / "vaani_andhra_codemix" / f"{uid}.wav"
        if out_wav.exists():
            with wave.open(str(out_wav), "rb") as wf:
                dur = wf.getnframes() / wf.getframerate()
        else:
            audio_cell = table["audio"][idx].as_py()
            raw_bytes = audio_cell["bytes"] if isinstance(audio_cell, dict) else audio_cell
            dur = decode_to_wav16k(raw_bytes, out_wav)
        raw_tr = str(table["transcript"][idx].as_py() or "")
        ref, eng_words, gloss_pairs = parse_vaani_transcript(raw_tr)
        entries.append(
            {
                "id": uid,
                "slice": "vaani_andhra_codemix",
                "audio": str(out_wav.relative_to(REPO_ROOT)),
                "reference": ref,
                "reference_raw": raw_tr,
                "english_words": eng_words,
                "gloss_pairs": gloss_pairs,
                "duration_s": round(dur, 3),
                "speaker_id": str(table["speakerID"][idx].as_py() or ""),
                "source": "SujithPulikodan/Vaani-sample-data (IISc Vaani Project, Andhra Pradesh)",
                "source_id": str(table["file_name"][idx].as_py() or idx),
                "license": "CC-BY-4.0",
                "style": "noisy_phone_codemix" if eng_words else "noisy_phone_telugu",
            }
        )

    if tmp_parquet is not None and tmp_parquet.exists():
        tmp_parquet.unlink(missing_ok=True)
        tmp_parquet.parent.rmdir()
    print(f"Prepared Vaani Andhra: {len(entries)} clips ({sum(1 for e in entries if e['english_words'])} code-mix)", flush=True)
    return entries


def prepare_fleurs(rng: random.Random, target: int = 60) -> list[dict]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="fleurs_dl_"))
    try:
        tsv_path = download_file(FLEURS_TSV_URL, tmp_dir / "test.tsv")
        rows: list[tuple[str, str, str]] = []
        for line in tsv_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 4:
                utt_id, fname, raw_tr = parts[0], parts[1], parts[2]
                if raw_tr.strip():
                    rows.append((utt_id, fname, raw_tr.strip()))
        rng.shuffle(rows)
        wanted = {fname: (utt_id, tr) for utt_id, fname, tr in rows[: target + 25]}

        tar_path = download_file(FLEURS_TAR_URL, tmp_dir / "test.tar.gz")
        entries: list[dict] = []
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = os.path.basename(member.name)
                if base not in wanted:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_bytes = fobj.read()
                uid = f"fleurs_{len(entries):03d}"
                out_wav = AUDIO_DIR / "fleurs_te_test" / f"{uid}.wav"
                dur = decode_to_wav16k(raw_bytes, out_wav)
                if not (2.0 <= dur <= 20.0):
                    out_wav.unlink(missing_ok=True)
                    continue
                utt_id, tr = wanted[base]
                entries.append(
                    {
                        "id": uid,
                        "slice": "fleurs_te_test",
                        "audio": str(out_wav.relative_to(REPO_ROOT)),
                        "reference": tr,
                        "english_words": [],
                        "gloss_pairs": [],
                        "duration_s": round(dur, 3),
                        "speaker_id": utt_id,
                        "source": "google/fleurs (te_in test)",
                        "source_id": base,
                        "license": "CC-BY-4.0",
                        "style": "clean_read_telugu",
                    }
                )
                if len(entries) >= target:
                    break
        print(f"Prepared FLEURS te_in test: {len(entries)} clips", flush=True)
        return entries
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()


def prepare_openslr66(rng: random.Random, target: int = 60) -> list[dict]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="openslr66_hf_"))
    try:
        print(f"Downloading OpenSLR 66 Telugu parquet from HF ...", flush=True)
        pq_path = download_file(OPENSLR66_HF_PARQUET, tmp_dir / "openslr66.parquet")
        table = pq.read_table(pq_path)
        cols = table.column_names
        text_col = next((c for c in ("sentence", "text", "transcript", "transcription") if c in cols), None)
        audio_col = next((c for c in ("audio", "speech", "wav") if c in cols), None)
        if not text_col or not audio_col:
            raise RuntimeError(f"Unexpected OpenSLR parquet columns: {cols}")
        indices = list(range(table.num_rows))
        rng.shuffle(indices)
        entries: list[dict] = []
        for idx in indices:
            tr = str(table[text_col][idx].as_py() or "").strip()
            if len(tr.split()) < 3:
                continue
            audio_cell = table[audio_col][idx].as_py()
            raw_bytes = audio_cell["bytes"] if isinstance(audio_cell, dict) else audio_cell
            if not raw_bytes:
                continue
            uid = f"openslr66_{len(entries):03d}"
            out_wav = AUDIO_DIR / "openslr66_te" / f"{uid}.wav"
            dur = decode_to_wav16k(raw_bytes, out_wav)
            if not (2.0 <= dur <= 15.0):
                out_wav.unlink(missing_ok=True)
                continue
            src_id = audio_cell.get("path", str(idx)) if isinstance(audio_cell, dict) else str(idx)
            entries.append(
                {
                    "id": uid,
                    "slice": "openslr66_te",
                    "audio": str(out_wav.relative_to(REPO_ROOT)),
                    "reference": tr,
                    "english_words": [],
                    "gloss_pairs": [],
                    "duration_s": round(dur, 3),
                    "speaker_id": Path(str(src_id)).stem[:10],
                    "source": "OpenSLR 66 Crowdsourced Telugu (deboleen6/telugu_OpenSLR)",
                    "source_id": str(src_id),
                    "license": "CC-BY-SA-4.0",
                    "style": "crowdsourced_telugu",
                }
            )
            if len(entries) >= target:
                break
        print(f"Prepared OpenSLR 66 Telugu: {len(entries)} clips", flush=True)
        return entries
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        if tmp_dir.exists():
            tmp_dir.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the 240-clip VaaniX Telugu eval set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    all_entries: list[dict] = []
    all_entries.extend(prepare_vaani(rng, target_total=120, target_codemix=95))
    all_entries.extend(prepare_fleurs(rng, target=60))
    all_entries.extend(prepare_openslr66(rng, target=60))

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        for entry in all_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    total_dur = sum(e["duration_s"] for e in all_entries)
    print(f"Wrote {len(all_entries)} entries ({total_dur/60:.1f} min total audio) to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()

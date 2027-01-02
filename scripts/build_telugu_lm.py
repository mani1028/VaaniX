#!/usr/bin/env python3
"""Build a compact, leak-free Telugu + Tenglish KenLM binary for VaaniX CTC beam search.

Source corpus:
  ai4bharat/IndicCorpV2 (data/te.txt) — CC0-1.0 (public domain).
  Contains natural Telugu prose plus Telugu-script English loanwords common in Tenglish.

Leakage guard:
  Loads eval/manifest.jsonl (all 240 dev + test references, both 'reference' and
  'reference_raw') and excludes any corpus line that matches an eval reference,
  contains an eval reference (>= 10 chars) as a substring, or shares any 5-gram
  with an eval reference.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

INDICCORP_TE_URL = "https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/te.txt"
_TELUGU_CLEAN_RE = re.compile(r"[^\u0C00-\u0C7F\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_te(text: str) -> str:
    text = _TELUGU_CLEAN_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def load_eval_exclusions(manifest_path: Path) -> tuple[set[str], list[str], set[tuple[str, ...]]]:
    exact: set[str] = set()
    substrings: list[str] = []
    ngrams5: set[tuple[str, ...]] = set()
    if not manifest_path.is_file():
        return exact, substrings, ngrams5
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("reference", "reference_raw"):
            val = normalize_te(row.get(key) or "")
            if not val:
                continue
            exact.add(val)
            if len(val) >= 10:
                substrings.append(val)
            words = val.split()
            for i in range(max(0, len(words) - 4)):
                ngrams5.add(tuple(words[i : i + 5]))
    return exact, substrings, ngrams5


def stream_download_indiccorp(out_path: Path, max_bytes: int) -> Path:
    if out_path.is_file() and out_path.stat().st_size >= int(max_bytes * 0.95):
        print(f"Using cached raw corpus: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        INDICCORP_TE_URL,
        headers={"Range": f"bytes=0-{max_bytes - 1}", "User-Agent": "vaanix-lm-builder/1.0"},
    )
    print(f"Streaming {max_bytes / 1e6:.1f} MB from {INDICCORP_TE_URL} ...", flush=True)
    written = 0
    with urllib.request.urlopen(req, timeout=180) as resp, out_path.open("wb") as fout:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
            written += len(chunk)
    print(f"Downloaded {written / 1e6:.1f} MB -> {out_path}", flush=True)
    return out_path


def clean_and_filter_corpus(
    raw_path: Path,
    clean_path: Path,
    unigrams_path: Path,
    manifest_path: Path,
    top_unigrams: int = 150000,
) -> dict[str, int]:
    exact, substrings, ngrams5 = load_eval_exclusions(manifest_path)
    counts: Counter[str] = Counter()
    kept_lines = 0
    dropped_leak = 0
    dropped_short = 0
    total_tokens = 0

    with raw_path.open("r", encoding="utf-8", errors="ignore") as fin, clean_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            norm = normalize_te(line)
            words = norm.split()
            if len(words) < 2:
                dropped_short += 1
                continue
            if norm in exact:
                dropped_leak += 1
                continue
            leaked = False
            if len(words) >= 5:
                for i in range(len(words) - 4):
                    if tuple(words[i : i + 5]) in ngrams5:
                        leaked = True
                        break
            if not leaked and len(norm) >= 10:
                for sub in substrings:
                    if sub in norm:
                        leaked = True
                        break
            if leaked:
                dropped_leak += 1
                continue
            fout.write(norm + "\n")
            kept_lines += 1
            total_tokens += len(words)
            counts.update(words)

    with unigrams_path.open("w", encoding="utf-8") as uout:
        for word, _ in counts.most_common(top_unigrams):
            uout.write(word + "\n")

    stats = {
        "kept_lines": kept_lines,
        "dropped_leak": dropped_leak,
        "dropped_short": dropped_short,
        "total_tokens": total_tokens,
        "unique_words": len(counts),
        "saved_unigrams": min(top_unigrams, len(counts)),
    }
    print("Corpus stats:", json.dumps(stats), flush=True)
    return stats


def find_kenlm_bin(name: str, repo_root: Path) -> str:
    found = shutil.which(name)
    if found:
        return found
    local = repo_root / "eval" / "nofinetune" / "build_kenlm" / "kenlm" / "build" / "bin" / name
    if local.is_file():
        return str(local)
    raise FileNotFoundError(f"Could not find KenLM binary '{name}' in PATH or {local}")


def build_kenlm(
    clean_path: Path,
    out_bin: Path,
    order: int,
    prune: list[int],
    memory: str,
    repo_root: Path,
) -> None:
    lmplz = find_kenlm_bin("lmplz", repo_root)
    build_binary = find_kenlm_bin("build_binary", repo_root)
    arpa_path = out_bin.with_suffix(".arpa")
    cmd_lmplz = [
        lmplz,
        "-o", str(order),
        "-S", memory,
        "--prune", *[str(p) for p in prune],
        "--discount_fallback",
    ]
    print("Running:", " ".join(cmd_lmplz), flush=True)
    with clean_path.open("rb") as fin, arpa_path.open("wb") as fout:
        subprocess.run(cmd_lmplz, stdin=fin, stdout=fout, check=True)
    cmd_bin = [build_binary, "-q", "8", "-b", "8", "-a", "255", "trie", str(arpa_path), str(out_bin)]
    print("Running:", " ".join(cmd_bin), flush=True)
    subprocess.run(cmd_bin, check=True)
    arpa_path.unlink(missing_ok=True)
    print(f"Built {out_bin} ({out_bin.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("eval/nofinetune/lm"))
    ap.add_argument("--manifest", type=Path, default=Path("eval/manifest.jsonl"))
    ap.add_argument("--max-mb", type=int, default=200)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--prune", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--memory", default="2G")
    ap.add_argument("--top-unigrams", type=int, default=150000)
    ap.add_argument("--install", action="store_true", help="also copy the LM to models/telugu-asr-lm/ for the default LM decoding")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / f"indiccorp_te_{args.max_mb}mb.txt"
    clean_path = args.out_dir / f"indiccorp_te_{args.max_mb}mb.clean.txt"
    unigrams_path = args.out_dir / "unigrams.txt"
    out_bin = args.out_dir / f"telugu_{args.order}gram.bin"

    stream_download_indiccorp(raw_path, args.max_mb * 1024 * 1024)
    if not clean_path.is_file():
        clean_and_filter_corpus(raw_path, clean_path, unigrams_path, args.manifest, args.top_unigrams)
    else:
        print(f"Using cached cleaned corpus: {clean_path}", flush=True)
    build_kenlm(clean_path, out_bin, args.order, args.prune, args.memory, repo_root)
    if args.install:
        import shutil

        dest = repo_root / "models" / "telugu-asr-lm" / out_bin.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_bin, dest)
        print(f"Installed {dest}", flush=True)


if __name__ == "__main__":
    main()

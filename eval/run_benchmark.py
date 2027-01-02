#!/usr/bin/env python3
"""Run apples-to-apples Telugu & Tenglish ASR benchmarks on eval/manifest.jsonl.

Each model runs in an isolated subprocess so macOS phys_footprint (via
`footprint -p PID`) and RSS (via `psutil`) are measured cleanly without
cross-model memory contamination.

Metrics:
- WER / CER: corpus-level edit distance against clean reference transcripts.
- Norm WER / Norm CER: script-normalized scores that canonicalize English
  loanwords between Telugu script and Latin script (using Vaani {english}
  gloss pairs + VaaniX loanword map) on BOTH reference and hypothesis before
  scoring, so English restoration is neither penalized nor artificially rewarded.
- RTF: total inference wall time / total audio duration (< 1.0 = faster than real time).
- Peak Footprint (MB): peak macOS phys_footprint from `footprint -p PID`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from telugu_speech.evaluation.asr_metrics import edit_counts
from telugu_speech.text.normalization import normalize_text, tokens
from telugu_speech.text.postprocess import ENGLISH_LOANWORD_MAP, clean_transcript

EVAL_DIR = REPO_ROOT / "eval"
MANIFEST_PATH = EVAL_DIR / "manifest.jsonl"
CACHE_DIR = EVAL_DIR / ".cache"

_UK_TO_US = {
    "colour": "color",
    "colours": "colors",
    "centre": "center",
    "metre": "meter",
    "litre": "liter",
    "tyre": "tire",
    "grey": "gray",
    "programme": "program",
}

_TELUGU_SUFFIXES = ("లో", "కి", "కు", "ని", "ను", "తో", "గా", "లు", "ల", "పై", "లా")


def _norm_latin_word(w: str) -> str:
    low = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", w.lower())
    return _UK_TO_US.get(low, low)


def build_script_normalizer(gloss_pairs: list[list[str]]) -> dict[str, str]:
    """Map Telugu-script loanwords to canonical lowercase Latin tokens."""
    table: dict[str, str] = {}
    for te, en in ENGLISH_LOANWORD_MAP.items():
        table[te] = " ".join(_norm_latin_word(p) for p in en.split())
    for pair in gloss_pairs:
        if len(pair) == 2:
            te_tok, en_val = pair[0].strip(), pair[1].strip()
            if te_tok and en_val and len(en_val.split()) == 1 and te_tok not in table:
                table[te_tok] = _norm_latin_word(en_val)
    return table


def script_normalize(text: str, gloss_pairs: list[list[str]]) -> str:
    """Canonicalize English loanwords across Telugu and Latin scripts."""
    norm = normalize_text(text)[1]
    if not norm:
        return ""
    table = build_script_normalizer(gloss_pairs)
    # Apply multi-word keys first
    for te_key in sorted((k for k in table if " " in k), key=len, reverse=True):
        if te_key in norm:
            norm = norm.replace(te_key, table[te_key])
    out_tokens: list[str] = []
    for tok in norm.split():
        if tok in table:
            out_tokens.extend(table[tok].split())
            continue
        # Try stripping common Telugu case/plural suffix
        matched = False
        for suf in _TELUGU_SUFFIXES:
            if tok.endswith(suf) and len(tok) > len(suf) + 1:
                stem = tok[: -len(suf)]
                if stem in table:
                    out_tokens.extend(table[stem].split())
                    out_tokens.append(suf)
                    matched = True
                    break
        if matched:
            continue
        if tok.isascii():
            w = _norm_latin_word(tok)
            if w:
                out_tokens.append(w)
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)


def score_predictions(manifest: list[dict], preds: dict[str, dict]) -> dict:
    """Compute per-slice and overall WER, CER, script-normalized WER/CER, and English recall."""
    slices = sorted({e["slice"] for e in manifest})
    groups = {s: [e for e in manifest if e["slice"] == s] for s in slices}
    groups["overall"] = manifest

    report: dict[str, dict] = {}
    for name, entries in groups.items():
        w_err = w_ref = c_err = c_ref = 0
        nw_err = nw_ref = nc_err = nc_ref = 0
        eng_total = eng_latin = eng_norm_hits = 0
        total_dur = 0.0
        total_inf = 0.0
        for e in entries:
            p = preds.get(e["id"])
            if not p:
                continue
            ref = e["reference"]
            hyp = p["hypothesis"]
            gloss = e.get("gloss_pairs") or []

            wc = edit_counts(normalize_text(ref)[1].split(), normalize_text(hyp)[1].split())
            w_err += wc.substitutions + wc.deletions + wc.insertions
            w_ref += wc.reference_length

            ref_c = list(normalize_text(ref)[1].replace(" ", ""))
            hyp_c = list(normalize_text(hyp)[1].replace(" ", ""))
            cc = edit_counts(ref_c, hyp_c)
            c_err += cc.substitutions + cc.deletions + cc.insertions
            c_ref += cc.reference_length

            nref = script_normalize(ref, gloss)
            nhyp = script_normalize(hyp, gloss)
            nwc = edit_counts(nref.split(), nhyp.split())
            nw_err += nwc.substitutions + nwc.deletions + nwc.insertions
            nw_ref += nwc.reference_length

            ncc = edit_counts(list(nref.replace(" ", "")), list(nhyp.replace(" ", "")))
            nc_err += ncc.substitutions + ncc.deletions + ncc.insertions
            nc_ref += ncc.reference_length

            eng_words = [_norm_latin_word(w) for w in (e.get("english_words") or []) if _norm_latin_word(w)]
            if eng_words:
                eng_total += len(eng_words)
                hyp_latin = [_norm_latin_word(t) for t in hyp.split() if t.isascii()]
                hyp_norm = nhyp.split()
                avail_l = list(hyp_latin)
                avail_n = list(hyp_norm)
                for ew in eng_words:
                    if ew in avail_l:
                        avail_l.remove(ew)
                        eng_latin += 1
                    if ew in avail_n:
                        avail_n.remove(ew)
                        eng_norm_hits += 1

            total_dur += float(e["duration_s"])
            total_inf += float(p["elapsed_s"])

        row = {
            "clips": len(entries),
            "audio_s": round(total_dur, 1),
            "infer_s": round(total_inf, 1),
            "rtf": round(total_inf / total_dur, 4) if total_dur > 0 else 0.0,
            "wer": round(w_err / w_ref, 4) if w_ref > 0 else 0.0,
            "cer": round(c_err / c_ref, 4) if c_ref > 0 else 0.0,
            "norm_wer": round(nw_err / nw_ref, 4) if nw_ref > 0 else 0.0,
            "norm_cer": round(nc_err / nc_ref, 4) if nc_ref > 0 else 0.0,
        }
        if eng_total > 0:
            row["eng_words"] = eng_total
            row["eng_latin_recall"] = round(eng_latin / eng_total, 4)
            row["eng_any_recall"] = round(eng_norm_hits / eng_total, 4)
        report[name] = row
    return report


def parse_footprint_mb(pid: int) -> float | None:
    """Read macOS phys_footprint in MB via `footprint -p PID`."""
    try:
        out = subprocess.check_output(
            ["footprint", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        m = re.search(r"phys_footprint:\s*([0-9.]+)\s*([KMG]B)", out)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "KB":
            return val / 1024.0
        if unit == "GB":
            return val * 1024.0
        return val
    except Exception:
        return None


def _worker_main(model_key: str, manifest_path: Path, out_path: Path, limit: int | None) -> None:
    """Run one model over the manifest and write predictions JSONL."""
    entries = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        entries = entries[:limit]

    if model_key in ("vaanix-micro", "vaanix-micro-no-restore", "vaanix-small", "vaanix-small-no-restore"):
        restore = not model_key.endswith("-no-restore")
        os.environ["VAANI_RESTORE_ENGLISH"] = "1" if restore else "0"
        model_dir = "models/telugu-asr-micro" if "micro" in model_key else "models/telugu-asr"
        from telugu_speech.asr.infer import FasterWhisperBackend
        from telugu_speech.asr.decode import DecodingConfig
        dec = DecodingConfig(beam_size=1, cpu_threads=4) if "small" in model_key else DecodingConfig()
        backend = FasterWhisperBackend(model_size=str(REPO_ROOT / model_dir), decoding=dec)
        def run_one(wav: Path) -> str:
            return backend.transcribe(wav)
    elif model_key in ("whisper-telugu-base", "whisper-telugu-small"):
        from faster_whisper import WhisperModel
        model_dir = CACHE_DIR / "models" / f"{model_key}-ct2"
        if not model_dir.exists():
            raise FileNotFoundError(f"{model_dir} missing: convert vasista22/{model_key} to CTranslate2 first")
        model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
        def run_one(wav: Path) -> str:
            segs, _ = model.transcribe(
                str(wav),
                language="te",
                beam_size=1,
                temperature=0.0,
                repetition_penalty=1.05,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            raw = " ".join(s.text.strip() for s in segs if s.text and s.text.strip())
            return clean_transcript(raw, restore_english=False)
    elif model_key in ("whisper-tiny", "whisper-base", "whisper-small", "whisper-medium"):
        size_map = {
            "whisper-tiny": "tiny",
            "whisper-base": "base",
            "whisper-small": "small",
            "whisper-medium": "medium",
        }
        from faster_whisper import WhisperModel
        local_tiny = REPO_ROOT / "models" / "whisper-multilingual-tiny"
        model_arg = str(local_tiny) if (model_key == "whisper-tiny" and local_tiny.exists()) else size_map[model_key]
        threads = 2 if model_key == "whisper-tiny" else 4
        model = WhisperModel(model_arg, device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1)
        def run_one(wav: Path) -> str:
            segs, _ = model.transcribe(
                str(wav),
                language="te",
                beam_size=1 if model_key != "whisper-tiny" else 5,
                temperature=0.0,
                repetition_penalty=1.05 if model_key != "whisper-tiny" else 1.0,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            raw = " ".join(s.text.strip() for s in segs if s.text and s.text.strip())
            return clean_transcript(raw, restore_english=False)
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    # Warmup on first clip? No, include real cold-start amortized or run first clip directly.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resume: keep clips already written by an interrupted run (append mode).
    done_ids: set[str] = set()
    if os.environ.get("VAANIX_BENCH_RESUME") == "1" and out_path.exists():
        kept = []
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # drop a half-written last line
            if row.get("id") not in done_ids:
                done_ids.add(row["id"])
                kept.append(json.dumps(row, ensure_ascii=False))
        out_path.write_text("".join(k + chr(10) for k in kept), encoding="utf-8")
        print(f"[{model_key}] resuming: {len(done_ids)} clips already done", flush=True)
    mode = "a" if done_ids else "w"
    with open(out_path, mode, encoding="utf-8") as f:
        for idx, e in enumerate(entries):
            if e["id"] in done_ids:
                continue
            wav = REPO_ROOT / e["audio"]
            t0 = time.perf_counter()
            hyp = run_one(wav)
            dt = time.perf_counter() - t0
            f.write(json.dumps({"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}, ensure_ascii=False) + "\n")
            f.flush()
            if (idx + 1) % 30 == 0 or (idx + 1) == len(entries):
                print(f"[{model_key}] {idx + 1}/{len(entries)} clips done", flush=True)


def run_model_isolated(model_key: str, manifest_path: Path, preds_path: Path, limit: int | None, resume: bool = False) -> dict:
    """Spawn isolated subprocess and sample macOS footprint + RSS."""
    cmd = [sys.executable, __file__, "--worker", model_key, "--manifest", str(manifest_path), "--out", str(preds_path)]
    if resume:
        os.environ["VAANIX_BENCH_RESUME"] = "1"
    if limit:
        cmd.extend(["--limit", str(limit)])
    proc = subprocess.Popen(cmd)
    ps = psutil.Process(proc.pid)
    peak_rss_mb = 0.0
    peak_fp_mb = 0.0
    while proc.poll() is None:
        try:
            rss = ps.memory_info().rss / (1024 * 1024)
            if rss > peak_rss_mb:
                peak_rss_mb = rss
        except Exception:
            pass
        fp = parse_footprint_mb(proc.pid)
        if fp is not None and fp > peak_fp_mb:
            peak_fp_mb = fp
        time.sleep(1.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker {model_key} exited with code {proc.returncode}")
    return {
        "peak_footprint_mb": round(peak_fp_mb, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VaaniX and open Telugu ASR models")
    parser.add_argument("--models", nargs="+", default=["vaanix-micro", "vaanix-micro-no-restore", "vaanix-small", "whisper-small"])
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="keep predictions already in the cache file")
    # Internal worker mode
    parser.add_argument("--worker", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        _worker_main(args.worker, args.manifest, args.out, args.limit)
        return

    manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        manifest = manifest[:args.limit]

    results: dict[str, dict] = {}
    for model_key in args.models:
        preds_path = CACHE_DIR / f"preds_{args.tag}_{model_key}.jsonl"
        mem_path = CACHE_DIR / f"mem_{args.tag}_{model_key}.json"
        mem = json.loads(mem_path.read_text(encoding="utf-8")) if mem_path.exists() else {}
        if not args.score_only or not preds_path.exists():
            print(f"=== Running {model_key} ({len(manifest)} clips) ===", flush=True)
            mem = run_model_isolated(model_key, args.manifest, preds_path, args.limit, resume=args.resume)
            mem_path.write_text(json.dumps(mem, indent=2), encoding="utf-8")
        preds = {row["id"]: row for row in (json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip())}
        scores = score_predictions(manifest, preds)
        results[model_key] = {"memory": mem, "scores": scores}
        per_model_dir = EVAL_DIR / "results"
        per_model_dir.mkdir(parents=True, exist_ok=True)
        (per_model_dir / f"{args.tag}_{model_key}.json").write_text(
            json.dumps(results[model_key], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ov = scores["overall"]
        vm = scores.get("vaani_andhra_codemix", {})
        print(
            f"DONE {model_key}: overall WER={ov['wer']:.4f} CER={ov['cer']:.4f} normWER={ov['norm_wer']:.4f} "
            f"RTF={ov['rtf']:.3f} fp={mem.get('peak_footprint_mb', 0)}MB | "
            f"vaani normWER={vm.get('norm_wer', 0):.4f} engLatin={vm.get('eng_latin_recall', 0):.3f}",
            flush=True,
        )

    out_json = EVAL_DIR / f"results_{args.tag}.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()

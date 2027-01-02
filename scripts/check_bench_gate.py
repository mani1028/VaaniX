#!/usr/bin/env python3
"""Benchmark gate: fail when speech-recognition WER regresses.

Scores the default accurate Telugu recognizer (IndicConformer ONNX int8 with
the Telugu word model, as shipped) on the 120 committed held-out test clips in
bench/gate/manifest.jsonl and compares the result with the committed baseline
bench/gate/baseline.json.

    python scripts/check_bench_gate.py                  # score + compare
    python scripts/check_bench_gate.py --write-baseline # record a new baseline
    python scripts/check_bench_gate.py --results out.json

Exit codes: 0 = pass, 1 = WER regressed by more than --max-wer-regression
(absolute, default 0.02 = 2 points), 2 = the gate could not run (missing
clips, model download failed, word-model decoding unavailable).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_MANIFEST = ROOT / "bench" / "gate" / "manifest.jsonl"
DEFAULT_BASELINE = ROOT / "bench" / "gate" / "baseline.json"
ACCURATE_BASE = "https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-te-onnx/resolve/main/"
ACCURATE_FILES = ("config.json", "vocab.txt", "model.int8.onnx")


class GateError(RuntimeError):
    pass


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "vaanix-bench-gate"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
    tmp.replace(dest)


def find_accurate_model(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("VAANI_ASR_ACCURATE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    cache_root = Path(os.environ.get("VAANI_CACHE_DIR", Path.home() / ".cache" / "vaani"))
    candidates += [
        ROOT / "models" / "telugu-asr-accurate",
        ROOT / "eval" / ".cache" / "models" / "indicconformer-te-onnx-int8",
        cache_root / "telugu-asr-accurate",
        ROOT / "bench" / "gate" / ".models" / "indicconformer-te-onnx-int8",
    ]
    for folder in candidates:
        if (folder / "model.int8.onnx").is_file() and (folder / "vocab.txt").is_file():
            return folder
    if os.environ.get("VAANI_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        raise GateError("accurate model not found locally and VAANI_OFFLINE is set")
    target = ROOT / "bench" / "gate" / ".models" / "indicconformer-te-onnx-int8"
    print(f"Downloading the accurate recognizer (about 131 MB) into {target}", flush=True)
    try:
        for name in ACCURATE_FILES:
            if not (target / name).is_file():
                _download(ACCURATE_BASE + name, target / name)
    except Exception as exc:  # noqa: BLE001
        raise GateError(f"could not download the accurate recognizer: {exc}") from exc
    return target


def load_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise GateError(f"manifest not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [row["audio"] for row in rows if not (ROOT / row["audio"]).is_file()]
    if missing:
        raise GateError(f"{len(missing)} audio files missing, first: {missing[0]}")
    return rows


def score(manifest: list[dict], model_dir: Path, threads: int) -> dict:
    from telugu_speech.asr import lm_decode
    from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend
    from telugu_speech.evaluation.asr_metrics import edit_counts
    from telugu_speech.text.normalization import normalize_text

    backend = IndicConformerOnnxBackend(model_dir=model_dir, cpu_threads=threads)
    backend._load()
    if backend._lm_decoder() is None:
        raise GateError(
            "word-model (LM) decoding is not active; install the lm extra "
            '(pip install "vaanix[lm]") and make sure telugu_3gram.bin is available. '
            "The baseline was measured with LM decoding on."
        )
    w_err = w_ref = 0
    per_slice: dict[str, list[int]] = {}
    started = time.perf_counter()
    predictions = []
    for index, row in enumerate(manifest, 1):
        hypothesis = backend.transcribe(ROOT / row["audio"])
        counts = edit_counts(
            normalize_text(row["reference"])[1].split(),
            normalize_text(hypothesis)[1].split(),
        )
        errors = counts.substitutions + counts.deletions + counts.insertions
        w_err += errors
        w_ref += counts.reference_length
        bucket = per_slice.setdefault(row["slice"], [0, 0])
        bucket[0] += errors
        bucket[1] += counts.reference_length
        predictions.append({"id": row["id"], "hypothesis": hypothesis})
        if index % 30 == 0 or index == len(manifest):
            print(f"{index}/{len(manifest)} clips scored", flush=True)
    lm_path = lm_decode.resolve_lm_path(download=False)
    return {
        "model": "vaani-asr-accurate",
        "decoding": "lm",
        "clips": len(manifest),
        "wer": round(w_err / w_ref, 4) if w_ref else 0.0,
        "word_errors": w_err,
        "reference_words": w_ref,
        "slices": {
            name: {"wer": round(e / n, 4) if n else 0.0, "word_errors": e, "reference_words": n}
            for name, (e, n) in sorted(per_slice.items())
        },
        "lm_file": lm_path.name if lm_path else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "_predictions": predictions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--max-wer-regression", type=float, default=0.02,
                        help="absolute WER increase allowed versus the baseline (default 0.02 = 2 points)")
    parser.add_argument("--model-dir", type=Path, default=None, help="folder with model.int8.onnx and vocab.txt")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--results", type=Path, default=None, help="write the measured scores here")
    parser.add_argument("--write-baseline", action="store_true", help="save this run as the baseline instead of comparing")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        model_dir = find_accurate_model(args.model_dir)
        result = score(manifest, model_dir, args.threads)
    except GateError as exc:
        print(f"Bench gate could not run: {exc}", file=sys.stderr)
        return 2
    predictions = result.pop("_predictions")
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps({**result, "predictions": predictions}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Measured WER {result['wer']:.4f} on {result['clips']} clips ({result['elapsed_s']} s)")
    for name, row in result["slices"].items():
        print(f"  {name}: WER {row['wer']:.4f}")

    if args.write_baseline:
        baseline = dict(result)
        baseline["manifest"] = str(args.manifest.resolve().relative_to(ROOT)) if args.manifest.resolve().is_relative_to(ROOT) else str(args.manifest)
        baseline["note"] = "Real run of scripts/check_bench_gate.py on the committed bench/gate clips. Do not edit by hand."
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Baseline written to {args.baseline}")
        return 0

    if not args.baseline.is_file():
        print(f"Bench gate could not run: baseline not found: {args.baseline}", file=sys.stderr)
        return 2
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if baseline.get("clips") != result["clips"]:
        print(f"Bench gate could not run: baseline has {baseline.get('clips')} clips, this run scored {result['clips']}", file=sys.stderr)
        return 2
    delta = result["wer"] - float(baseline["wer"])
    print(f"Baseline WER {float(baseline['wer']):.4f}; change {delta:+.4f}; allowed regression {args.max_wer_regression:.4f}")
    if delta > args.max_wer_regression + 1e-9:
        print(f"FAIL: WER regressed by {delta * 100:.2f} points (limit {args.max_wer_regression * 100:.2f}).")
        return 1
    print("PASS: WER is within the allowed range.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

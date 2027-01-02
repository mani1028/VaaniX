#!/usr/bin/env python3
"""Benchmark accurate-mode candidates (IndicConformer te ONNX int8, whisper-telugu-small) with isolated memory measurement."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from eval.run_benchmark import parse_footprint_mb, score_predictions
from telugu_speech.text.postprocess import clean_transcript


def _hz_to_mel_slaney(f):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    f = np.asarray(f, dtype=np.float64)
    mel = f / f_sp
    mask = f >= min_log_hz
    mel[mask] = min_log_mel + np.log(f[mask] / min_log_hz) / logstep
    return mel


def _mel_to_hz_slaney(m):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    m = np.asarray(m, dtype=np.float64)
    hz = m * f_sp
    mask = m >= min_log_mel
    hz[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
    return hz


def _slaney_mel_fb(sr=16000, n_fft=512, n_mels=80, fmin=0.0, fmax=8000.0):
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0, sr / 2.0, n_freqs)
    m_min = _hz_to_mel_slaney(np.array([fmin]))[0]
    m_max = _hz_to_mel_slaney(np.array([fmax]))[0]
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _worker_indicconformer(manifest_path: Path, out_path: Path, restore_english: bool) -> None:
    import onnxruntime as ort
    import soundfile as sf

    model_dir = REPO_ROOT / "eval/.cache/models/indicconformer-te-onnx-int8"
    mel_fb = _slaney_mel_fb()
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float32) / 400)
    window = np.zeros(512, dtype=np.float32)
    window[56:456] = hann

    vocab: dict[int, str] = {}
    blank_id = 256
    for line in (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
        tok, idx_s = line.rsplit(" ", 1)
        idx = int(idx_s)
        vocab[idx] = tok
        if tok == "<blk>":
            blank_id = idx

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_dir / "model.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    entries = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, e in enumerate(entries):
            wav = REPO_ROOT / e["audio"]
            t0 = time.perf_counter()
            audio, sr = sf.read(str(wav), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if len(audio) > 1:
                audio = np.concatenate([audio[:1], audio[1:] - 0.97 * audio[:-1]])
            padded = np.pad(audio, (256, 256), mode="constant")
            n_frames = 1 + (len(padded) - 512) // 160
            idx_m = np.arange(512)[None, :] + (np.arange(n_frames) * 160)[:, None]
            frames = padded[idx_m]
            spec = np.fft.rfft(frames * window[None, :], n=512, axis=-1)
            power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
            mel = power @ mel_fb.T
            log_mel = np.log(mel + 2.0 ** -24)
            mean = log_mel.mean(axis=0, keepdims=True)
            std = np.sqrt(((log_mel - mean) ** 2).sum(axis=0, keepdims=True) / max(1, log_mel.shape[0] - 1)) + 1e-5
            feats = ((log_mel - mean) / std).T[None, :, :].astype(np.float32)
            lengths = np.array([feats.shape[2]], dtype=np.int64)
            logprobs = sess.run(None, {"audio_signal": feats, "length": lengths})[0][0]
            ids = np.argmax(logprobs, axis=-1).tolist()
            pieces: list[str] = []
            prev = None
            for tid in ids:
                if tid != blank_id and tid != prev:
                    pieces.append(vocab.get(tid, ""))
                prev = tid
            raw = "".join(pieces).replace("▁", " ").strip()
            hyp = clean_transcript(raw, restore_english=restore_english)
            dt = time.perf_counter() - t0
            f.write(json.dumps({"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}, ensure_ascii=False) + "\n")
            if (idx + 1) % 60 == 0 or (idx + 1) == len(entries):
                print(f"[indicconformer-te-onnx-int8] {idx + 1}/{len(entries)} done", flush=True)


def _worker_whisper_te_small(manifest_path: Path, out_path: Path, beam_size: int) -> None:
    from faster_whisper import WhisperModel
    from telugu_speech.asr.utf8_repair import repair_segments

    model_dir = REPO_ROOT / "eval/.cache/models/whisper-telugu-small-ct2"
    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=2, num_workers=1, local_files_only=True)
    entries = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, e in enumerate(entries):
            wav = REPO_ROOT / e["audio"]
            t0 = time.perf_counter()
            segs, _ = model.transcribe(
                str(wav),
                language="te",
                beam_size=beam_size,
                temperature=0.0,
                vad_filter=True,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
            segs = repair_segments(list(segs), model)
            raw = " ".join(s.text.strip() for s in segs if s.text and s.text.strip())
            hyp = clean_transcript(raw, restore_english=True)
            dt = time.perf_counter() - t0
            f.write(json.dumps({"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}, ensure_ascii=False) + "\n")
            f.flush()
            if (idx + 1) % 20 == 0 or (idx + 1) == len(entries):
                print(f"[whisper-telugu-small] {idx + 1}/{len(entries)} done", flush=True)


def run_isolated(model_key: str, manifest_path: Path, preds_path: Path, beam_size: int = 5, restore_english: bool = True) -> dict:
    cmd = [
        sys.executable, __file__,
        "--worker", model_key,
        "--manifest", str(manifest_path),
        "--out", str(preds_path),
        "--beam-size", str(beam_size),
    ]
    if not restore_english:
        cmd.append("--no-restore")
    proc = subprocess.Popen(cmd)
    ps = psutil.Process(proc.pid)
    peak_rss = 0.0
    peak_fp = 0.0
    while proc.poll() is None:
        try:
            rss = ps.memory_info().rss / (1024 * 1024)
            if rss > peak_rss:
                peak_rss = rss
        except Exception:
            pass
        fp = parse_footprint_mb(proc.pid)
        if fp is not None and fp > peak_fp:
            peak_fp = fp
        time.sleep(0.5)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker {model_key} exited with {proc.returncode}")
    return {"peak_footprint_mb": round(peak_fp, 1), "peak_rss_mb": round(peak_rss, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["indicconformer-te-onnx-int8", "whisper-telugu-small"], required=False)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "eval/manifest.jsonl")
    ap.add_argument("--tag", default="accurate")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--no-restore", action="store_true")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        if args.worker == "indicconformer-te-onnx-int8":
            _worker_indicconformer(args.manifest, args.out, restore_english=not args.no_restore)
        elif args.worker == "whisper-telugu-small":
            _worker_whisper_te_small(args.manifest, args.out, beam_size=args.beam_size)
        return

    preds_path = REPO_ROOT / f"eval/.cache/preds_{args.tag}_{args.model}.jsonl"
    mem = run_isolated(args.model, args.manifest, preds_path, beam_size=args.beam_size, restore_english=not args.no_restore)
    manifest = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = {r["id"]: r for r in (json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    scores = score_predictions(manifest, preds)
    res = {"model": args.model, "manifest": str(args.manifest), "memory": mem, "scores": scores}
    res_path = REPO_ROOT / f"eval/results/{args.tag}_{args.model}.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    o = scores["overall"]
    v = scores.get("vaani_andhra_codemix", {})
    fl = scores.get("fleurs_te_test", {})
    oslr = scores.get("openslr66_te", {})
    print(
        f"RESULT {args.model} ({len(manifest)} clips): "
        f"WER={o['wer']:.4f} CER={o['cer']:.4f} normWER={o['norm_wer']:.4f} RTF={o['rtf']:.4f} "
        f"fp={mem['peak_footprint_mb']}MB rss={mem['peak_rss_mb']}MB | "
        f"vaani={v.get('norm_wer',0):.4f} fleurs={fl.get('norm_wer',0):.4f} oslr={oslr.get('norm_wer',0):.4f} "
        f"engLatin={v.get('eng_latin_recall',0):.3f} engAny={v.get('eng_any_recall',0):.3f}"
    )


if __name__ == "__main__":
    main()

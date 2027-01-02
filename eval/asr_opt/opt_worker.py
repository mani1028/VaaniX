"""Run the accurate backend over a manifest with given ORT options; report footprint peak, RTF, scores.

usage: opt_worker.py --manifest M --out preds.jsonl --config '<json>'
config keys: arena (bool), mem_pattern (bool), sequential (bool), threads (int), opt_level (str),
env_alloc (bool), chunk_s (float), overlap_s (float), feat_dtype (float32|float64)
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

def peaks():
    out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=10)
    def g(key):
        m = re.search(key + r":\s*([0-9.]+)\s*([KMG]B)", out)
        v = float(m.group(1)); u = m.group(2)
        return round(v / 1024 if u == "KB" else v * 1024 if u == "GB" else v, 1)
    return g("phys_footprint"), g("phys_footprint_peak")

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--config", default="{}")
ap.add_argument("--stages", action="store_true")
a = ap.parse_args()
cfg = json.loads(a.config)

import numpy as np
import onnxruntime as ort
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
from telugu_speech.text.postprocess import clean_transcript

stages = {"start": peaks()}
b = IndicConformerOnnxBackend()
# replicate _load with custom options
weights_dir = None
from telugu_speech.asr.indicconformer_onnx import ensure_accurate_model_dir
weights_dir = ensure_accurate_model_dir(None)
vocab = {}; blank = 256
for line in (weights_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
    if not line.strip(): continue
    tok, i = line.rsplit(" ", 1); vocab[int(i)] = tok
    if tok == "<blk>": blank = int(i)
so = ort.SessionOptions()
so.intra_op_num_threads = int(cfg.get("threads", 2))
so.inter_op_num_threads = 1
if "arena" in cfg: so.enable_cpu_mem_arena = bool(cfg["arena"])
if "mem_pattern" in cfg: so.enable_mem_pattern = bool(cfg["mem_pattern"])
if cfg.get("sequential"): so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
if "opt_level" in cfg:
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, cfg["opt_level"])
if cfg.get("env_alloc"): so.add_session_config_entry("session.use_env_allocators", "1")
for k, v in cfg.get("extra_cfg", {}).items():
    so.add_session_config_entry(k, v)
sess = ort.InferenceSession(str(weights_dir / "model.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
b._session = sess; b._vocab = vocab; b._blank_id = blank
from telugu_speech.asr.indicconformer_onnx import _slaney_mel_filterbank, _hann_window_512
b._mel_fb = _slaney_mel_filterbank(); b._window = _hann_window_512()
stages["loaded"] = peaks()

from telugu_speech.asr.decode import greedy_ctc
chunk_s = cfg.get("chunk_s")
overlap_s = float(cfg.get("overlap_s", 0.0))

def decode(audio):
    feats, lengths = b._extract_features(audio)
    lp = sess.run(None, {"audio_signal": feats, "length": lengths})[0][0]
    ids = greedy_ctc(np.argmax(lp, axis=-1).tolist(), blank)
    return "".join(vocab.get(t, "") for t in ids).replace("\u2581", " ").strip()

def transcribe(path):
    audio = _load_audio_16k_mono(Path(path))
    if audio.size == 0: return ""
    if not chunk_s or audio.size <= int(chunk_s * 16000):
        parts = [decode(audio)] if audio.size >= 320 else []
    else:
        # split at windows of chunk_s with overlap; cut each overlap at its middle
        win = int(chunk_s * 16000); ov = int(overlap_s * 16000); step = win - ov
        parts = []
        start = 0
        while start < audio.size:
            end = min(audio.size, start + win)
            seg = audio[start:end]
            if seg.size >= 320:
                parts.append(decode(seg))
            if end >= audio.size: break
            start += step
    raw = " ".join(p for p in parts if p)
    return clean_transcript(raw, restore_english=True)

entries = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
with open(a.out, "w", encoding="utf-8") as f:
    for e in entries:
        t0 = time.perf_counter()
        hyp = transcribe(ROOT / e["audio"])
        dt = time.perf_counter() - t0
        f.write(json.dumps({"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}, ensure_ascii=False) + "\n")
cur, peak = peaks()
print(json.dumps({"footprint_end_mb": cur, "footprint_peak_mb": peak, "stages": stages}))

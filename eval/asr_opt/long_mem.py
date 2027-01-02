"""Long-audio memory: fresh process, load backend, transcribe one long file. usage: long_mem.py <wav> [arena 0/1]"""
import json, os, re, subprocess, sys, time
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
import onnxruntime as ort
_orig = ort.InferenceSession
arena = sys.argv[2] if len(sys.argv) > 2 else "1"
def patched(path, sess_options=None, **kw):
    if sess_options is not None and arena == "0":
        sess_options.enable_cpu_mem_arena = False
    return _orig(path, sess_options=sess_options, **kw)
ort.InferenceSession = patched
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend
b = IndicConformerOnnxBackend()
t0 = time.perf_counter()
segs = b.transcribe_with_segments(Path(sys.argv[1]))
dt = time.perf_counter() - t0
cur, peak = peaks()
print(json.dumps({"file": sys.argv[1], "arena": arena, "segments": len(segs), "elapsed_s": round(dt, 2), "footprint_end_mb": cur, "footprint_peak_mb": peak, "text_head": " ".join(s.text for s in segs)[:80]}, ensure_ascii=False))

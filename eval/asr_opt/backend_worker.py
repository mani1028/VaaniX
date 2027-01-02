"""Run the real IndicConformerOnnxBackend over a manifest; report footprint. usage: backend_worker.py manifest out"""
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
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend
b = IndicConformerOnnxBackend()
entries = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for e in entries:
        t0 = time.perf_counter()
        hyp = b.transcribe(ROOT / e["audio"])
        dt = time.perf_counter() - t0
        f.write(json.dumps({"id": e["id"], "hypothesis": hyp, "elapsed_s": round(dt, 4)}, ensure_ascii=False) + "\n")
cur, peak = peaks()
print(json.dumps({"footprint_end_mb": cur, "footprint_peak_mb": peak}))

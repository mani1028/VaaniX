import json, os, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
def cats():
    out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=10)
    res = {}
    for line in out.splitlines():
        m = re.match(r"\s*([0-9.]+ [KMG]B)\s+([0-9.]+ [KMG]B)\s+([0-9.]+ [KMG]B)\s+(\d+)\s+(.+)$", line)
        if m:
            def mb(s):
                v,u=s.split(); v=float(v); return v/1024 if u=="KB" else v*1024 if u=="GB" else v
            res[m.group(5).strip()] = round(mb(m.group(1)),1)
    p = re.search(r"phys_footprint:\s*([0-9.]+)\s*([KMG]B)", out)
    v=float(p.group(1)); u=p.group(2)
    res["_total"] = round(v/1024 if u=="KB" else v*1024 if u=="GB" else v,1)
    return {k:v for k,v in res.items() if v>=1 or k=="_total"}
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
b = IndicConformerOnnxBackend(); b._load()
clip = Path(sys.argv[1])
audio = _load_audio_16k_mono(clip)
print("loaded", json.dumps(cats()))
b._decode_chunk(audio); print("decode1", json.dumps(cats()))
b._decode_chunk(audio); print("decode2", json.dumps(cats()))
b._decode_chunk(audio); print("decode3", json.dumps(cats()))

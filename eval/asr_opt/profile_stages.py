"""Profile memory stages of the accurate ASR backend (fresh process per run)."""
import json, os, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

def fp():
    out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=10)
    m = re.search(r"phys_footprint:\s*([0-9.]+)\s*([KMG]B)", out)
    v = float(m.group(1)); u = m.group(2)
    return round(v / 1024 if u == "KB" else v * 1024 if u == "GB" else v, 1)

stages = []
def mark(name):
    stages.append((name, fp()))

mark("python start")
import numpy as np
mark("numpy imported")
import onnxruntime as ort
mark("onnxruntime imported")
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
mark("backend module imported")
b = IndicConformerOnnxBackend()
b._load()
mark("session loaded")
clip = sys.argv[1]
audio = _load_audio_16k_mono(Path(clip))
mark("audio loaded (%.1fs)" % (audio.size/16000))
feats, lengths = b._extract_features(audio)
mark("features extracted")
lp = b._session.run(None, {"audio_signal": feats, "length": lengths})
mark("inference done")
del lp, feats
segs = b.transcribe_with_segments(Path(clip))
mark("full transcribe done")
print(json.dumps({"clip": clip, "stages": stages, "text": " ".join(s.text for s in segs)}, ensure_ascii=False))

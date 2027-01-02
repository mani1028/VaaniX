import sys, gc, os, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
def fp():
    out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=10)
    m = re.search(r"phys_footprint:\s*([0-9.]+)\s*([KMG]B)", out)
    v = float(m.group(1)); u = m.group(2)
    return round(v / 1024 if u == "KB" else v * 1024 if u == "GB" else v, 1)
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
b = IndicConformerOnnxBackend(); b._load()
audio = _load_audio_16k_mono(Path(sys.argv[1]))
mode = sys.argv[2]
print("start", fp())
if mode == "feat":
    for i in range(3):
        f, l = b._extract_features(audio); print("feat", i, fp())
        del f; gc.collect(); print("  after del", fp())
elif mode == "run":
    f, l = b._extract_features(audio); print("feat", fp())
    for i in range(3):
        o = b._session.run(None, {"audio_signal": f, "length": l}); print("run", i, fp())
        del o; gc.collect(); print("  after del", fp())

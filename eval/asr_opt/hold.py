import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
b = IndicConformerOnnxBackend(); b._load()
audio = _load_audio_16k_mono(Path(sys.argv[1]))
n = int(sys.argv[2])
for i in range(n):
    b._decode_chunk(audio)
print("ready", flush=True)
time.sleep(20)

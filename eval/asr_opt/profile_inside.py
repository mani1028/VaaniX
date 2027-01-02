"""Stage profile inside transcribe_with_segments."""
import json, os, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
def fp():
    out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=10)
    m = re.search(r"phys_footprint:\s*([0-9.]+)\s*([KMG]B)", out)
    v = float(m.group(1)); u = m.group(2)
    return round(v / 1024 if u == "KB" else v * 1024 if u == "GB" else v, 1)
stages = []
def mark(name): stages.append((name, fp()))
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend, _load_audio_16k_mono
import telugu_speech.text.postprocess as pp
mark("imports")
b = IndicConformerOnnxBackend(); b._load()
mark("session loaded")
clip = Path(sys.argv[1])
audio = _load_audio_16k_mono(clip)
mark("audio")
raw = b._decode_chunk(audio)
mark("decode chunk")
c = pp.clean_transcript(raw, restore_english=True)
mark("clean_transcript")
import gc; gc.collect()
mark("gc")
b.transcribe_with_segments(clip)
mark("transcribe again")
b.transcribe_with_segments(clip)
mark("transcribe again 2")
import sys as s
mods = sorted(m for m in s.modules if m.split('.')[0] in ('av','soundfile','ctranslate2','faster_whisper','torch','scipy','librosa'))
print(json.dumps({"clip": str(clip), "stages": stages, "mods": mods}))

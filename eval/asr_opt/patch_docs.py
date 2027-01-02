from pathlib import Path

def rep(path, old, new):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == 1, (path, old[:60], s.count(old))
    p.write_text(s.replace(old, new, 1), encoding="utf-8")

# README accuracy table
rep("README.md",
    "| VaaniX accurate (opt-in, MIT ONNX int8) | 0.4036 | 0.1900 | 0.3428 | 627 MB |\n| VaaniX micro (default) | 0.5022 | 0.2653 | 0.4513 | 420 MB |",
    "| VaaniX accurate (default, MIT ONNX int8) | 0.4036 | 0.1900 | 0.3428 | 308 MB |\n| VaaniX micro (low-memory option) | 0.5022 | 0.2653 | 0.4513 | 242 MB |")

old_par_start = "**Opt-in accurate mode:**"
s = Path("README.md").read_text(encoding="utf-8")
i = s.index(old_par_start)
j = s.index("\n", i)
new_par = ("**Accurate mode is the default:** the MIT-licensed IndicConformer Telugu ONNX int8 model "
 "(`OpenVoiceOS/ai4bharat-indicconformer-te-onnx`, 131 MB, downloaded lazily on first use) is more accurate and faster than micro. "
 "Its onnxruntime CPU memory arena is now off, which leaves transcripts unchanged and lowers memory: on the 240 clips its peak was 308 MB and micro's 242 MB, "
 "measured with `MallocLargeCache=0`, the setting `telugu-api` applies on macOS (the earlier 627 MB and 420 MB figures were measured without it). "
 "In the live-server test (fresh server, one 10-second transcription, then 8 transcriptions at once), the default accurate server peaked at 233-235 MB and the micro server at 261-264 MB; "
 "after the burst and the 15-second idle sweep they settled at 118 MB and 134-135 MB. "
 "If the accurate model cannot be downloaded or loaded (for example offline with no cached copy), the server logs a warning and transcribes with micro instead. "
 "For the low-memory micro recognizer, set `VAANI_ASR_MODEL=micro`. `VAANI_ASR_MODEL=accurate` selects accurate without the fallback. "
 "See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the held-out test comparison (including `vasista22/whisper-telugu-small`) and [docs/ASR_IMPROVEMENT_PLAN.md](docs/ASR_IMPROVEMENT_PLAN.md) for the free Kaggle/Colab fine-tuning plan.")
s = s[:i] + new_par + s[j:]
Path("README.md").write_text(s, encoding="utf-8")

# index.html
rep("index.html",
    "<tr><td>Vaani X accurate (opt-in)</td><td>0.404</td><td>0.190</td><td>0.343</td><td>627 MB</td></tr>\n              <tr><td>Vaani X micro (default)</td><td>0.502</td><td>0.265</td><td>0.451</td><td>420 MB</td></tr>",
    "<tr><td>Vaani X accurate (default)</td><td>0.404</td><td>0.190</td><td>0.343</td><td>308 MB</td></tr>\n              <tr><td>Vaani X micro (low-memory option)</td><td>0.502</td><td>0.265</td><td>0.451</td><td>242 MB</td></tr>")
rep("index.html",
    "Vaani X micro stays the low-memory default; enable accurate mode (MIT IndicConformer ONNX int8, 131 MB lazy download, 40× faster than real time on CPU) with <code>VAANI_ASR_MODEL=accurate</code> or <code>model=vaani-asr-accurate</code>.",
    "Accurate mode (MIT IndicConformer ONNX int8, 131 MB lazy download, about 54× faster than real time on CPU) is the default and falls back to micro if it cannot be downloaded or loaded; set <code>VAANI_ASR_MODEL=micro</code> for the low-memory micro recognizer. Peak memory is measured with <code>MallocLargeCache=0</code>, as the server runs on macOS.")
print("readme/index done")

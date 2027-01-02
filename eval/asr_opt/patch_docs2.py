from pathlib import Path

def rep(path, old, new):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == 1, (path, old[:60], s.count(old))
    p.write_text(s.replace(old, new, 1), encoding="utf-8")

rep("README.md",
    "the earlier 627 MB and 420 MB figures were measured without it). ",
    "the earlier 627 MB and 420 MB figures were measured without it; the other models in the table were not remeasured this way). ")

rep("README.md",
    "After several speech calls overlap, each server worker thread that ran speech keeps about 50 MB.",
    "Speech-to-text only, fresh server, one transcription of a 10-second clip, then 8 transcriptions at once (macOS phys_footprint): default accurate peaked at 233-235 MB and was 118 MB after the burst and the idle sweep; VAANI_ASR_MODEL=micro peaked at 261-264 MB and was 134-135 MB after.\n\nAfter several speech calls overlap, each server worker thread that ran speech keeps about 50 MB.")

rep("docs/BENCHMARK.md",
    "| VaaniX accurate (MIT IndicConformer te ONNX int8) | 0.4036 | 0.1900 | 0.3428 | 0.1618 | 0.025 | 627 MB |",
    "| VaaniX accurate (MIT IndicConformer te ONNX int8, default) | 0.4036 | 0.1900 | 0.3428 | 0.1618 | 0.018 | 308 MB ** |")
rep("docs/BENCHMARK.md",
    "| VaaniX micro, default, after English fix | 0.5022 | 0.2653 | 0.4513 | 0.2440 | 0.547 | 420 MB * |",
    "| VaaniX micro, default, after English fix | 0.5022 | 0.2653 | 0.4513 | 0.2440 | 0.547 | 420 MB * |\n| VaaniX micro, same run remeasured with MallocLargeCache=0 | 0.5022 | 0.2653 | 0.4513 | 0.2440 | 0.197 | 242 MB ** |")

rep("docs/BENCHMARK.md",
    "| VaaniX accurate (`OpenVoiceOS/ai4bharat-indicconformer-te-onnx` int8) | MIT | 0.4239 | 0.2044 | 0.3518 | 0.025 | 627 MB |",
    "| VaaniX accurate (`OpenVoiceOS/ai4bharat-indicconformer-te-onnx` int8), optimized | MIT | 0.4239 | 0.2044 | 0.3518 | 0.019 | 250-280 MB ** |\n| VaaniX accurate, before optimization, MallocLargeCache=0 | MIT | 0.4239 | 0.2044 | 0.3518 | 0.014 | 407 MB ** |")
rep("docs/BENCHMARK.md",
    "| VaaniX micro (default) | Apache-2.0 | 0.5242 | 0.2866 | 0.4694 | 0.548 | 420 MB |",
    "| VaaniX micro (low-memory option) | Apache-2.0 | 0.5242 | 0.2866 | 0.4694 | 0.548 | 420 MB |")

old = """on first use while keeping VaaniX micro as the low-memory default.
"""
new = """on first use while keeping VaaniX micro as the low-memory default.

** Memory optimization (2 Jan 2027). Rows marked ** were measured with
MallocLargeCache=0, which telugu-api sets on macOS so freed large
allocations return to the OS. The earlier 627 MB figure for accurate mode was
measured without it. Peak is the process phys_footprint_peak.

Where the memory went (fresh process, MallocLargeCache=0, 18.4 s clip):
about 93 MB after the session loads (the 131 MB int8 weights are mostly
reclaimable pages), and each inference left its activation buffers cached by
the onnxruntime CPU memory arena, so the footprint rose to about 263 MB after
one run and about 415 MB after a second run and stayed there.

| Change tested (120 held-out clips, MallocLargeCache=0) | Peak | RTF | Norm. WER |
|---|---|---|---|
| Baseline (arena on) | 408-409 MB (one run 503 MB) | 0.033 | 0.3518 |
| CPU memory arena off | 303-353 MB (one run 1340 MB, outlier) | 0.040 | 0.3518 |
| Memory pattern off | 408 MB | 0.033 | 0.3518 |
| Sequential execution | 409 MB | 0.036 | 0.3518 |
| 1 thread / 4 threads | 408 / 409 MB | 0.041 / 0.029 | 0.3518 |
| Graph optimization BASIC / EXTENDED | 393 / 408 MB | 0.040 / 0.034 | 0.3482 / 0.3518 |
| session.use_env_allocators | 408 MB | 0.034 | 0.3518 |
| Arena off + BASIC optimization | 294-363 MB | 0.047-0.050 | 0.3482 |
| Arena off, split into 10 s / 15 s windows | 250 / 338 MB | 0.039 / 0.039 | 0.3749 / 0.3576 |

Only disabling the CPU memory arena was kept: transcripts are identical, and
after a run the process holds about 107 MB instead of about 386 MB. BASIC
optimization was slightly better on this set but slower, and it changes 36
transcripts, so it was not adopted. Splitting clips into shorter windows hurt
normalized WER by more than 0.005. Audio longer than 25 s was already split
into 25 s chunks, so long files stay bounded.

The optimized backend, run through the real server code on the 120 held-out
clips, peaked at 250, 268 and 280 MB in three runs (RTF about 0.0185).

Accurate mode is now the default ASR, with automatic fallback to micro when
the accurate model cannot be downloaded or loaded. VAANI_ASR_MODEL=micro
keeps micro. Live server test (fresh server, one 10 s clip, then 8
transcriptions at once): default accurate peaked at 233-235 MB, idle 118 MB
after the sweep; micro peaked at 261-264 MB, idle 134-135 MB.
"""
rep("docs/BENCHMARK.md", old, new)
print("bench done")

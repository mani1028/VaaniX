# Changelog — VaaniX (telugu-speech)

All dates 2026. Unverified items are marked as such — nothing here claims a test run that did not happen.

## 0.4.0 — Voices download on first use (2 Jan 2027)

- The pip package no longer bundles the voice weights. The wheel drops from about 86 MB to under 1 MB. On the first speech call, VaaniX downloads the voice pack once (about 139 MB) from the `voices-v1` GitHub release, checks its SHA-256, unpacks it safely into the cache (`~/.cache/vaanix/vaanix-voice-te`, or `VAANI_CACHE_DIR`), and reuses it after that. The download includes `onnx/base`, the graph used when no speaker is named.
- Voice lookup order: `VAANI_VOICE_DIR` (or the older `VAANIX_VOICE_DIR`), the checkout folder `lite/models/vaanix-voice-te`, voices bundled in an older install, the cache, then the download. `VAANI_VOICE_URL` changes the download address.
- New command `vaanix download-voices` downloads the voices ahead of time, for Docker builds and offline computers. `--dir` picks the folder and `--force` downloads again.
- Clear errors when the download fails, when the checksum does not match, or when `VAANI_OFFLINE=1` (or `VAANIX_NO_VOICE_DOWNLOAD=1`) stops downloads. Simultaneous first calls download only once.
- Importing `telugu_speech` no longer downloads voices; the download happens on first speech use.
- Docker: the image keeps the voice pack (copied from the checkout, or downloaded during the build), including `onnx/base`, so containers can speak offline.
- README: the 3-step start explains the one-time voice download.

## 0.3.2 — Audit fixes (2 Jan 2027)

- Security: `GET /api/v1/tts/voices/download` and `GET /api/v1/tts/voices/download/{voice_id}` now require the same API key as the other TTS routes. In `required` mode, callers that are not on this computer get 401 without a key.
- `GET /api/v1/tts/voices` now uses the same key rules as `GET /v1/audio/voices` and no longer returns server filesystem paths (`model_path`, `paths`). Voice notes no longer mention voices that are not offered.
- Health: `GET /api/v1/health` reports the real default recognizer (`telugu-asr-accurate`, with the micro fallback) and is `ok` when the accurate model is present or can download on first use. It no longer shows absolute filesystem paths.
- Word model: when `pyctcdecode` or a KenLM module is missing, VaaniX no longer downloads the 34 MB language-model file and logs one clear message that says how to install it. They are not added to the default install because `pyctcdecode` requires `numpy<2` and would downgrade numpy.
- Uploads: audio format is detected from the file content, so an MP3, WebM or other recording uploaded with a `.wav` name is accepted.
- `telugu-api --help` and `vaani-api --help` print help and exit instead of starting the server. `bhasha-catalog` works from a pip install because the model registry is now packaged.
- Fixed unclosed files in the voice runtime (ResourceWarning).
- Docs: `local_open` is documented as skipping the key for every caller that can reach the port, matching the code (keep the server on 127.0.0.1). README word-model accuracy updated to normalized WER 0.3338. Examples use port 8030. The changelog note about zero manifest hashes is corrected.
- Repository: removed 134 scratch files under `eval/asr_opt/`; added `.github/dependabot.yml` (weekly pip and GitHub Actions checks).
- Website and docs spell the name VaaniX consistently.

## 0.3.1 — Post-release fixes (2 Jan 2027)

- Voice engine names shown to users and developers are now VaaniX names: engine `vaanix-voice`, backend `vaanix-voice-onnx-int8` (voice catalog, `/v1/config`, `X-Vaani-Model`, TTS `backend` field). The older engine names from 0.3.0 are still accepted in config files, environment variables (`VAANI_TTS_CHAIN`, `VAANI_DEFAULT_ENGINE`), voice manifests and request model names.
- Benchmark gate in CI now runs: `scripts/check_bench_gate.py` scores the default accurate recognizer on the 120 committed held-out test clips (`bench/gate/`) and fails when WER is more than 2 points worse than `bench/gate/baseline.json`.
- GitHub Actions updated to versions that run on Node 24.
- Website: the Try-it panel explains that VaaniX runs on your own computer or server (`pip install vaanix`, then `vaanix serve`) and that a page on another origin needs `VAANI_CORS_ORIGINS`.

## 2.1 — Developer experience (21 Nov 2026, Part C)

- README rewritten: 60-second quickstart at the top, OpenAI SDK snippet, paid-API price table (November 2026 snapshot — re-check before publishing), benchmark table, licence box per model, limitations section. Honest accuracy box kept; all TBD labels kept.
- `examples/` (new): `python_openai_sdk.py`, `python_native_api.py`, `javascript_openai_sdk.js`, `curl.sh`, `voiceflow_integration.py` — all against the real `/v1/*` and `/api/v1/*` endpoints on `localhost:8000`, no fake URLs, no mock responses.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` (new).
- `.github/` (new): bug / voice-request / feature-request issue templates, PR template (with the WER-gate checklist), `workflows/ci.yml` — a file, not live CI, until enabled in GitHub.
- `docs/DEVELOPER_GUIDE.md`, `docs/LAUNCH.md` (new): calling guide, debugging checklist, and the launch gates (pytest green, bench n≥200, Docker size measured, sha256 filled, prices re-checked).
- `index.html`: headline, accuracy box, and quickstart copy updated; existing JS functions untouched.
- **Unverified:** nothing in 2.1 was run — no pytest, no example execution, no Docker run. Mani verifies on the Mac.

## 0.2.0 — Core Engine v2 (21 Nov 2026, Parts 1–3)

### Part 1 — Core + USB-style voice plugins

- New `src/telugu_speech/core/`: registry (voice = folder + `manifest.yaml`, SHA-256 validated, lazy-load, `reload()` without restart), engine pool (one engine per voice, one shared ASR, slots default 2), Telugu-first text pipeline, errors, config.
- New `src/telugu_speech/tts/providers/`: `base`, `hima_nano`, `piper`, `onnx_vits` behind one engine protocol.
- `tts/voices.py` refactored, `backend_for_voice()` signature preserved exactly.
- `configs/voices/srinivas.yaml` + `sravani.yaml`, `docs/ARCHITECTURE.md`, `docs/VOICE_PACK.md`.
- Real VaaniX facts corrected: 62M params, ONNX int8, 24 kHz, 15.0× real-time at 4 threads, 84 MB model files; chunks cap 180 chars, text cap 2000.
- Both voice manifests first shipped with a zero `sha256`; the real hashes were filled in on 21 Nov 2026, and the registry accepts both packs.

### Part 2 — OpenAI-compatible API

- New `src/telugu_speech/api/routes_openai.py`: `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `GET /v1/models`, `GET /v1/audio/voices`, `GET /health`. Bearer or `X-API-Key`, 60 req/min per key on `/v1/audio/*`, OpenAI-shaped errors.
- `docs/API_V2.md` with Python + JS SDK examples (only `base_url` changes).
- Old `/api/v1/*` routes untouched.
- Caveats: `vaani-tts-piper` is an alias for the installed VaaniX engine, not Piper; `speed` and ASR `temperature` are accepted no-ops; `mp3`/`opus`/`flac` need ffmpeg.

### Part 3 — Benchmarks, Docker, tests

- Bench harness (`src/telugu_speech/bench.py`, `scripts/bench.py`): WER + CER + AER, per-set/per-dialect slices, RTF + peak RAM, model SHA, JSON to `bench/results/<model>/<date>.json`. Requires n ≥ 200, ≥ 20 speakers, speaker-disjoint.
- 5 new test files (registry, OpenAI compat, Telugu text, engine pool, bench harness) — no weights needed.
- Slim Dockerfile (`python:3.11-slim`, no torch/CUDA, no weights baked in, non-root user), `docker-compose.yml` Tiny VPS defaults (slots 2), `docs/DEPLOYMENT_TIERS.md`.
- **TBD, not results:** Docker image size, Pi/VPS RTF/RAM, v1.0 targets (WER ≤ 20%, CER ≤ 5%, AER ≤ 15%, RTF ≤ 0.5), voice-pack SHA hashes, `:gpu` image, CI gate script, bench datasets.

### Verification status (all of 0.2.0)

Unverified. No shell was available on the Mac for any part. Mani must run: `py_compile` + `.venv311/bin/python -m pytest -q` + smoke curls for old and new routes + `docker build`.

## 0.1.0 — Telugu Speech API (20 Nov 2026)

- One Python process, FastAPI, Python 3.11. Telugu-only TTS + STT.
- ASR: FasterWhisper tiny INT8 (`models/telugu-asr-micro`, ~42 MB). TTS: VaaniX Nano int8 pack (`lite/models/hima-tts-nano-te`, ~150 MB), voices Srinivas (male) and Sravani (female), 24 kHz.
- Routes: `POST /api/v1/tts/generate`, `POST /api/v1/asr/transcribe`, `POST /api/v1/tts/stream`, `GET /api/v1/health`.
- Measured 20 Nov 2026: live decoder WER 0.2899 / CER 0.0811 on 10 clean clips (~71% of words right); tiny int8 on 10 FLEURS clips WER 0.4379 / CER 0.2760 / RTF 0.1095; 1 engine 260–470 MB, 2 engines 640–720 MB, recognizer +350–540 MB; ASR ~5× realtime; TTS 6–8 short lines/sec with 2 engines (Apple M5, 16 GB).
- Known gaps: English words inside Telugu are often missed (English recall 0 of 53 on 16 Andhra clips); websocket answers a whole chunk with `streaming: false`; no measured Sarvam parity; voice naturalness not measured against other vendors.

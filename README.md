# VaaniX

Open-source Telugu speech, offered free. One package. Two ways to use it.

Host it as an API, and every site you run calls that one server. Or import the same package inside a Python program and speak or transcribe with no HTTP server. Both ways use Srinivas, Sravani (the default voice), and the accurate Telugu recognizer, with a low-memory micro recognizer available as an option.

Telugu only. CPU. No GPU required. The server code is MIT. The voice weights are stored in Git LFS in this repository. The pip package downloads them once, on first use. Their card licence is `other` — read it before redistributing.

This is a usable self-hosted prototype. It is not a measured match for Sarvam, and it is not 100% accurate.

## Start in 3 steps

You need Python 3.11 or newer. These commands are for macOS and Linux.

**1. Install VaaniX.** It is best to use a virtual environment. The download is small (under 1 MB).

```bash
pip install vaanix
```

**2. Start the server.**

```bash
vaanix serve
```

**3. Call it.** Leave the server running. Open a second terminal and run these commands.

Text to speech, with Sravani (the default voice). This saves the sound as `speech.wav`. The first speech call needs internet once, to download the voice files (about 139 MB). After that, the voices are kept on your computer and work offline:

```bash
curl -s http://127.0.0.1:8030/v1/audio/speech -H "Content-Type: application/json" -d '{"voice":"sravani","input":"నమస్కారం, మీరు ఎలా ఉన్నారు?","response_format":"wav"}' -o speech.wav
```

Speech to text (the first call needs internet to download the recognition model). Change `clip.wav` to the name of your Telugu audio file:

```bash
curl -s -F "audio=@clip.wav" http://127.0.0.1:8030/api/v1/stt
```

Or create speech directly in Python, without starting a server:

```bash
python -c 'from pathlib import Path; from telugu_speech.tts.voices import backend_for_voice; backend_for_voice("telugu_sravani").synthesize("నమస్కారం", None, "", Path("speech.wav"))'
```

**Use it from several apps or other computers.** Before starting the server, set `TELUGU_SPEECH_AUTH=required` and `TELUGU_API_KEYS`. Put long, random keys in `TELUGU_API_KEYS`, separated by commas, with one key per app. Each app sends its key in the header `Authorization: Bearer <key>`. To let other computers connect, start the server with `vaanix serve --host 0.0.0.0` after turning on keys. Otherwise, keep the default address, `127.0.0.1`. See [Configuration](#configuration).

## Accuracy

Recognizer, 20 Nov 2026, 10 clean clips, tiny model: **WER 0.2899**, **CER 0.0811**. About 71% of words came back exactly right. English words inside Telugu were 0 of 53 on a separate Andhra set.

Voice, 28 Nov 2026, 12 sentences scored by this same recognizer (not a human listener): relative CER **0.081**. Some words still come out as different words, including టీ, ఎప్పుడు on Srinivas, and వాన on Sravani.

### 240-clip benchmark (31 Dec 2026)

VaaniX micro and three open Whisper models were scored on the same 240 real Telugu clips: 120 noisy Andhra Pradesh phone recordings from the IISc Vaani project (95 with English mixed in), 60 clean FLEURS `te_in` clips and 60 OpenSLR 66 clips. Full method and tables: [docs/BENCHMARK.md](docs/BENCHMARK.md).

| Model | WER | CER | Normalized WER | Peak memory |
|---|---|---|---|---|
| VaaniX accurate (default, MIT ONNX int8) | 0.4036 | 0.1900 | 0.3428 | 308 MB |
| VaaniX micro (low-memory option) | 0.5022 | 0.2653 | 0.4513 | 242 MB |
| Whisper Telugu base (`vasista22/whisper-telugu-base`) | 0.4765 | 0.2574 | 0.4678 | 378 MB |
| Whisper base (multilingual) | 1.9260 | 1.3471 | 1.9108 | 479 MB |
| Whisper tiny (multilingual) | 3.4169 | 3.0891 | 3.4101 | 326 MB |

Normalized WER maps English words written in Telugu script to Latin spelling on both sides, so it does not penalize writing English words in Latin script. VaaniX micro writes 36% of the marked English words in Latin script (accurate mode: 41% Latin, 65% any script); Whisper Telugu base writes none. With English restoration off, VaaniX micro scores WER 0.4687.

**Accurate mode is the default:** the MIT-licensed IndicConformer Telugu ONNX int8 model (`OpenVoiceOS/ai4bharat-indicconformer-te-onnx`, 131 MB, downloaded lazily on first use) is more accurate and faster than micro. Its onnxruntime CPU memory arena is now off, which leaves transcripts unchanged and lowers memory: on the 240 clips its peak was 308 MB and micro's 242 MB, measured with `MallocLargeCache=0`, the setting `telugu-api` applies on macOS (the earlier 627 MB and 420 MB figures were measured without it; the other models in the table were not remeasured this way). In the live-server test (fresh server, one 10-second transcription, then 8 transcriptions at once), the default accurate server peaked at 233-235 MB and the micro server at 261-264 MB; after the burst and the 15-second idle sweep they settled at 118 MB and 134-135 MB. If the accurate model cannot be downloaded or loaded (for example offline with no cached copy), the server logs a warning and transcribes with micro instead. For the low-memory micro recognizer, set `VAANI_ASR_MODEL=micro`. `VAANI_ASR_MODEL=accurate` selects accurate without the fallback. See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the held-out test comparison (including `vasista22/whisper-telugu-small`) and [docs/ASR_IMPROVEMENT_PLAN.md](docs/ASR_IMPROVEMENT_PLAN.md) for the free Kaggle/Colab fine-tuning plan.

## 1. Host it from GitHub

Anyone can clone this repo and run the API.

```bash
git clone https://github.com/mani1028/VaaniX.git
cd VaaniX
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install .
```

To install a published release from PyPI without cloning, run this in a virtual environment:

```bash
pip install vaanix
```

`pyproject.toml` pins `av>=11,<19`, because `av` 19.x breaks `faster-whisper` audio decoding. For a reproducible install, use `pip install -r requirements.lock`.

ASR weights are not in the git tree. The default accurate recognizer downloads itself on the first transcription. Put the micro recognizer next to the process if you want to use it or keep it as a fallback. If a route has no usable model, it returns 503.

| Path | Role |
| --- | --- |
| User cache `~/.cache/vaani/telugu-asr-accurate`, or the folder in `VAANI_ASR_ACCURATE_DIR` | Speech to text, default. Accurate: MIT [IndicConformer Telugu](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-te-onnx) ONNX int8, originally from AI4Bharat. 131 MB download on first use. |
| `models/telugu-asr-micro` | Speech to text, optional low-memory model and fallback. Int8 Telugu Whisper tiny. |
| VaaniX voice pack (`lite/models/vaanix-voice-te`) | Text to speech. Sravani (default) and Srinivas. |

The micro recognizer is built from `vasista22/whisper-telugu-tiny` (Apache-2.0) with `python scripts/compress_models.py --asr-only`, which needs `torch`, `transformers`, `ctranslate2`, and `huggingface_hub`. Check a copy you already have with `python scripts/fetch_models.py --model telugu-asr-micro --verify`.

```bash
export TELUGU_SPEECH_AUTH=local_open
export TELUGU_HOST=127.0.0.1
export TELUGU_PORT=8030
export BHASHA_ENABLE_PLATFORM=0
vaanix serve
```

The default is `127.0.0.1:8030`, so the port line is optional. `TELUGU_PORT` and `VAANI_PORT` both change it.

Open `http://127.0.0.1:8030/`. On this machine the page can press Play without a key. Any other machine still sends `Authorization: Bearer <key>`.

```bash
curl -s http://127.0.0.1:8030/api/v1/health
```

Docker instructions are in the [Docker](#docker) section below.

### Choose a speech-to-text model

Accurate is the default. You do not need to set anything to use it.

| | Accurate (default) | Low-memory micro |
| --- | --- | --- |
| Model | AI4Bharat IndicConformer Telugu, ONNX int8 (`OpenVoiceOS/ai4bharat-indicconformer-te-onnx`, MIT) | Whisper tiny int8 (`models/telugu-asr-micro`, Apache-2.0) |
| Accuracy, normalized WER (lower is better) | 0.3518 on 120 held-out clips; 0.3428 on all 240 clips | 0.4694 on 120 held-out clips; 0.4513 on all 240 clips |
| Memory, live server | 233-235 MB peak during a burst; 118 MB idle | 261-264 MB peak during a burst; 134-135 MB idle |
| Download | 131 MB on the first transcription, then reused from disk | No automatic download; provide `models/telugu-asr-micro` yourself |
| When to use | Most servers, when you want the fewest transcription errors | Very low-RAM devices where the isolated benchmark's lower peak matters (242 MB versus 308 MB over 240 clips), or fully offline devices with no cached accurate model |

In the live-server test, accurate actually used less memory than micro. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

**Accuracy features for accurate.**

- **Language-model decoding (on by default):** accurate decodes with CTC beam search rescored by a 33.9 MB Telugu 3-gram language model.
  - **Accuracy:** on the 120 held-out clips it lowers normalized WER from 0.3518 to 0.3338 and raises English words written in Latin script from 46% to 51%.
  - **Install:** it needs `pyctcdecode` and a KenLM module: `pip install "vaanix[lm]"`, or `pip install camel-kenlm pygtrie` plus `pip install --no-deps pyctcdecode==0.5.0` (camel-kenlm ships prebuilt wheels for macOS arm64/x86_64 and Linux x86_64/aarch64). The Docker image installs them.
  - **Language-model file:** the LM file is not in the wheel. If it is not in `models/telugu-asr-lm/telugu_3gram.bin` or the cache, VaaniX downloads it once on first use from `VAANI_ASR_LM_URL` (default: the `asr-lm-v1` release asset on GitHub, `telugu_3gram.bin`). You can also build it locally with `python scripts/build_telugu_lm.py --install`.
  - **Fallback:** if the decoder packages are missing, VaaniX does not download the LM file, logs one warning, and uses greedy decoding. If the LM file is missing or can't be downloaded (for example, because `VAANI_OFFLINE=1`), VaaniX also logs a warning and uses greedy decoding.
  - **Turn it off:** set `VAANI_ASR_LM=0` to turn LM decoding off.
- **English restoration (on by default):** after decoding, English words written in Telugu script are written in Latin letters. Besides the original list, about 500 more spellings are recognised, plurals such as కలర్లు → colors are written as English plurals, and close spelling variants are matched only when their transliteration is identical and the first letter agrees. Set `VAANI_RESTORE_ENGLISH=0` to turn restoration off.
- **Custom words:** send `vocabulary=hospital, dental` (or `prompt=`) with a transcription request, or set `VAANI_CUSTOM_WORDS` to a file with one word or phrase per line. Near-miss spellings are corrected, including English words written in Telugu script.

**Switch for the whole server.** Set the variable before starting the server, and restart the server after changing it:

```bash
unset VAANI_ASR_MODEL
vaanix serve                                   # default: accurate, falls back to micro

VAANI_ASR_MODEL=micro vaanix serve             # low-memory micro
VAANI_ASR_MODEL=accurate vaanix serve          # accurate only, no fallback

# Use a local accurate model, for example a fine-tuned one
VAANI_ASR_MODEL=accurate VAANI_ASR_ACCURATE_DIR="$PWD/models/telugu-asr-accurate-finetuned" vaanix serve
```

`VAANI_ASR_MODEL=lite` and `VAANI_ASR_MODEL=models/telugu-asr-micro` also select micro.

**Docker.** Add `-e` to the usual `docker run` command:

```bash
docker run --rm -p 127.0.0.1:8030:8030 \
  -e TELUGU_API_KEYS \
  -e VAANI_ASR_MODEL=micro \
  -v vaanix-cache:/home/vaani/.cache/vaani \
  -v "$PWD/models:/app/models:ro" \
  vaanix:local
```

**One request.** Send `model=vaani-asr-accurate` to `POST /v1/audio/transcriptions`. This requests accurate even when the server is set to micro, and in that case it does not fall back to micro:

```bash
curl -s -H "Authorization: Bearer $TELUGU_API_KEYS" \
  -F "file=@clip.wav" -F "model=vaani-asr-accurate" -F "language=te" \
  http://127.0.0.1:8030/v1/audio/transcriptions
```

With `model=vaani-asr` or `model=vaani-asr-small`, the server uses the recognizer configured for the server.

**Offline and fallback.** Run one transcription while online to download and cache the accurate model. After that, `VAANI_OFFLINE=1` prevents further downloads and the cached or local model keeps working. VaaniX looks for a local accurate model in this order: `VAANI_ASR_ACCURATE_DIR` if set; otherwise `models/telugu-asr-accurate`, then `eval/.cache/models/indicconformer-te-onnx-int8` in the source tree, then `~/.cache/vaani/telugu-asr-accurate` (`VAANI_CACHE_DIR` changes the cache root). A local folder needs `model.int8.onnx` and `vocab.txt`; include `config.json` too.

By default, if the accurate model cannot be downloaded or loaded, the server logs a warning and transcribes with micro. Transcription returns 503 only when the selected recognizer, including any fallback, is unavailable: for example, you selected micro and it is missing, you set `VAANI_ASR_MODEL=accurate` and accurate is unavailable, or the default is offline with neither model present.

### Fine-tune the accurate model

Use [eval/finetune/vaanix_indicconformer_finetune.ipynb](eval/finetune/vaanix_indicconformer_finetune.ipynb) on a free GPU. Full details: [docs/ASR_IMPROVEMENT_PLAN.md](docs/ASR_IMPROVEMENT_PLAN.md).

1. **Upload the notebook** to Kaggle or Google Colab. On Kaggle, turn on a GPU under Settings → Accelerator (GPU T4 x2 or P100). On Colab, choose Runtime → Change runtime type → T4 GPU.
2. **Add a Hugging Face read token** as a secret named `HF_TOKEN`: on Kaggle under Add-ons → Secrets, on Colab under the key icon (Secrets). Allow notebook access. First accept the terms for [ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large](https://huggingface.co/ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large) and the gated datasets (IndicVoices, Kathbath, and the full Vaani set if used).
3. **Run all cells.** If the session stops, run the notebook again to resume from the latest checkpoint. Colab saves checkpoints to Google Drive. On Kaggle, save the previous output and attach it as input in a new session. Check that the training stages have finished before keeping the exported model.
4. **Download `vaanix-accurate-finetuned.zip`** from Kaggle's Output tab or the Colab download (also saved in Google Drive under `MyDrive/vaanix_indicconformer`). Unzip and start the server with it:

   ```bash
   mkdir -p models/telugu-asr-accurate-finetuned
   unzip vaanix-accurate-finetuned.zip -d models/telugu-asr-accurate-finetuned
   VAANI_ASR_MODEL=accurate VAANI_ASR_ACCURATE_DIR="$PWD/models/telugu-asr-accurate-finetuned" vaanix serve
   ```

5. **Score it on the held-out clips.** The benchmark script does not read `VAANI_ASR_ACCURATE_DIR`; it always loads `eval/.cache/models/indicconformer-te-onnx-int8`. Back up that folder and copy the new files in. If the benchmark audio is missing, first run `.venv311/bin/python eval/prepare_eval.py`.

   ```bash
   cp -R eval/.cache/models/indicconformer-te-onnx-int8 eval/.cache/models/indicconformer-te-onnx-int8.orig
   cp models/telugu-asr-accurate-finetuned/model.int8.onnx models/telugu-asr-accurate-finetuned/vocab.txt models/telugu-asr-accurate-finetuned/config.json eval/.cache/models/indicconformer-te-onnx-int8/
   .venv311/bin/python eval/bench_accurate.py --model indicconformer-te-onnx-int8 --manifest eval/manifest_test.jsonl --tag finetuned_test120
   cp eval/.cache/models/indicconformer-te-onnx-int8.orig/model.int8.onnx eval/.cache/models/indicconformer-te-onnx-int8.orig/vocab.txt eval/.cache/models/indicconformer-te-onnx-int8.orig/config.json eval/.cache/models/indicconformer-te-onnx-int8/
   ```

   The last command restores the original benchmark model, which the default server may also load. If you have no benchmark copy of the model yet, download one with `.venv311/bin/python -c "from telugu_speech.asr.indicconformer_onnx import ensure_accurate_model_dir; ensure_accurate_model_dir('eval/.cache/models/indicconformer-te-onnx-int8')"`.
6. **Keep the fine-tuned model only if it is better.** Compare normalized WER with the current 0.3518 on the 120 held-out clips, and check each slice (noisy Andhra phone recordings, FLEURS and OpenSLR 66). The results are saved in `eval/results/finetuned_test120_indicconformer-te-onnx-int8.json`. To go back to the default model, unset `VAANI_ASR_MODEL` and `VAANI_ASR_ACCURATE_DIR` and restart.

## 2. Call that API from any language

Only the base URL changes. The key is the one you set in `TELUGU_API_KEYS`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8030/v1", api_key="local")

with client.audio.speech.with_streaming_response.create(
    model="vaani-tts",
    voice="sravani",
    input="నమస్కారం",
    response_format="wav",
) as response:
    response.stream_to_file("speech.wav")

with open("clip.wav", "rb") as audio:
    print(client.audio.transcriptions.create(
        model="vaani-asr", file=audio, language="te",
    ).text)
```

| Call | What it does |
| --- | --- |
| `POST /v1/audio/speech` | Telugu text in, audio out. Voices: `sravani` (default), `srinivas`. Leave `voice` out to get Sravani. |
| `POST /v1/audio/transcriptions` | Audio in, Telugu text out. `model` is `vaani-asr` or `vaani-asr-small` (the server's configured recognizer), or `vaani-asr-accurate` (accurate). `language` must be `te`. |
| `GET /v1/audio/voices` | Installed voices. |
| `GET /v1/models` | Model list. |
| `GET /api/v1/health` | No key. `ok` when the process is up. |

`vaani-tts-piper` is a name alias for the installed VaaniX voice. Piper is not installed. `mp3`, `opus`, and `flac` use the ffmpeg program when it works. If ffmpeg is missing or broken, the server converts with PyAV instead, so these formats still work. If both fail, the reply is `500` `transcode_failed` and says to ask for `response_format=wav`. WAV always works. Examples: `examples/python_openai_sdk.py`, `examples/javascript_openai_sdk.js`, `examples/curl.sh`.

Native routes, if you are not using an OpenAI SDK:

```bash
curl -s -H "Authorization: Bearer $TELUGU_API_KEYS" \
  -H "Content-Type: application/json" \
  -d '{"text":"నమస్కారం","language":"te","voice":"telugu_sravani","format":"wav"}' \
  http://127.0.0.1:8030/api/v1/tts/generate
```

The JSON includes `audio_url`. Download that URL with the same key.

For speech to text, `POST /api/v1/stt` and `POST /api/v1/asr/transcribe` take the file in the `audio` field. They accept wav, webm, ogg, m4a, mp3, flac, and mp4. A file that is not readable audio returns `400` with code `invalid_audio`.

```bash
curl -s -F "audio=@clip.mp3" http://127.0.0.1:8030/api/v1/stt
```

Many apps can share one server. By default the server sends no CORS headers, so a browser page on another origin cannot call it directly. To allow that, list the origins: `VAANI_CORS_ORIGINS=http://localhost:5173,https://your-app.example`. The server then accepts the `Authorization` and `X-API-Key` headers and exposes the `X-Vaani-*` response headers. Server-to-server calls do not need CORS.

## 3. Use the package inside your program

No server. Same engines. From the cloned repository, install this version with:

```bash
pip install .
```

```python
from pathlib import Path
from telugu_speech.asr.indicconformer_onnx import IndicConformerOnnxBackend
from telugu_speech.asr.infer import FasterWhisperBackend
from telugu_speech.tts.voices import backend_for_voice

voice = backend_for_voice("telugu_default")  # Sravani, the default voice
voice.synthesize("నమస్కారం", None, "", Path("speech.wav"))

# Accurate (default recognizer). Downloads on first use.
# Pass a folder, for example IndicConformerOnnxBackend("models/telugu-asr-accurate-finetuned"),
# or set VAANI_ASR_ACCURATE_DIR to load a local model.
recognizer = IndicConformerOnnxBackend()
print(recognizer.transcribe(Path("clip.wav")))

# Low-memory option:
# micro = FasterWhisperBackend("models/telugu-asr-micro")
# print(micro.transcribe(Path("clip.wav")))
```

`IndicConformerOnnxBackend()` does not fall back to micro. Use `AccurateWithMicroFallback()` from the same module for the server's default behaviour with automatic fallback. Direct Python classes choose their own backend; `VAANI_ASR_MODEL` selects the server's recognizer.

`pip install vaanix` installs the speech libraries (under 1 MB). The Srinivas and Sravani voice files (licence `other`) download once, about 139 MB, on the first speech call, so that first call needs the network. The recognizer weights are not in the package: the accurate model downloads on first transcription, and the optional micro model must be provided in `models/telugu-asr-micro`. The Python import stays `telugu_speech`. Start the server with `vaanix serve`; `vaani-api` and `telugu-api` still work.

```bash
pip install build
python -m build
```

## Voices

| Id | API name | What you hear |
| --- | --- | --- |
| `telugu_srinivas` | `srinivas` | Male. [sample](lite/voices/samples/srinivas.wav) |
| `telugu_sravani` | `sravani` | Female. Default. [sample](lite/voices/samples/sravani.wav) |

Both voices share the VaaniX voice pack in `lite/models/vaanix-voice-te`. Existing installs that use the previous folder name or user cache continue to work.

**Where the voices come from.** A Git checkout uses the files in `lite/models/vaanix-voice-te`. A pip install does not include the voice files. On the first speech call, VaaniX downloads them once (about 139 MB) from the `voices-v1` release on GitHub, checks them, and saves them in `~/.cache/vaanix/vaanix-voice-te`. Later calls use the saved copy.

VaaniX looks for the voices in this order:

1. The folder in `VAANI_VOICE_DIR` (the older name `VAANIX_VOICE_DIR` also works).
2. `lite/models/vaanix-voice-te` in the current folder (a Git checkout).
3. Voices saved in the cache: `VAANI_CACHE_DIR` if set, otherwise `~/.cache/vaanix`.
4. Download on first use.

To download the voices ahead of time, for example before going offline:

```bash
vaanix download-voices
```

For an offline computer, run that on a computer with internet and copy the cache folder across, or copy the unpacked `vaanix-voice-te` folder across and set `VAANI_VOICE_DIR` to it. `VAANI_VOICE_URL` changes where the download comes from. With `VAANI_OFFLINE=1`, VaaniX never downloads and shows a clear message if the voices are missing.

The older fetch script still works in a Git checkout:

```bash
.venv311/bin/python scripts/fetch_lite_voice.py
```

## Memory

One process. Nothing is loaded until the first call. One speech engine stays in memory after the first speech call. A second engine appears only while two speech calls overlap, and the extra copy is dropped when that call ends. The default is 2 speech slots, set with `VAANI_TTS_SLOTS` or `TELUGU_SPEECH_SLOTS`, cap 4. One recognizer is shared by all transcription calls.

Long speech is decoded in short overlapping pieces of about 4.5 seconds, so a long line does not need one large decode. The audio is extremely close to a single decode, but not always byte-identical.

Measured 24 Dec 2026 on an Apple M5, 16 GB, CPU, with `footprint` `phys_footprint`, server started with `telugu-api`:

| Load | RAM |
| --- | --- |
| Idle, before any call | 46 MB |
| After one speech call | 191 MB |
| After one speech call and one transcription | 327 MB |
| 8 speech calls at once, peak | 913 MB |
| After that burst, with no more requests | 359 MB within about 25 seconds |

On macOS, `telugu-api` sets `MallocLargeCache=0` before it starts, so freed buffers go back to the OS. If you start the app another way, for example with `uvicorn` directly, set `MallocLargeCache=0` yourself.

Speech-to-text only, fresh server, one transcription of a 10-second clip, then 8 transcriptions at once (macOS phys_footprint): default accurate peaked at 233-235 MB and was 118 MB after the burst and the idle sweep; VAANI_ASR_MODEL=micro peaked at 261-264 MB and was 134-135 MB after.

After several speech calls overlap, each server worker thread that ran speech keeps about 50 MB. The server checks every 15 seconds and retires worker threads that have been idle for 10 seconds, so that memory comes back even when no more requests arrive.

Set `VAANI_TTS_SLOTS=1` on a 1 GB machine.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `TELUGU_SPEECH_AUTH` | `local_open` (`required` in Docker) | No key. Set `required` and `TELUGU_API_KEYS` if other computers can reach the port. |
| `TELUGU_API_KEYS` | empty | Comma-separated bearer keys. |
| `TELUGU_HOST` | `127.0.0.1` | Bind address. `VAANI_HOST` also works. |
| `TELUGU_PORT` | `8030` | Port. `VAANI_PORT` also works. |
| `VAANI_ASR_MODEL` | unset: accurate with fallback to micro | `micro` (also `lite` or `models/telugu-asr-micro`) selects the low-memory recognizer. `accurate` selects accurate with no fallback. |
| `VAANI_ASR_ACCURATE_DIR` | unset: local folders, then `~/.cache/vaani/telugu-asr-accurate` | Local accurate model folder, for example a fine-tuned model. Contains `model.int8.onnx`, `vocab.txt` and `config.json`. |
| `VAANI_ASR_ACCURATE_MEM_ARENA` | `0` | Set `1` to turn the onnxruntime CPU memory arena back on for accurate. Leave off to use less memory. |
| `VAANI_OFFLINE` | `0` | Set `1` to prevent downloads. Cached and local models still work. |
| `VAANI_ASR_LM` | on | Language-model beam search for accurate. Set `0` to use greedy decoding. Needs `pyctcdecode`, `kenlm` and the LM file; otherwise greedy decoding is used. |
| `VAANI_VOICE_DIR` | unset | Folder that holds the voice pack. Checked before the checkout, the cache and any download. |
| `VAANI_VOICE_URL` | GitHub release asset `voices-v1/vaanix-voice-te.tar.gz` | Where the voice files are downloaded from on first use when they are not found locally. The download is checked with SHA-256. |
| `VAANI_ASR_LM_URL` | GitHub release asset `asr-lm-v1/telugu_3gram.bin` | Where the LM file is downloaded from on first use when it is not found locally. |
| `VAANI_ASR_LM_PATH` | unset | Path to the language-model file. |
| `VAANI_CUSTOM_WORDS` | unset | File with one custom word or phrase per line, used for every transcription by accurate. |
| `VAANI_TTS_SLOTS` | `2` | Overlapping speech engines, 1–4. `TELUGU_SPEECH_SLOTS` also works. |
| `TELUGU_CPU_THREADS` | `2` | Threads per engine. |
| `VAANI_CORS_ORIGINS` | empty | Browser origins allowed to call the API, comma-separated. |
| `BHASHA_ENABLE_PLATFORM` | `1` in code | Set `0` to run this speech API only. |

Copy names from `.env.example`. Do not commit real keys. More details: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Docker

The image is CPU-only and runs as a non-root user on port 8030. It includes the voice pack: copied from the checkout when it has the real Git LFS files, otherwise downloaded during the build. So the container can speak offline. With `--build-arg VAANIX_INCLUDE_VOICES=0`, the voices are left out and download once into the cache volume on first start. By default, speech recognition downloads the accurate model on the first transcription and stores it in the cache volume.

Containers require an API key by default. Generate a long random key and pass it in `TELUGU_API_KEYS`:

```bash
docker build -t vaanix:local .
export TELUGU_API_KEYS="$(openssl rand -hex 24)"
docker run --rm -d --name vaanix -p 127.0.0.1:8030:8030 \
  -e TELUGU_API_KEYS \
  -v vaanix-cache:/home/vaani/.cache/vaani \
  -v "$PWD/models:/app/models:ro" \
  vaanix:local

curl -s http://127.0.0.1:8030/health
curl -s http://127.0.0.1:8030/v1/audio/speech \
  -H "Authorization: Bearer $TELUGU_API_KEYS" \
  -H "Content-Type: application/json" \
  -d '{"model":"vaani-tts","voice":"sravani","input":"నమస్కారం","response_format":"wav"}' \
  -o speech.wav
docker stop vaanix
```

If the container starts without an API key, protected requests from other machines return 503. For local use only, you can leave out the key and pass `-e TELUGU_SPEECH_AUTH=local_open`; keep the port bound to `127.0.0.1`. Several apps can use different keys if you separate them with commas in `TELUGU_API_KEYS`.

You can omit the `models` mount and still use the default accurate recognizer, which downloads into the cache volume. To provide the micro recognizer instead, put it in `telugu-asr-micro` inside the cache volume. Add `-e VAANI_ASR_MODEL=micro` to use it. Set `VAANI_REQUIRE_ASR=1` to stop the container when the recognizer is missing. To build a smaller image that downloads voices on first start, pass `--build-arg VAANIX_INCLUDE_VOICES=0`. Set `VAANI_OFFLINE=1` to prevent downloads.

With Docker Compose:

```bash
cp .env.example .env
# Edit .env and set TELUGU_API_KEYS to a long random key.
docker compose up --build -d
```

After a release, pull the published image instead of building:

```bash
docker pull ghcr.io/mani1028/vaanix:latest
```

## Static website

`index.html` can be opened directly or hosted as a static site, such as GitHub Pages. Copy `index.html` and `lite/voices/samples/` to the static host so the saved samples still play. To preview it locally:

```bash
python3 -m http.server 8080 --bind 127.0.0.1
```

Open `http://127.0.0.1:8080/`. In a separate terminal, start VaaniX and allow that website to call it:

```bash
vaanix serve --cors-origin http://127.0.0.1:8080
```

The studio shows a connection panel. Enter your VaaniX server address, usually `http://127.0.0.1:8030`, and press **Connect**. You can also add `?api=http://127.0.0.1:8030` to the page address. For GitHub Pages, allow your site's origin, for example `vaanix serve --cors-origin https://mani1028.github.io`. **Open server website** opens the same studio directly on your server and does not need CORS.

## Releasing

One-time setup:

1. On PyPI, open **Your account → Publishing** (or the publishing settings of the existing `vaanix` project) and add a GitHub trusted publisher:
   - Owner: `mani1028`
   - Repository: `VaaniX`
   - Workflow: `release.yml`
   - Environment: `pypi`
2. On GitHub, under **Settings → Environments**, create the environment `pypi`. Optionally restrict it to tags named `v*`.
3. Under **Settings → Actions → General**, enable GitHub Actions. The release workflow requests `packages: write` and `id-token: write` itself, so no PyPI token or container registry password needs to be stored. If an existing GHCR package named `vaanix` was not created by this workflow, open its **Package settings → Manage Actions access** and give this repository write access.
4. After the first release, open the `vaanix` package on GitHub and change its visibility to **Public** if other people should be able to pull it without signing in.

For each release, set the same new version in `pyproject.toml` and `src/telugu_speech/__init__.py`, run the tests, and commit and push the change. Then create and push a matching tag:

```bash
git tag v0.3.2
git push origin v0.3.2
```

Only pushing a version tag starts `.github/workflows/release.yml`. It runs the tests, checks that the tag matches both versions, builds the Python packages, publishes them to PyPI, and publishes the container for amd64 and arm64 to GHCR. Review the voice-pack licence before redistributing the packages or image.

## Licences

| Part | Licence |
| --- | --- |
| Server code | MIT (`LICENSE`) |
| Accurate recognizer weights (default) | MIT — AI4Bharat IndicConformer Telugu, ONNX conversion by [OpenVoiceOS](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-te-onnx) |
| Micro recognizer weights | Apache-2.0 |
| VaaniX voice pack | `other` — read `lite/models/vaanix-voice-te/README.md` before you redistribute it |

## Checks

```bash
.venv311/bin/python -m pytest -q
```

Tests do not need the weight files. Speech tests pass without the optional platform. `/platform/v1/health` exists only when `BHASHA_ENABLE_PLATFORM=1`.

## Limits

- Telugu only. No translation.
- The recognizer figure is 10 clean clips, not a public benchmark.
- The voice figure is this recognizer listening to the voice, not a human score.
- The websocket answers a whole chunk and sets `streaming` to false.
- `speed` (0.25–4.0) adjusts playback tempo without changing pitch via PyAV.

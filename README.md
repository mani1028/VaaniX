# Vaani X

Open-source Telugu speech, offered free. One package. Two ways to use it.

Host it as an API, and every site you run calls that one server. Or import the same package inside a Python program and speak or transcribe with no HTTP server. Both ways use Srinivas, Sravani, and the tiny Telugu recognizer.

Telugu only. CPU. No GPU required. The server code is MIT. The voice weights are not in the package, and their card licence is `other` — read it before a paid product.

This is a usable self-hosted prototype. It is not a measured match for Sarvam, and it is not 100% accurate.

## Accuracy

Recognizer, 20 Nov 2026, 10 clean clips, tiny model: **WER 0.2899**, **CER 0.0811**. About 71% of words came back exactly right. English words inside Telugu were 0 of 53 on a separate Andhra set.

Voice, 28 Nov 2026, 12 sentences scored by this same recognizer (not a human listener): relative CER **0.081**. Some words still come out as different words, including టీ, ఎప్పుడు on Srinivas, and వాన on Sravani.

## 1. Host it from GitHub

Anyone can clone this repo and run the API.

```bash
git clone https://github.com/mani1028/VaaniX.git
cd VaaniX
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install vaanix
```

`pyproject.toml` pins `av>=11,<19`, because `av` 19.x breaks `faster-whisper` audio decoding. For a reproducible install, use `pip install -r requirements.lock`.

Weights are not in the git tree. Put them next to the process, or the matching route returns 503.

| Path | Role |
| --- | --- |
| `models/telugu-asr-micro` | Speech to text. Int8 Telugu Whisper tiny. |
| VaaniX voice pack (`lite/models/hima-tts-nano-te`) | Text to speech. Sravani (default) and Srinivas. |

The recognizer is built from `vasista22/whisper-telugu-tiny` (Apache-2.0) with `python scripts/compress_models.py --asr-only`, which needs `torch`, `transformers`, `ctranslate2`, and `huggingface_hub`. Check a copy you already have with `python scripts/fetch_models.py --model telugu-asr-micro --verify`.

```bash
export TELUGU_SPEECH_AUTH=local_open
export TELUGU_HOST=127.0.0.1
export TELUGU_PORT=8030
export BHASHA_ENABLE_PLATFORM=0
telugu-api
```

The default is `127.0.0.1:8030`, so the port line is optional. `TELUGU_PORT` and `VAANI_PORT` both change it.

Open `http://127.0.0.1:8030/`. On this machine the page can press Play without a key. Any other machine still sends `Authorization: Bearer <key>`.

```bash
curl -s http://127.0.0.1:8030/api/v1/health
```

Docker, weights mounted, never baked into the image:

```bash
docker build -t vaani-x:0.2.4-slim .
docker compose up --build -d
```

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
| `POST /v1/audio/transcriptions` | Audio in, Telugu text out. `model` is `vaani-asr` or `vaani-asr-small`. `language` must be `te`. |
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

No server. Same engines. Install from this repo until the name is on PyPI.

```bash
pip install vaanix
```

```python
from pathlib import Path
from telugu_speech.asr.infer import FasterWhisperBackend
from telugu_speech.tts.voices import backend_for_voice

voice = backend_for_voice("telugu_default")  # Sravani, the default voice
voice.synthesize("నమస్కారం", None, "", Path("speech.wav"))

recognizer = FasterWhisperBackend("models/telugu-asr-micro")
print(recognizer.transcribe(Path("clip.wav")))
```

`pip install vaanix` installs the speech libraries. Srinivas and Sravani are inside the wheel (licence `other`), so speaking does not use the network after that install. The recognizer weights are not in the package. The Python import stays `telugu_speech`. Start the server with `vaani-api` or `telugu-api`.

```bash
pip install build
python -m build
```

## Voices

| Id | API name | What you hear |
| --- | --- | --- |
| `telugu_srinivas` | `srinivas` | Male. [sample](lite/voices/samples/srinivas.wav) |
| `telugu_sravani` | `sravani` | Female. Default. [sample](lite/voices/samples/sravani.wav) |

Both voices share the VaaniX voice pack in `lite/models/hima-tts-nano-te`. Fetch that pack when the folder is missing:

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

After several speech calls overlap, each server worker thread that ran speech keeps about 50 MB. The server checks every 15 seconds and retires worker threads that have been idle for 10 seconds, so that memory comes back even when no more requests arrive.

Set `VAANI_TTS_SLOTS=1` on a 1 GB machine.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `TELUGU_SPEECH_AUTH` | `local_open` | No key. Set `required` and `TELUGU_API_KEYS` only if other computers can reach the port. |
| `TELUGU_API_KEYS` | empty | Comma-separated bearer keys. |
| `TELUGU_HOST` | `127.0.0.1` | Bind address. `VAANI_HOST` also works. |
| `TELUGU_PORT` | `8030` | Port. `VAANI_PORT` also works. |
| `VAANI_TTS_SLOTS` | `2` | Overlapping speech engines, 1–4. `TELUGU_SPEECH_SLOTS` also works. |
| `TELUGU_CPU_THREADS` | `2` | Threads per engine. |
| `VAANI_CORS_ORIGINS` | empty | Browser origins allowed to call the API, comma-separated. |
| `BHASHA_ENABLE_PLATFORM` | `1` in code | Set `0` to run this speech API only. |

Copy names from `.env.example`. Do not commit real keys.

## Licences

| Part | Licence |
| --- | --- |
| Server code | MIT (`LICENSE`) |
| Recognizer weights | Apache-2.0 |
| VaaniX voice pack | `other` — read `lite/models/hima-tts-nano-te/README.md` before you redistribute it |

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

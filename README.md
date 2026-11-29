# Vaani X

Open-source Telugu speech. One package. Two ways to use it.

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
pip install -e ".[host]"
```

Weights are not in the git tree. Put them next to the process, or the matching route returns 503.

| Path | Role |
| --- | --- |
| `models/telugu-asr-micro` | Speech to text. Int8 Telugu Whisper tiny. |
| `lite/models/hima-tts-nano-te` | Text to speech. Srinivas and Sravani. |

```bash
export TELUGU_SPEECH_AUTH=local_open
export TELUGU_HOST=127.0.0.1
export TELUGU_PORT=8000
export BHASHA_ENABLE_PLATFORM=0
telugu-api
```

Open `http://127.0.0.1:8000/`. On this machine the page can press Play without a key. Any other machine still sends `Authorization: Bearer <key>`.

```bash
curl -s http://127.0.0.1:8000/api/v1/health
```

Docker, weights mounted, never baked into the image:

```bash
docker build -t vaani-x:0.2.0-slim .
docker compose up --build -d
```

## 2. Call that API from any language

Only the base URL changes. The key is the one you set in `TELUGU_API_KEYS`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")

with client.audio.speech.with_streaming_response.create(
    model="vaani-tts-hima",
    voice="srinivas",
    input="నమస్కారం",
    response_format="wav",
) as response:
    response.stream_to_file("speech.wav")

with open("clip.wav", "rb") as audio:
    print(client.audio.transcriptions.create(
        model="vaani-asr-small", file=audio, language="te",
    ).text)
```

| Call | What it does |
| --- | --- |
| `POST /v1/audio/speech` | Telugu text in, WAV out. Voices: `srinivas`, `sravani`. |
| `POST /v1/audio/transcriptions` | WAV in, Telugu text out. `language` must be `te`. |
| `GET /v1/audio/voices` | Installed voices. |
| `GET /v1/models` | Model list. |
| `GET /api/v1/health` | No key. `ok` when the process is up. |

`vaani-tts-piper` is a name alias for the installed Hima voice. Piper is not installed. `mp3`, `opus`, and `flac` need ffmpeg on the host. WAV always works. Examples: `examples/python_openai_sdk.py`, `examples/javascript_openai_sdk.js`, `examples/curl.sh`.

Native routes, if you are not using an OpenAI SDK:

```bash
curl -s -H "Authorization: Bearer $TELUGU_API_KEYS" \
  -H "Content-Type: application/json" \
  -d '{"text":"నమస్కారం","language":"te","voice":"telugu_sravani","format":"wav"}' \
  http://127.0.0.1:8000/api/v1/tts/generate
```

The JSON includes `audio_url`. Download that URL with the same key.

## 3. Use the package inside your program

No server. Same engines. Install from this repo until the name is on PyPI.

```bash
pip install -e ".[host]"
```

```python
from pathlib import Path
from telugu_speech.asr.infer import FasterWhisperBackend
from telugu_speech.tts.voices import backend_for_voice

voice = backend_for_voice("telugu_srinivas")
voice.synthesize("నమస్కారం", None, "", Path("speech.wav"))

recognizer = FasterWhisperBackend("models/telugu-asr-micro")
print(recognizer.transcribe(Path("clip.wav")))
```

When you publish the wheel, the install line becomes `pip install "vaanix[host]"`. The Hima voices Srinivas and Sravani are inside that wheel (licence `other`). The extra custom-voice graphs are not, so the file stays under PyPI's size limit. Importing `telugu_speech` downloads the real Srinivas and Sravani weights when the installed files are Git LFS pointers, and stores them in `~/.cache/vaanix/`. A publish build refuses to upload a wheel that still contains those pointers. The recognizer weights are not. The Python import stays `telugu_speech`. Start the server with `vaani-api` or `telugu-api`.

```bash
pip install build
python -m build
```

## Voices

| Id | API name | What you hear |
| --- | --- | --- |
| `telugu_srinivas` | `srinivas` | Male. Default. [sample](lite/voices/samples/srinivas.wav) |
| `telugu_sravani` | `sravani` | Female. [sample](lite/voices/samples/sravani.wav) |

Both voices share `lite/models/hima-tts-nano-te`. Fetch that pack when the folder is missing:

```bash
.venv311/bin/python scripts/fetch_lite_voice.py
```

## Memory

One process. One engine while idle. A second engine appears only while two speech calls overlap, then the extra copy is dropped. Default is 2 speech slots, cap 4.

Measured 20 Nov 2026 on an Apple M5, 16 GB, CPU, short lines:

| Load | RAM |
| --- | --- |
| 1 speech call | 260–470 MB |
| 2 speech calls overlapping | 640–720 MB |
| Tiny recognizer on top | about 350–540 MB more |

About 6–8 new short lines per second with 2 engines. A long line gives the slot back between pieces. A long recording holds the one recognizer until that file is finished.

Set `TELUGU_SPEECH_SLOTS=1` on a 1 GB machine.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `TELUGU_SPEECH_AUTH` | `local_open` | No key. Set `required` and `TELUGU_API_KEYS` only if other computers can reach the port. |
| `TELUGU_API_KEYS` | empty | Comma-separated bearer keys. |
| `TELUGU_HOST` | `127.0.0.1` | Bind address. |
| `TELUGU_PORT` | `8000` | Port. |
| `TELUGU_SPEECH_SLOTS` | `2` | Overlapping speech engines. Cap 4. |
| `TELUGU_CPU_THREADS` | `2` | Threads per engine. |
| `BHASHA_ENABLE_PLATFORM` | `1` in code | Set `0` to run this speech API only. |

Copy names from `.env.example`. Do not commit real keys.

## Licences

| Part | Licence |
| --- | --- |
| Server code | MIT (`LICENSE`) |
| Recognizer weights | Apache-2.0 |
| Hima voice pack | `other` — read `lite/models/hima-tts-nano-te/README.md` before you redistribute it |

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
- `speed` is accepted and does not change the voice.

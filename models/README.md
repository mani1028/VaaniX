# Local model packages

| Folder | Role | Size | Notes |
| --- | --- | ---: | --- |
| `telugu-asr-micro/` | **Default STT** | ~42 MB | Telugu Whisper tiny int8 (Apache-2.0, converted from `vasista22/whisper-telugu-tiny`) |
| `telugu-asr/` | Optional STT | ~241 MB | More accurate Telugu small (Apache-2.0) |
| `telugu-tts-micro/` | Legacy optional TTS | ~25 MB | MMS Telugu int8-on-disk; **CC-BY-NC-4.0** (non-commercial). Active default TTS is the VaaniX voice pack in `lite/models/hima-tts-nano-te` (ONNX int8). |
| `telugu-tts/` | Legacy TTS source | ~139 MB | Used only to build `telugu-tts-micro` |

## Obtaining and verifying `models/telugu-asr-micro`

There is currently no pre-hosted CTranslate2 download URL for `models/telugu-asr-micro`.
Build it locally from `vasista22/whisper-telugu-tiny` (requires `torch`, `transformers`, `ctranslate2`, and `huggingface_hub`):

```bash
python scripts/compress_models.py --asr-only
```

Verify an existing local copy against the pinned combined SHA-256 in `configs/models.yaml`:

```bash
python scripts/fetch_models.py --model telugu-asr-micro --verify
```

# syntax=docker/dockerfile:1
# VaaniX: slim, CPU-only image. PyAV handles audio conversion; no system ffmpeg.
#
# Build:
#   docker build -t vaanix:local .
# Run locally (publish the port on this computer only):
#   docker run --rm -p 127.0.0.1:8030:8030 \
#     -e TELUGU_SPEECH_AUTH=local_open \
#     -v vaanix-cache:/home/vaani/.cache/vaani \
#     -v "$PWD/models:/app/models:ro" \
#     vaanix:local
#
# The voice pack is copied into the image when the checkout has the real Git LFS
# files. Otherwise it is downloaded from the voices-v1 release during the build,
# so the container works offline. With --build-arg VAANIX_INCLUDE_VOICES=0 it is
# downloaded once into the cache volume on first start instead.
# The speech recognizer is mounted from the host or placed in the cache volume.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VAANIX_NO_VOICE_DOWNLOAD=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE index.html requirements.lock ./
COPY src ./src
COPY platform/src ./platform/src
COPY configs ./configs
COPY lite ./lite

ARG VAANIX_INCLUDE_VOICES=1
ARG VAANI_VOICE_URL=
RUN python - <<'PY'
import os, shutil
from pathlib import Path

pack = "vaanix-voice-te"
files = [
    "prefix.safetensors", "tokenizer.model",
    "hima_onnx/__init__.py", "text/indic_languages.py", "text/normalize.py",
    "voices/voices.json", "voices/voices.safetensors",
    "onnx/decoder_int8.onnx", "onnx/voices/frame_int8.onnx", "onnx/voices/step_int8.onnx",
]
root = Path("/build")
bundle = root / "src/telugu_speech/_voices"
stage = root / "voice-pack"

def usable(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        return not handle.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")

# The wheel no longer carries the voices. Keep the sample clips, and stage the
# voice pack so the final image can copy it to /app/lite/models/vaanix-voice-te.
shutil.rmtree(bundle, ignore_errors=True)
(bundle / "samples").mkdir(parents=True)
for sample in (root / "lite/voices/samples").glob("*.wav"):
    shutil.copyfile(sample, bundle / "samples" / sample.name)
stage.mkdir(exist_ok=True)
if os.environ.get("VAANIX_INCLUDE_VOICES", "1") == "1":
    source = next((root / "lite/models" / name for name in (pack, "hima-tts-nano-te")
                   if all(usable(root / "lite/models" / name / f) for f in files)), None)
    if source is not None:
        shutil.copytree(source, stage / pack, ignore=shutil.ignore_patterns("__pycache__"))
        print("Voice pack copied from the checkout.")
    else:
        from telugu_speech.tts import voices

        voices.download_voice_pack(stage / pack, url=os.environ.get("VAANI_VOICE_URL") or None)
        print("Voice pack downloaded during the build.")
else:
    print("Voice pack will be downloaded or mounted at runtime.")
PY

RUN /opt/venv/bin/pip install -c requirements.lock ".[host]" \
    && /opt/venv/bin/pip install "camel-kenlm>=2026.2.7" pygtrie \
    && /opt/venv/bin/pip install --no-deps "pyctcdecode==0.5.0" \
    && /opt/venv/bin/pip uninstall -y pip setuptools wheel 2>/dev/null || true; \
    test -x /opt/venv/bin/vaanix \
    && find /opt/venv -type d -name __pycache__ -prune -exec rm -rf {} +

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    TELUGU_HOST=0.0.0.0 \
    TELUGU_PORT=8030 \
    BHASHA_ENABLE_PLATFORM=0 \
    VAANI_CACHE_DIR=/home/vaani/.cache/vaani

LABEL org.opencontainers.image.title="VaaniX" \
      org.opencontainers.image.description="Free, self-hosted Telugu speech-to-text and text-to-speech API." \
      org.opencontainers.image.source="https://github.com/mani1028/VaaniX" \
      org.opencontainers.image.licenses="MIT"

RUN useradd --create-home --uid 10001 vaani \
    && mkdir -p /app/models /app/lite/models /home/vaani/.cache/vaani /home/vaani/.cache/vaanix \
    && chown -R vaani:vaani /app /home/vaani

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=vaani:vaani /build/voice-pack/ /app/lite/models/
COPY --chmod=755 scripts/docker-entrypoint.sh /app/docker-entrypoint.sh

USER 10001
EXPOSE 8030
VOLUME ["/home/vaani/.cache/vaani"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('VAANI_PORT') or os.environ.get('TELUGU_PORT') or '8030'; urllib.request.urlopen('http://127.0.0.1:' + port + '/health', timeout=4)"]
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["vaanix", "serve"]

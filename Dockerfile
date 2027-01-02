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
# The voice pack is included when the checkout has the real Git LFS files.
# Otherwise it is downloaded once into the cache volume on first start.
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
RUN python - <<'PY'
import os, shutil
from pathlib import Path

pack = "vaanix-voice-te"
files = [
    "config.yaml", "prefix.safetensors", "tokenizer.model", "requirements.txt",
    "hima_onnx/__init__.py", "text/indic_languages.py", "text/normalize.py",
    "voices/voices.json", "voices/voices.safetensors",
    "onnx/decoder_int8.onnx", "onnx/voices/frame_int8.onnx", "onnx/voices/step_int8.onnx",
]
root = Path("/build")
bundle = root / "src/telugu_speech/_voices"

def usable(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        return not handle.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")

# Replace checkout symlinks with real files, or leave the voice pack out so
# the container downloads it at runtime.
source = next((root / "lite/models" / name for name in (pack, "hima-tts-nano-te")
               if all(usable(root / "lite/models" / name / f) for f in files)), None)
shutil.rmtree(bundle, ignore_errors=True)
(bundle / pack).mkdir(parents=True)
(bundle / "samples").mkdir()
if source is not None and os.environ.get("VAANIX_INCLUDE_VOICES", "1") == "1":
    for name in files:
        target = bundle / pack / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
else:
    print("Voice pack will be downloaded or mounted at runtime.")
for sample in (root / "lite/voices/samples").glob("*.wav"):
    shutil.copyfile(sample, bundle / "samples" / sample.name)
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
COPY --chmod=755 scripts/docker-entrypoint.sh /app/docker-entrypoint.sh

USER 10001
EXPOSE 8030
VOLUME ["/home/vaani/.cache/vaani"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port=os.environ.get('VAANI_PORT') or os.environ.get('TELUGU_PORT') or '8030'; urllib.request.urlopen('http://127.0.0.1:' + port + '/health', timeout=4)"]
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["vaanix", "serve"]

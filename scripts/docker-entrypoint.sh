#!/bin/sh
# VaaniX container entrypoint.
set -eu
exec python -m telugu_speech.container "$@"

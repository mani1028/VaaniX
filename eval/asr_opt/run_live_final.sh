#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
: > eval/asr_opt/live_final.txt
.venv311/bin/python eval/asr_opt/live_server.py default_final >> eval/asr_opt/live_final.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py micro_final VAANI_ASR_MODEL=micro >> eval/asr_opt/live_final.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py default_offline_fallback VAANI_OFFLINE=1 VAANI_ASR_ACCURATE_DIR=/tmp/vx7-missing-accurate >> eval/asr_opt/live_final.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py explicit_accurate_final VAANI_ASR_MODEL=accurate >> eval/asr_opt/live_final.txt 2>&1
echo LIVE_DONE >> eval/asr_opt/live_final.txt

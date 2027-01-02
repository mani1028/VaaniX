#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
: > eval/asr_opt/live_after.txt
.venv311/bin/python eval/asr_opt/live_server.py micro_after1 >> eval/asr_opt/live_after.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py accurate_after1 VAANI_ASR_MODEL=accurate >> eval/asr_opt/live_after.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py micro_after2 >> eval/asr_opt/live_after.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py accurate_after2 VAANI_ASR_MODEL=accurate >> eval/asr_opt/live_after.txt 2>&1
echo LIVE_DONE >> eval/asr_opt/live_after.txt

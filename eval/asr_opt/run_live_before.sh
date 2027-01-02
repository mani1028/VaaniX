#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
: > eval/asr_opt/live_before.txt
.venv311/bin/python eval/asr_opt/live_server.py micro_before >> eval/asr_opt/live_before.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py accurate_before VAANI_ASR_MODEL=accurate >> eval/asr_opt/live_before.txt 2>&1
.venv311/bin/python eval/asr_opt/live_server.py micro_req_accurate_before LIVE_MODEL=vaani-asr-accurate >> eval/asr_opt/live_before.txt 2>&1
echo LIVE_DONE >> eval/asr_opt/live_before.txt

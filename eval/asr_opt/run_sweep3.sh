#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
S=eval/asr_opt/sweep.sh
for i in 1 2 3; do
  sh $S base_r$i '{}'
  sh $S arenaoff_r$i '{"arena": false}'
  sh $S arenaoff_basic_r$i '{"arena": false, "opt_level": "ORT_ENABLE_BASIC"}'
done
echo "== long audio" >> eval/asr_opt/long_results.txt
for f in 30 60 120 300; do
  for arena in 1 0; do
    MallocLargeCache=0 .venv311/bin/python eval/asr_opt/long_mem.py eval/asr_opt/long_${f}s.wav $arena >> eval/asr_opt/long_results.txt 2>/dev/null
  done
done
echo SWEEP3_DONE >> eval/asr_opt/sweep_results.txt

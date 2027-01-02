#!/bin/sh
# usage: sweep.sh <label> <config-json> [manifest]
cd "/Users/visys/.cursor/tts sst"
label=$1; cfg=$2; man=${3:-eval/manifest_test.jsonl}
out=eval/asr_opt/preds_$label.jsonl
res=$(MallocLargeCache=0 .venv311/bin/python eval/asr_opt/opt_worker.py --manifest $man --out $out --config "$cfg" 2>eval/asr_opt/err_$label.log)
sc=$(.venv311/bin/python eval/asr_opt/score.py $man $out)
echo "$label | $cfg | $res | $sc" >> eval/asr_opt/sweep_results.txt

#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
: > eval/asr_opt/backend_results.txt
for i in 1 2 3; do
  r=$(MallocLargeCache=0 .venv311/bin/python eval/asr_opt/backend_worker.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_opt_$i.jsonl 2>/dev/null)
  sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_opt_$i.jsonl)
  echo "backend_optimized_mlc0 r$i | $r | $sc" >> eval/asr_opt/backend_results.txt
done
r=$(.venv311/bin/python eval/asr_opt/backend_worker.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_opt_nomlc.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_opt_nomlc.jsonl)
echo "backend_optimized_no_mlc | $r | $sc" >> eval/asr_opt/backend_results.txt
r=$(MallocLargeCache=0 VAANI_ASR_ACCURATE_MEM_ARENA=1 .venv311/bin/python eval/asr_opt/backend_worker.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_arena1.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest_test.jsonl eval/asr_opt/preds_backend_arena1.jsonl)
echo "backend_arena_on_mlc0 | $r | $sc" >> eval/asr_opt/backend_results.txt
r=$(MallocLargeCache=0 .venv311/bin/python eval/asr_opt/backend_worker.py eval/manifest.jsonl eval/asr_opt/preds_backend_opt_all240.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest.jsonl eval/asr_opt/preds_backend_opt_all240.jsonl)
echo "backend_optimized_mlc0_all240 | $r | $sc" >> eval/asr_opt/backend_results.txt
r=$(.venv311/bin/python eval/asr_opt/backend_worker.py eval/manifest.jsonl eval/asr_opt/preds_backend_opt_all240_nomlc.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest.jsonl eval/asr_opt/preds_backend_opt_all240_nomlc.jsonl)
echo "backend_optimized_no_mlc_all240 | $r | $sc" >> eval/asr_opt/backend_results.txt
r=$(.venv311/bin/python eval/asr_opt/micro_worker.py eval/manifest.jsonl eval/asr_opt/preds_micro_all240.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest.jsonl eval/asr_opt/preds_micro_all240.jsonl)
echo "micro_no_mlc_all240 | $r | $sc" >> eval/asr_opt/backend_results.txt
r=$(MallocLargeCache=0 .venv311/bin/python eval/asr_opt/micro_worker.py eval/manifest.jsonl eval/asr_opt/preds_micro_all240_mlc0.jsonl 2>/dev/null)
sc=$(.venv311/bin/python eval/asr_opt/score.py eval/manifest.jsonl eval/asr_opt/preds_micro_all240_mlc0.jsonl)
echo "micro_mlc0_all240 | $r | $sc" >> eval/asr_opt/backend_results.txt
echo BACKEND_DONE >> eval/asr_opt/backend_results.txt

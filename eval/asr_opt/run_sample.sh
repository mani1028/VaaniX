#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
for i in 1 2 3 4 5 6; do
  for cfg in '{"arena": false}' '{}'; do
    MallocLargeCache=0 .venv311/bin/python eval/asr_opt/opt_worker.py --manifest eval/manifest_test.jsonl --out eval/asr_opt/preds_sample.jsonl --config "$cfg" > eval/asr_opt/sample_res.txt 2>/dev/null &
    P=$!
    while kill -0 $P 2>/dev/null; do
      fp=$(footprint -p $P 2>/dev/null | grep "phys_footprint:" | awk '{print $2}')
      rss=$(ps -o rss= -p $P | tr -d ' ')
      echo "$cfg fp=$fp rss_kb=$rss" >> eval/asr_opt/samples_$i.log
      sleep 0.2
    done
    wait $P
    echo "run $i cfg $cfg end: $(cat eval/asr_opt/sample_res.txt | cut -c1-80)" >> eval/asr_opt/sample_summary.txt
  done
done
echo SAMPLE_DONE >> eval/asr_opt/sample_summary.txt

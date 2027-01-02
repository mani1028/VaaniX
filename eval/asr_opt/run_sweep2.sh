#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
S=eval/asr_opt/sweep.sh
sh $S arena_off_optbasic '{"arena": false, "opt_level": "ORT_ENABLE_BASIC"}'
sh $S arena_off_repeat '{"arena": false}'
sh $S baseline_repeat '{}'
sh $S arena_off_chunk10 '{"arena": false, "chunk_s": 10, "overlap_s": 1.0}'
sh $S arena_off_chunk15 '{"arena": false, "chunk_s": 15, "overlap_s": 1.0}'
sh $S arena_off_threads4 '{"arena": false, "threads": 4}'
echo SWEEP2_DONE >> eval/asr_opt/sweep_results.txt

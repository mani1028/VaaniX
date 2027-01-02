#!/bin/sh
cd "/Users/visys/.cursor/tts sst"
: > eval/asr_opt/sweep_results.txt
S=eval/asr_opt/sweep.sh
sh $S baseline '{}'
sh $S arena_off '{"arena": false}'
sh $S mempattern_off '{"mem_pattern": false}'
sh $S sequential '{"sequential": true}'
sh $S threads1 '{"threads": 1}'
sh $S threads4 '{"threads": 4}'
sh $S opt_basic '{"opt_level": "ORT_ENABLE_BASIC"}'
sh $S opt_extended '{"opt_level": "ORT_ENABLE_EXTENDED"}'
sh $S env_alloc '{"env_alloc": true}'
sh $S arena_off_envalloc '{"arena": false, "env_alloc": true}'
sh $S arena_off_mempattern_off '{"arena": false, "mem_pattern": false}'
echo SWEEP_DONE >> eval/asr_opt/sweep_results.txt

#!/usr/bin/env bash
# Wait for the qwen dry launcher to exit, seed pred_qwen_full.jsonl with its non-error rows (same
# manifest rows, model and settings; eval_local_suite.py skips done (question, format) pairs), then
# start the qwen full run.
cd "$(dirname "$0")/../.."
until grep -q "exited\|giving up" logs/r7_launch_qwen_dry.log; do sleep 30; done
if [ ! -s results/r7/raw/pred_qwen_full.jsonl ]; then
  grep -v '"prediction": "\[ERROR\]"' results/r7/raw/pred_qwen_dry.jsonl > results/r7/raw/pred_qwen_full.jsonl
fi
MIN_FREE_MIB=22528 exec scripts/r7/r7_launch.sh qwen full "1 0 2 3" > logs/r7_launch_qwen_full.log 2>&1

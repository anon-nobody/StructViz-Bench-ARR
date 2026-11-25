#!/usr/bin/env bash
# R4 launcher: wait for a free GPU (>= MIN_FREE_MIB, polled every 60 s), then run one model job.
#
#   nohup scripts/r4/r4_launch.sh MODEL "0 2 3" [extra r4_run.py args] > logs/r4_launch_MODEL.log 2>&1 &
#
# A lock directory results/r4/locks/gpu<N> claims a GPU so two R4 jobs never share one; it is
# removed when the job exits. Relaunching resumes from results/r4/raw/MODEL.jsonl.
set -u
MODEL="$1"; GPUS="$2"; shift 2
MIN_FREE_MIB="${MIN_FREE_MIB:-30720}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/r4/locks results/r4/raw logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
if [ "$MODEL" = "qwen3vl8b" ]; then export PYTHONPATH="$ROOT/.tf_new"; fi

while true; do
  for g in $GPUS; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" | tr -d ' ')
    if [ "${free:-0}" -ge "$MIN_FREE_MIB" ] && mkdir "results/r4/locks/gpu$g" 2>/dev/null; then
      echo "[$(date '+%F %T')] $MODEL -> GPU $g (free ${free} MiB)"
      echo "$MODEL $$" > "results/r4/locks/gpu$g/owner"
      ./.venv/bin/python scripts/r4/r4_run.py --model "$MODEL" --gpu "$g" \
        --output "results/r4/raw/$MODEL.jsonl" --log "logs/r4_$MODEL.log" "$@"
      rc=$?
      rm -rf "results/r4/locks/gpu$g"
      echo "[$(date '+%F %T')] $MODEL exited rc=$rc"
      exit $rc
    fi
  done
  echo "[$(date '+%F %T')] waiting for a GPU in [$GPUS] with >= $MIN_FREE_MIB MiB free"
  sleep 60
done

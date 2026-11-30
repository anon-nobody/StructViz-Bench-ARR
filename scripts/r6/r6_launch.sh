#!/usr/bin/env bash
# R6 launcher (from scripts/r5/r5_launch.sh): wait for free GPU memory (polled every 60 s), then
# run one r6_run.py job.
#
#   nohup scripts/r6/r6_launch.sh MODEL PART "0 1 2 3" [extra r6_run.py args] \
#       >> logs/r6_launch_MODEL.PART.log 2>&1 &
#
# Env: MIN_FREE_MIB (default 16384 for qwen3b, 61440 for qwen72b-awq on one GPU);
# qwen72b-awq alternatively shards over two GPUs with >= PAIR_MIN_MIB (default 34816) free each,
# else over 2-4 GPUs each >= SHARD_MIN_MIB (20480) summing to >= SUM_MIN_MIB (65536).
# TAG names the output/log (default MODEL.PART); OUT_DIR the output dir (default results/r6/raw);
# SLOTS (default 2) R6 jobs may share one GPU when memory allows. Lock dirs
# results/r6/locks/gpu<N>_<slot> (removed on exit; stale locks whose owner pid is gone are
# cleared). Relaunching resumes; a job that exits with 75 (persistent CUDA OOM on a shared GPU)
# is relaunched automatically after 120 s.
set -u
MODEL="$1"; PART="$2"; GPUS="$3"; shift 3
TAG="${TAG:-$MODEL.$PART}"
SLOTS="${SLOTS:-2}"
OUT_DIR="${OUT_DIR:-results/r6/raw}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/r6/locks results/r6/raw logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
if [ "$MODEL" = "qwen72b-awq" ]; then
  export PYTHONPATH="$ROOT/.awq027"; DEF_MIN=61440
else
  DEF_MIN=16384
fi
MIN="${MIN_FREE_MIB:-$DEF_MIN}"
PAIR_MIN="${PAIR_MIN_MIB:-34816}"

free_of() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }

clear_stale() {
  for d in results/r6/locks/gpu*; do
    [ -d "$d" ] || continue
    pid=$(awk '{print $2}' "$d/owner" 2>/dev/null)
    if [ -n "${pid:-}" ] && ! kill -0 "$pid" 2>/dev/null; then rm -rf "$d"; fi
  done
}

claim() {  # claim a free slot on GPU $1 (none claimed there in the last 180 s, so a model
           # still loading is not counted as free memory); echoes the lock dir
  if [ -n "$(find results/r6/locks -maxdepth 1 -name "gpu$1_*" -newermt '-180 seconds' 2>/dev/null)" ]; then
    return 1
  fi
  for s in $(seq 1 "$SLOTS"); do
    if mkdir "results/r6/locks/gpu$1_$s" 2>/dev/null; then
      echo "$TAG $$" > "results/r6/locks/gpu$1_$s/owner"; echo "results/r6/locks/gpu$1_$s"; return 0
    fi
  done
  return 1
}

run() {  # run on CUDA devices $1 (comma list); remaining args = lock dirs
  local devs="$1"; shift
  echo "[$(date '+%F %T')] $TAG -> GPU $devs"
  ./.venv/bin/python scripts/r6/r6_run.py --model "$MODEL" --part "$PART" --gpu "$devs" \
    --output "$OUT_DIR/$TAG.jsonl" --log "logs/r6_$TAG.log" "${EXTRA[@]}"
  rc=$?
  rm -rf "$@"
  echo "[$(date '+%F %T')] $TAG exited rc=$rc"
  if [ "$rc" = 75 ]; then  # OOM on a shared GPU: wait and relaunch (resumes)
    sleep 120; return 0
  fi
  exit $rc
}

EXTRA=("$@")
while true; do
  clear_stale
  for g in $GPUS; do
    f=$(free_of "$g")
    if [ "${f:-0}" -ge "$MIN" ] && L=$(claim "$g"); then run "$g" "$L"; fi
  done
  if [ "$MODEL" = "qwen72b-awq" ]; then
    for g in $GPUS; do for h in $GPUS; do
      [ "$g" -lt "$h" ] || continue
      fg=$(free_of "$g"); fh=$(free_of "$h")
      if [ "${fg:-0}" -ge "$PAIR_MIN" ] && [ "${fh:-0}" -ge "$PAIR_MIN" ] && L1=$(claim "$g"); then
        if L2=$(claim "$h"); then run "$g,$h" "$L1" "$L2"; fi
        rm -rf "$L1"
      fi
    done; done
    # Fallback: 2-4 GPUs, each >= SHARD_MIN_MIB free, together >= SUM_MIN_MIB (pipeline shards).
    sel=(); tot=0; locks=()
    for g in $(for x in $GPUS; do echo "$(free_of "$x") $x"; done | sort -rn | awk -v m="${SHARD_MIN_MIB:-20480}" '$1 >= m {print $2}'); do
      sel+=("$g"); tot=$((tot + $(free_of "$g")))
      [ "$tot" -ge "${SUM_MIN_MIB:-65536}" ] && break
    done
    if [ "$tot" -ge "${SUM_MIN_MIB:-65536}" ] && [ "${#sel[@]}" -ge 2 ]; then
      ok=1
      for g in "${sel[@]}"; do if L=$(claim "$g"); then locks+=("$L"); else ok=0; fi; done
      if [ "$ok" = 1 ]; then run "$(IFS=,; echo "${sel[*]}")" "${locks[@]}"; fi
      rm -rf "${locks[@]}"
    fi
  fi
  echo "[$(date '+%F %T')] $TAG waiting for GPU memory in [$GPUS]"
  sleep 60
done

#!/usr/bin/env bash
# R5 launcher (from scripts/r4/r4_launch.sh): wait for free GPU memory (polled every 60 s), then
# run one r5_run.py job.
#
#   nohup scripts/r5/r5_launch.sh MODEL PART "0 1 2 3" [extra r5_run.py args] \
#       > logs/r5_launch_MODEL_PART.log 2>&1 &
#
# Env: MIN_FREE_MIB (default 30720) on one GPU; qwen32b-hf needs one GPU with >= 76800 MiB
# or two GPUs with >= 40960 MiB each, else 3-4 GPUs each >= 20 GB summing to >= 80 GB. TAG names the output/log (default MODEL.PART); OUT_DIR the output dir
# (default results/r5/raw); SLOTS (default 2) R5 jobs may share one GPU when memory allows.
# Lock dirs results/r5/locks/gpu<N>_<slot> (removed on exit; stale locks whose owner pid is
# gone are cleared). Relaunching resumes; a job that exits with 75 (persistent CUDA OOM on a
# shared GPU) is relaunched automatically after 120 s.
set -u
MODEL="$1"; PART="$2"; GPUS="$3"; shift 3
TAG="${TAG:-$MODEL.$PART}"
SLOTS="${SLOTS:-2}"
OUT_DIR="${OUT_DIR:-results/r5/raw}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/r5/locks results/r5/raw logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
if [ "$MODEL" = "qwen3vl8b" ]; then export PYTHONPATH="$ROOT/.tf_new"; fi

free_of() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }

clear_stale() {
  for d in results/r5/locks/gpu*; do
    [ -d "$d" ] || continue
    pid=$(awk '{print $2}' "$d/owner" 2>/dev/null)
    if [ -n "${pid:-}" ] && ! kill -0 "$pid" 2>/dev/null; then rm -rf "$d"; fi
  done
}

claim() {  # claim a free slot on GPU $1 (none claimed there in the last 180 s, so a model
           # still loading is not counted as free memory); echoes the lock dir
  if [ -n "$(find results/r5/locks -maxdepth 1 -name "gpu$1_*" -newermt '-180 seconds' 2>/dev/null)" ]; then
    return 1
  fi
  for s in $(seq 1 "$SLOTS"); do
    if mkdir "results/r5/locks/gpu$1_$s" 2>/dev/null; then
      echo "$TAG $$" > "results/r5/locks/gpu$1_$s/owner"; echo "results/r5/locks/gpu$1_$s"; return 0
    fi
  done
  return 1
}

run() {  # run on CUDA devices $1 (comma list); remaining args = lock dirs
  local devs="$1"; shift
  echo "[$(date '+%F %T')] $TAG -> GPU $devs"
  ./.venv/bin/python scripts/r5/r5_run.py --model "$MODEL" --part "$PART" --gpu "$devs" \
    --output "$OUT_DIR/$TAG.jsonl" --log "logs/r5_$TAG.log" "${EXTRA[@]}"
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
  if [ "$MODEL" = "qwen32b-hf" ]; then
    for g in $GPUS; do
      f=$(free_of "$g")
      if [ "${f:-0}" -ge 76800 ] && L=$(claim "$g"); then run "$g" "$L"; fi
    done
    for g in $GPUS; do for h in $GPUS; do
      [ "$g" -lt "$h" ] || continue
      fg=$(free_of "$g"); fh=$(free_of "$h")
      if [ "${fg:-0}" -ge 40960 ] && [ "${fh:-0}" -ge 40960 ] && L1=$(claim "$g"); then
        if L2=$(claim "$h"); then run "$g,$h" "$L1" "$L2"; fi
        rm -rf "$L1"
      fi
    done; done
    # Fallback: 3-4 GPUs, each >= 20480 MiB free, together >= 81920 MiB (pipeline shards).
    sel=(); tot=0; locks=()
    for g in $(for x in $GPUS; do echo "$(free_of "$x") $x"; done | sort -rn | awk '$1 >= 20480 {print $2}'); do
      sel+=("$g"); tot=$((tot + $(free_of "$g")))
      [ "$tot" -ge 81920 ] && break
    done
    if [ "$tot" -ge 81920 ] && [ "${#sel[@]}" -ge 3 ]; then
      ok=1
      for g in "${sel[@]}"; do if L=$(claim "$g"); then locks+=("$L"); else ok=0; fi; done
      if [ "$ok" = 1 ]; then run "$(IFS=,; echo "${sel[*]}")" "${locks[@]}"; fi
      rm -rf "${locks[@]}"
    fi
  else
    MIN="${MIN_FREE_MIB:-30720}"
    for g in $GPUS; do
      f=$(free_of "$g")
      if [ "${f:-0}" -ge "$MIN" ] && L=$(claim "$g"); then run "$g" "$L"; fi
    done
  fi
  echo "[$(date '+%F %T')] $TAG waiting for GPU memory in [$GPUS]"
  sleep 60
done

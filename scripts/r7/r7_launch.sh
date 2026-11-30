#!/usr/bin/env bash
# R7 launcher (from scripts/r5/r5_launch.sh): wait for free GPU memory (polled every 60 s), then
# run scripts/eval_local_suite.py (unchanged; same default prompt/settings as the ChartQA table
# runs in scripts/run_review_queue.sh) on an R7 manifest.
#
#   nohup scripts/r7/r7_launch.sh MODEL SET "0 1 2 3" > logs/r7_launch_MODEL_SET.log 2>&1 &
#
# MODEL: qwen | qwen3vl8b | qwen32b-hf. SET: dry (results/r7/manifest_dry.jsonl) | full
# (results/r7/manifest.jsonl). Output results/r7/raw/pred_MODEL_SET.jsonl (resumable: done
# (question, format) pairs are skipped, [ERROR] rows retried). Lock dirs
# results/r7/locks/gpu<N>_<slot> (stale locks of dead pids cleared). After a run, if rows are still
# missing/errored, waits 120 s and relaunches (at most MAX_TRIES=5 runs). Env: MIN_FREE_MIB
# (default 30720; qwen32b-hf needs one GPU >= 76800 MiB or two GPUs >= 40960 MiB each), SLOTS
# (default 2).
set -u
MODEL="$1"; SET="$2"; GPUS="$3"; shift 3
TAG="$MODEL.$SET"
SLOTS="${SLOTS:-2}"
MAX_TRIES="${MAX_TRIES:-5}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/r7/locks results/r7/raw logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
if [ "$MODEL" = "qwen3vl8b" ]; then export PYTHONPATH="$ROOT/.tf_new"; fi
case "$SET" in
  dry) MAN=results/r7/manifest_dry.jsonl ;;
  full) MAN=results/r7/manifest.jsonl ;;
  *) echo "unknown SET $SET"; exit 2 ;;
esac
OUT="results/r7/raw/pred_${MODEL}_${SET}.jsonl"

free_of() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }

clear_stale() {
  for d in results/r7/locks/gpu*; do
    [ -d "$d" ] || continue
    pid=$(awk '{print $2}' "$d/owner" 2>/dev/null)
    if [ -n "${pid:-}" ] && ! kill -0 "$pid" 2>/dev/null; then rm -rf "$d"; fi
  done
}

claim() {  # claim a slot on GPU $1 (none claimed there in the last 180 s); echoes the lock dir
  if [ -n "$(find results/r7/locks -maxdepth 1 -name "gpu$1_*" -newermt '-180 seconds' 2>/dev/null)" ]; then
    return 1
  fi
  for s in $(seq 1 "$SLOTS"); do
    if mkdir "results/r7/locks/gpu$1_$s" 2>/dev/null; then
      echo "$TAG $$" > "results/r7/locks/gpu$1_$s/owner"; echo "results/r7/locks/gpu$1_$s"; return 0
    fi
  done
  return 1
}

missing() {  # manifest (question, format) pairs without a non-error prediction
  ./.venv/bin/python - "$MAN" "$OUT" <<'PY'
import json, sys
man = {(r["question_id"], r["viz_type"]) for r in map(json.loads, open(sys.argv[1]))}
done = set()
try:
    for line in open(sys.argv[2]):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(r.get("prediction")) != "[ERROR]":
            done.add((r["question_id"], r["viz_type"]))
except FileNotFoundError:
    pass
print(len(man - done))
PY
}

TRIES=0
run() {  # run on CUDA devices $1; remaining args = lock dirs
  local devs="$1"; shift
  TRIES=$((TRIES + 1))
  echo "[$(date '+%F %T')] $TAG -> GPU $devs (try $TRIES)"
  ./.venv/bin/python scripts/eval_local_suite.py --model "$MODEL" --manifest "$MAN" \
    --benchmark results/r7/r7_items.jsonl --suite r7_chartqa_ts --output "$OUT" \
    --log "logs/r7_$TAG.log" --gpu "$devs"
  rc=$?
  rm -rf "$@"
  n=$(missing)
  echo "[$(date '+%F %T')] $TAG exited rc=$rc, missing=$n"
  if [ "$n" = 0 ]; then exit 0; fi
  if [ "$TRIES" -ge "$MAX_TRIES" ]; then echo "giving up after $TRIES tries"; exit 1; fi
  sleep 120
}

while true; do
  clear_stale
  if [ "$MODEL" = "qwen32b-hf" ]; then
    for g in $GPUS; do
      f=$(free_of "$g")
      if [ "${f:-0}" -ge 76800 ] && L=$(claim "$g"); then run "$g" "$L"; continue 2; fi
    done
    for g in $GPUS; do for h in $GPUS; do
      [ "$g" -lt "$h" ] || continue
      fg=$(free_of "$g"); fh=$(free_of "$h")
      if [ "${fg:-0}" -ge 40960 ] && [ "${fh:-0}" -ge 40960 ] && L1=$(claim "$g"); then
        if L2=$(claim "$h"); then run "$g,$h" "$L1" "$L2"; continue 3; fi
        rm -rf "$L1"
      fi
    done; done
  else
    MIN="${MIN_FREE_MIB:-30720}"
    for g in $GPUS; do
      f=$(free_of "$g")
      if [ "${f:-0}" -ge "$MIN" ] && L=$(claim "$g"); then run "$g" "$L"; continue 2; fi
    done
  fi
  echo "[$(date '+%F %T')] $TAG waiting for GPU memory in [$GPUS]"
  sleep 60
done

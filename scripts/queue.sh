#!/usr/bin/env bash
# Trains the runs of a list one after the other; the CPU scores each finished run while the GPU trains the next one.
#   bash scripts/queue.sh <list>      lines: <name> <options of tsp.train>; lines can be appended while it runs
# Results: logs/dev.log, one line per run. Runs that are finished are skipped.
cd "$(dirname "$0")/.."
export HF_HOME=$PWD/.hf HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
n=0
while n=$((n + 1)); line=$(sed -n "${n}p" "$1"); [ -n "$line" ]; do
  read -r name options <<< "$line"
  if [ ! -f "runs/$name/model.safetensors" ]; then
    OMP_NUM_THREADS=2 .venv/bin/python -u -m tsp.train --out "runs/$name" $options > "logs/$name.log" 2>&1 ||
      { echo "$name FAILED in training: $(tail -n 1 "logs/$name.log" | cut -c1-200)" >> logs/dev.log; continue; }
  fi
  [ -f "runs/dev/$name.json" ] || (flock 9; .venv/bin/python -u scripts/dev_eval.py "runs/$name" --series data/tsb --procs 25 2>> logs/dev.err |
    grep total >> logs/dev.log || echo "$name FAILED in scoring" >> logs/dev.log) 9> /tmp/dev.lock &
done
wait
echo "queue finished $(date +%T)" >> logs/dev.log

#!/usr/bin/env bash
# Official CAFE score of a submission folder, the three tasks side by side: bash scripts/official.sh submissions/Name
# Resumable: datasets that are scored are skipped. Result: runs/official/Name/cells.npz and a comparison with the leaderboard's first.
cd "$(dirname "$0")/.."
export HF_HOME=$PWD/.hf HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=4
name=$(basename "$1")
mkdir -p "runs/official/$name" logs
date +"start %T"
for job in C:14 A:7 FE:6; do
  t=${job%:*}
  .venv/bin/python -u scripts/official.py "$1/encoder.py" --tasks "$t" --procs "${job#*:}" --out "runs/official/$name/$t" \
    > "logs/official-$name-$t.log" 2>&1 || echo "$t FAILED: $(tail -n 1 "logs/official-$name-$t.log" | cut -c1-200)" &
done
wait
date +"end %T"
.venv/bin/python scripts/official_sum.py "runs/official/$name"

#!/usr/bin/env bash
# Retrains the encoder from nothing: public and synthetic recordings, random weights.
#   bash train.sh [folder of the corpus] [seed] [steps]
# Result: runs/final-<seed>. Needs an NVIDIA GPU with 24 GB; about an hour on an A100.
set -euo pipefail
cd "$(dirname "$0")"
corpus=${1:-corpus} seed=${2:-0} steps=${3:-24000}
[ -x .venv/bin/python ] && PATH=$PWD/.venv/bin:$PATH

if [ ! -f "$corpus/built/manifest.json" ]; then
  python -m tsp.corpus get "$corpus"                    # about 9 GB, pinned revisions
  python -m tsp.corpus build "$corpus"                  # writes manifest.json with the address and sha256 of every file
fi

python -m tsp.train --out "runs/long-$seed" --base blocks --scratch --compile --steps "$steps" --seed "$seed" \
  --tokens 32768 --rate 7e-4 --sensors 1 1 1 2 3 4 6 8 12 16 32 --recorded "$corpus/built" \
  --weights contrast=1 spreading=0.2 faults=5 recall=0.5 recall_describe=0.5 recall_fresh=1

# the part of the readout that describes the last patch: 32 values per sensor instead of 64
python -m tsp.readout "runs/long-$seed" --recorded "$corpus/built" --last 32 --out "runs/final-$seed"

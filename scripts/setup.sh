#!/usr/bin/env bash
# Prepares a fresh Ubuntu machine with an NVIDIA driver: environment, CAFE and its data, external anomaly series, tests.
# Steps that are done are skipped, so it can be run again.
#
#   bash scripts/setup.sh --accept-restricted        from the project folder; logs in logs/
#
# Three datasets of CAFE have terms of their own: gas251 (research use only), UR5E (CC BY-NC 4.0) and NASA (no licence stated).
# With --accept-restricted you accept them and their files are downloaded; without it they are left out.
set -uo pipefail
[ "${1:-}" = --accept-restricted ] && RESTRICTED=--accept-restricted || RESTRICTED=
cd "$(dirname "$0")/.."
mkdir -p logs data weights external runs
export HF_HOME=$PWD/.hf UV_CACHE_DIR=$PWD/.uv-cache HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PATH=$HOME/.local/bin:$PATH
PY=.venv/bin/python

step() {                                   # step <name> <command...>: one line on the screen, the rest in logs/<name>.log
  local name=$1 start=$SECONDS; shift
  if "$@" > "logs/$name.log" 2>&1; then echo "ok      $name ($((SECONDS - start))s)"
  else echo "FAILED  $name ($((SECONDS - start))s), end of logs/$name.log:"; tail -n 8 "logs/$name.log"; return 1; fi
}
together() {                               # waits for the given process ids, fails if one failed
  local bad=0; for p in "$@"; do wait "$p" || bad=1; done; return $bad
}

get_uv() { command -v uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; }; }
get_cafe() {
  [ -d external/cafe/.git ] || git clone -q https://github.com/Forgis-Labs/CAFE.git external/cafe
  git -C external/cafe checkout -q 6804f58 && git -C external/cafe log -1 --format=%H
}
get_timestral() {                          # the original network, which tests/test_backbone.py compares ours with
  [ -d external/timestral/.git ] || git clone -q https://github.com/mistralai/timestral.git external/timestral
  git -C external/timestral checkout -q a534bdb && git -C external/timestral log -1 --format=%H
}
get_environment() {
  [ -x $PY ] || uv venv --python 3.11 .venv
  uv pip install --python $PY --torch-backend=auto -e "external/cafe[release,test]" safetensors pytest ||
    uv pip install --python $PY -e "external/cafe[release,test]" safetensors pytest
  $PY -c "import torch; assert torch.cuda.is_available(), 'torch ' + torch.__version__ + ' does not see the GPU'
print('torch', torch.__version__, torch.cuda.get_device_name(), 'bf16', torch.cuda.is_bf16_supported())"
}
get_data() { .venv/bin/cafe download --data data/cafe $RESTRICTED; }          # checks every file as well
get_weights() {                            # the smallest released model, for the tests only
  local file folder=weights/Timestral-5M
  mkdir -p $folder
  for file in config.json LICENSE model.safetensors; do
    [ -s $folder/$file ] || { curl -fsSL --retry 3 -o $folder/$file.part "https://huggingface.co/mistralai/Timestral-5M/resolve/main/$file" &&
      mv $folder/$file.part $folder/$file; } || return 1
  done
  ls -la $folder
}
get_series() {                             # TSB-AD-M, unpacked into its own folder
  [ -n "$(find data/tsb -name '*.csv' -print -quit 2>/dev/null)" ] && return 0
  mkdir -p data/tsb && curl -fsSL --retry 3 -o data/tsb.zip https://www.thedatum.org/datasets/TSB-AD-M.zip &&
    python3 -I -m zipfile -e data/tsb.zip data/tsb && rm data/tsb.zip && find data/tsb -name '*.csv' | wc -l
}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "no NVIDIA driver"; exit 1; }
echo "$(nproc) CPUs, $(free -g | awk '/Mem/ {print $2}') GB RAM, $(df -h --output=avail . | tail -1 | tr -d ' ') free disk"
step uv get_uv || exit 1
step cafe get_cafe || exit 1
step timestral get_timestral || exit 1
step weights get_weights & W=$!
step series get_series & S=$!
step environment get_environment || exit 1
step data get_data & D=$!
together $W $S $D || echo "some downloads failed: run this script again"

export CAFE_DATA=$PWD/data/cafe OMP_NUM_THREADS=4
step test-model $PY -m pytest -q tests/test_backbone.py tests/test_model.py tests/test_readout.py tests/test_submission.py & A=$!
step test-training $PY -m pytest -q tests/test_training.py & B=$!
step test-data $PY -m pytest -q tests/test_recorded.py tests/test_dev.py & C=$!
step test-cafe $PY -m pytest -q external/cafe/tests & E=$!
together $A $B $C $E && echo "READY" || { echo "tests failed"; exit 1; }

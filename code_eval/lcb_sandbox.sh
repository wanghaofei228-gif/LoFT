#!/bin/bash
set -euo pipefail
out="$(realpath "$1")"
cd "$(dirname "$0")"
ev="${EVAL_ENV:?Set EVAL_ENV}"
src="${LCB_REPO:?Set LCB_REPO}"
mkdir "$out/lcb"
env -i PATH=/usr/bin:/bin /usr/bin/bwrap --unshare-all --die-with-parent --new-session \
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$ev" "$ev" --ro-bind "$PWD/lcb_score.py" /score.py --ro-bind "$src/lcb_runner" /lcb/lcb_runner \
  --ro-bind "$out/generation" /input --ro-bind "$PWD/prompts/protocol.json" /protocol.json \
  --ro-bind "${LCB_DATA:?Set LCB_DATA}" /data --bind "$out/lcb" /results \
  --setenv HOME /tmp --setenv PATH "$ev/bin:/usr/bin" --setenv LCB_SANDBOX 1 --setenv HF_HUB_OFFLINE 1 \
  --setenv HF_DATASETS_OFFLINE 1 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
  --chdir /lcb "$ev/bin/python" -B -u /score.py "${@:2}"

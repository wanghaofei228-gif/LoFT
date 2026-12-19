#!/usr/bin/env bash
set -euo pipefail
OUT="$(realpath "$1")"
cd "$(dirname "$0")"
ROOT="$PWD"
ENV_DIR="${EVAL_ENV:?Set EVAL_ENV}"
mkdir -p "$OUT/score" "$OUT/cache"
cp "$HOME"/.cache/evalplus/{HumanEvalPlus-v0.1.10,MbppPlus-v0.2.0}.jsonl "$OUT/cache/"
args=(--unshare-all --die-with-parent --new-session
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp
  --ro-bind "$ENV_DIR" "$ENV_DIR" --ro-bind "$ROOT/score.py" /score.py
  --ro-bind "$OUT/generation" /input --ro-bind "$ROOT/prompts/protocol.json" /protocol.json
  --bind "$OUT/score" /results --ro-bind "$OUT/cache" /cache
  --setenv XDG_CACHE_HOME /tmp/cache --setenv HOME /tmp --setenv PATH "$ENV_DIR/bin:/usr/bin"
  --setenv HF_HUB_OFFLINE 1 --setenv HF_DATASETS_OFFLINE 1 --setenv OMP_NUM_THREADS 1
  --setenv PYTHONDONTWRITEBYTECODE 1 --chdir /results)
if [[ -f "$OUT/score.log" ]]; then
  mv "$OUT/score.log" "$OUT/score.previous.$(date +%Y%m%d_%H%M%S_%N).log"
fi
env -i PATH=/usr/bin:/bin /usr/bin/bwrap "${args[@]}" /usr/bin/bash -e -c 'mkdir -p /tmp/cache/evalplus; cp /cache/*.jsonl /tmp/cache/evalplus/; exec "$@"' _ "$ENV_DIR/bin/python" -B -u /score.py /input /results > "$OUT/score.log" 2>&1

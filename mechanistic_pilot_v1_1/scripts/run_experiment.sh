#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "${MECHANISTIC_FORMAL_RUN:-}" != "1" ]]; then
  echo "拒绝启动。正式模型推理需要用户明确指令，并设置 MECHANISTIC_FORMAL_RUN=1。" >&2
  exit 2
fi
export OMP_NUM_THREADS=4
export PYTHONPATH="mechanistic_pilot_v1_1/src:src${PYTHONPATH:+:$PYTHONPATH}"
python mechanistic_pilot_v1_1/src/formal_run.py --model "${1:-all}"

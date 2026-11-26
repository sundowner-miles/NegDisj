#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="mechanistic_pilot_v1_1/src:src"
python -m pytest mechanistic_pilot_v1_1/tests/test_tokenizer_alignment.py -q
echo "4B/9B alignment is in mechanistic_pilot_v1_1/data/tokenizer_alignment.jsonl"
echo "27B tokenizer was not loaded: its vocabulary is inside the GGUF."

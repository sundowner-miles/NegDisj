#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="mechanistic_pilot_v1_1/src:src"
python -m pytest mechanistic_pilot_v1_1/tests/test_data_integrity.py mechanistic_pilot_v1_1/tests/test_pair_alignment.py mechanistic_pilot_v1_1/tests/test_semantic_spans.py -q

"""Run Qwen3.5-9B accuracy on fact-first prop disjunction with v3.3-prop.

The shared eval module defaults to v3.2 paths; this entrypoint overrides them
to the files bundled in this package (or the original repo if present).
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
REPO = PKG.parent
SHARED = PKG / "shared_src"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from negpilot.evalkit import negdisj_fact_first_8case_prop_eval as ev


def main() -> int:
    ev.PROMPT_PATH = PKG / "02_accuracy/prompt/logical_reasoning_v3_prop_v33.txt"
    if not ev.PROMPT_PATH.exists():
        ev.PROMPT_PATH = REPO / "src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt"
    ev.DATA = PKG / "01_data/dataset/formal_families300.jsonl"
    if not ev.DATA.exists():
        ev.DATA = REPO / "data/negdisj/fact_first_8case_prop/formal_families300.jsonl"
    ev.OUTPUT_ROOT = PKG / "02_accuracy/results"
    ev.REPORT_DIR = PKG / "02_accuracy/figures"
    ev.PROMPT_VERSION = "v3.3-prop"
    # Restrict to the transformers Qwen path used for the archived 9B run.
    return ev.main(["--model", "qwen35-9b", "--surface", "formal"])


if __name__ == "__main__":
    raise SystemExit(main())

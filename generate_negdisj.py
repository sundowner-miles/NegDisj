"""Run the negated-disjunction generator from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from negpilot.negdisj.generate_dataset import main

if __name__ == "__main__":
    raise SystemExit(main())

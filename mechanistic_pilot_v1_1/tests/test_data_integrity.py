"""Read the frozen formal file and check family membership."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO / "src"))

from sample_selection import eligible_ids, group_families, read_jsonl, select_families


def test_formal_file_reads_and_every_family_has_both_cases():
    rows = read_jsonl(REPO / "data/negdisj/formal_families300.jsonl")
    assert len(rows) == 1200
    grouped = group_families(rows)
    accepted, rejected = eligible_ids(grouped)
    assert len(grouped) == 300
    assert len(accepted) == 300
    assert rejected == {}
    assert select_families(accepted, 50, 20261122) == select_families(accepted, 50, 20261122)

"""One real A/B pair, checked with Z3. The source file is not edited."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO / "src"))

from logical_validation import validate_ablation, validate_row
from sample_selection import group_families, read_jsonl, structure_ok


def test_f000000_is_a_minimal_pair_and_z3_agrees():
    grouped = group_families(read_jsonl(REPO / "data/negdisj/formal_families300.jsonl"))
    family = grouped["f000000"]
    ok, reasons = structure_ok(family)
    assert ok, reasons
    assert validate_row(family["A"])["z3_label"] == "TRUE"
    checked = validate_row(family["B"])
    assert checked["z3_label"] == "UNKNOWN"
    assert checked["query_model_true"] and checked["query_model_false"]
    expected = {"A": {"left.not": "UNKNOWN"}, "B": {"not": "TRUE", "left.not": "TRUE"}}
    for case, members in expected.items():
        for occurrence in family[case]["negation_occurrences"]:
            result = validate_ablation(family[case], occurrence, members[occurrence["ast_path"]])
            assert result["matches"]

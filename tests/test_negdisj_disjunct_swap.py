"""Swapped-disjunct control keeps rule-first order and reverses OR sides."""

from __future__ import annotations

import json
from pathlib import Path

from negpilot.negdisj.disjunct_swap import check_row, reorder_row

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "negdisj" / "rule_first" / "formal_families300.jsonl"


def _family(family_id: str = "f000000") -> dict[str, dict]:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    return {row["case_type"]: reorder_row(row) for row in rows if row["family_id"] == family_id}


def test_disjuncts_swap_and_labels_stay():
    family = _family()
    assert family["A"]["knowledge_base"] == ["X(q) ∨ ¬Q(q)", "Q(q)"]
    assert family["B"]["knowledge_base"] == ["X(q) ∨ ¬Q(q)", "¬Q(q)"]
    assert family["C"]["knowledge_base"] == ["¬X(q) ∨ Q(q)", "Q(q)"]
    assert family["D"]["knowledge_base"] == ["¬X(q) ∨ Q(q)", "¬Q(q)"]
    assert [family[case]["label"] for case in "ABCD"] == ["TRUE", "UNKNOWN", "UNKNOWN", "FALSE"]
    assert family["A"]["knowledge_base"][0] == family["B"]["knowledge_base"][0]
    assert family["C"]["knowledge_base"][0] == family["D"]["knowledge_base"][0]
    assert family["A"]["negation_occurrences"][0]["ast_path"] == "right.not"
    assert family["C"]["negation_occurrences"][0]["ast_path"] == "left.not"
    rule = next(item for item in family["B"]["negation_occurrences"] if item["statement_id"] == "kb-0")
    fact = next(item for item in family["B"]["negation_occurrences"] if item["statement_id"] == "kb-1")
    assert rule["ast_path"] == "right.not"
    assert fact["ast_path"] == "not"
    for row in family.values():
        assert check_row(row) == row["label"]

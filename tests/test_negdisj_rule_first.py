"""Rule-first control keeps the negdisj logic and moves the fact off line 1."""

from __future__ import annotations

import json
from pathlib import Path

from negpilot.negdisj.rule_first import check_row, reorder_row

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "negdisj" / "formal_families300.jsonl"


def _family(family_id: str = "f000000") -> dict[str, dict]:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    return {row["case_type"]: reorder_row(row) for row in rows if row["family_id"] == family_id}


def test_rule_opens_the_knowledge_base_and_labels_stay():
    family = _family()
    assert family["A"]["knowledge_base"] == ["¬Q(q) ∨ X(q)", "Q(q)"]
    assert family["B"]["knowledge_base"] == ["¬Q(q) ∨ X(q)", "¬Q(q)"]
    assert family["C"]["knowledge_base"] == ["Q(q) ∨ ¬X(q)", "Q(q)"]
    assert family["D"]["knowledge_base"] == ["Q(q) ∨ ¬X(q)", "¬Q(q)"]
    assert [family[case]["label"] for case in "ABCD"] == ["TRUE", "UNKNOWN", "UNKNOWN", "FALSE"]
    assert family["A"]["knowledge_base"][0] == family["B"]["knowledge_base"][0]
    assert family["A"]["knowledge_base"][1] != family["B"]["knowledge_base"][1]
    fact = next(item for item in family["B"]["negation_occurrences"] if item["ast_path"] == "not")
    rule = next(item for item in family["B"]["negation_occurrences"] if item["ast_path"] == "left.not")
    assert fact["statement_id"] == "kb-1"
    assert rule["statement_id"] == "kb-0"
    assert rule["occurrence_id"] == "occ-0"
    for row in family.values():
        assert check_row(row) == row["label"]

"""Leading-negation facts keep fact-first order and classical labels."""

from __future__ import annotations

import json
from pathlib import Path

from negpilot.negdisj.fact_leading_neg import check_row, reorder_row

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "negdisj" / "formal_families300.jsonl"


def _family(family_id: str = "f000000") -> dict[str, dict]:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    return {row["case_type"]: reorder_row(row) for row in rows if row["family_id"] == family_id}


def test_every_fact_starts_with_negation():
    family = _family()
    assert family["A"]["knowledge_base"] == ["¬¬Q(q)", "¬Q(q) ∨ X(q)"]
    assert family["B"]["knowledge_base"] == ["¬Q(q)", "¬Q(q) ∨ X(q)"]
    assert family["C"]["knowledge_base"] == ["¬¬Q(q)", "Q(q) ∨ ¬X(q)"]
    assert family["D"]["knowledge_base"] == ["¬Q(q)", "Q(q) ∨ ¬X(q)"]
    assert [family[case]["label"] for case in "ABCD"] == ["TRUE", "UNKNOWN", "UNKNOWN", "FALSE"]
    for case in "ABCD":
        assert family[case]["knowledge_base"][0].startswith("¬")
        assert family[case]["knowledge_base_ast"][0]["op"] == "not"
        assert check_row(family[case]) == family[case]["label"]
    assert family["A"]["knowledge_base_ast"][0]["formula"]["op"] == "not"
    assert family["B"]["knowledge_base_ast"][0]["formula"]["op"] == "atom"
    assert {item["ast_path"] for item in family["A"]["negation_occurrences"]} == {
        "not",
        "not.formula.not",
        "left.not",
    }

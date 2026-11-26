"""Rule-first control of negdisj-abcd-v1.

The logical family is unchanged. Only the knowledge-base order changes:
the disjunction is statement 1 and the fact is statement 2. A and B therefore
open with the same rule, and the fact-polarity contrast is no longer the
first knowledge-base sentence.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from negpilot.ast import from_dict
from negpilot.semantics import classify

VERSION = "negdisj-abcd-v1-rule-first"
SOURCE_VERSION = "negdisj-abcd-v1"
STATEMENT_MAP = {"kb-0": "kb-1", "kb-1": "kb-0"}


def _remap_statement(value: str) -> str:
    if value not in STATEMENT_MAP:
        raise ValueError(f"unexpected statement id {value}")
    return STATEMENT_MAP[value]


def reorder_row(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("generator_version") != SOURCE_VERSION:
        raise ValueError(f"{row.get('sample_id')} is not {SOURCE_VERSION}")
    fact, rule = row["knowledge_base"]
    fact_ast, rule_ast = row["knowledge_base_ast"]
    if rule_ast.get("op") != "or":
        raise ValueError(f"{row['sample_id']} second statement is not the disjunction")
    occurrences = []
    id_map: dict[str, str] = {}
    ordered = sorted(row["negation_occurrences"], key=lambda item: (_remap_statement(item["statement_id"]), item["occurrence_id"]))
    for index, item in enumerate(ordered):
        new_id = f"occ-{index}"
        id_map[item["occurrence_id"]] = new_id
        occurrences.append({**item, "occurrence_id": new_id, "statement_id": _remap_statement(item["statement_id"])})
    trace = json.loads(json.dumps(row["proof_trace"]))
    trace["ablations"] = [
        {**item, "occurrence_id": id_map[item["occurrence_id"]], "statement_id": _remap_statement(item["statement_id"])}
        for item in trace.get("ablations", [])
    ]
    trace["kb_presentation"] = [rule, fact]
    out = dict(row)
    out.update(
        {
            "generator_version": VERSION,
            "template_version": VERSION,
            "control_of": SOURCE_VERSION,
            "kb_order": "rule_then_fact",
            "source_kb_order": "fact_then_rule",
            "knowledge_base": [rule, fact],
            "knowledge_base_ast": [rule_ast, fact_ast],
            "negation_occurrences": occurrences,
            "critical_negation_occurrence_ids": [id_map[item] for item in row["critical_negation_occurrence_ids"]],
            "critical_statement_ids": [_remap_statement(item) for item in row["critical_statement_ids"]],
            "proof_trace": trace,
        }
    )
    return out


def check_row(row: dict[str, Any]) -> str:
    decision = classify(
        [from_dict(item) for item in row["knowledge_base_ast"]],
        from_dict(row["query_ast"]),
        row["domain"],
        with_models=row["case_type"] in {"B", "C"},
    )
    if decision.label != row["label"]:
        raise ValueError(f"{row['sample_id']} Z3 {decision.label} != stored {row['label']}")
    return decision.label


def write_control(source: Path, target: Path) -> dict[str, Any]:
    rows = [reorder_row(json.loads(line)) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [check_row(row) for row in rows]
    families: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        families.setdefault(row["family_id"], []).append(row)
    for family_id, members in families.items():
        by_case = {item["case_type"]: item for item in members}
        if set(by_case) != set("ABCD"):
            raise ValueError(f"{family_id} is not a complete family")
        if by_case["A"]["knowledge_base"][0] != by_case["B"]["knowledge_base"][0]:
            raise ValueError(f"{family_id} A/B no longer share the opening rule")
        if by_case["C"]["knowledge_base"][0] != by_case["D"]["knowledge_base"][0]:
            raise ValueError(f"{family_id} C/D no longer share the opening rule")
        if by_case["A"]["knowledge_base"][1] == by_case["B"]["knowledge_base"][1]:
            raise ValueError(f"{family_id} fact polarity did not stay different")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "generator_version": VERSION,
        "source": str(source),
        "rows": len(rows),
        "families": len(families),
        "labels": dict(Counter(labels)),
        "cases": dict(Counter(row["case_type"] for row in rows)),
        "kb_order": "rule_then_fact",
    }
    target.with_suffix(target.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    source_dir = root / "data" / "negdisj"
    target_dir = source_dir / "rule_first"
    for name in ("symbol_families300.jsonl", "formal_families300.jsonl"):
        summary = write_control(source_dir / name, target_dir / name)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Rule-first control with the two disjuncts swapped.

Source rows are already rule-then-fact. This control keeps that order and
only reverses the disjunction: ¬W ∨ M becomes M ∨ ¬W, and W ∨ ¬M becomes
¬M ∨ W. Classical labels are unchanged because OR is commutative.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from negpilot.ast import from_dict
from negpilot.negdisj.render import render_statement
from negpilot.semantics import classify

VERSION = "negdisj-abcd-v1-rule-first-swap-disjuncts"
SOURCE_VERSION = "negdisj-abcd-v1-rule-first"


def _swap_or_ast(node: dict[str, Any]) -> dict[str, Any]:
    if node.get("op") != "or":
        raise ValueError("expected a binary disjunction")
    return {"op": "or", "left": node["right"], "right": node["left"]}


def _remap_path(path: str) -> str:
    if path == "left.not":
        return "right.not"
    if path == "right.not":
        return "left.not"
    if path.startswith("left."):
        return "right." + path[len("left.") :]
    if path.startswith("right."):
        return "left." + path[len("right.") :]
    return path


def reorder_row(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("generator_version") != SOURCE_VERSION:
        raise ValueError(f"{row.get('sample_id')} is not {SOURCE_VERSION}")
    rule_text, fact_text = row["knowledge_base"]
    rule_ast, fact_ast = row["knowledge_base_ast"]
    if rule_ast.get("op") != "or":
        raise ValueError(f"{row['sample_id']} first statement is not the disjunction")
    swapped_ast = _swap_or_ast(rule_ast)
    surface = row["surface"]
    swapped_text = render_statement(from_dict(swapped_ast), surface)
    if swapped_text == rule_text:
        raise ValueError(f"{row['sample_id']} disjunct swap left the surface unchanged")

    occurrences = []
    id_map: dict[str, str] = {}
    remapped = [
        {**item, "ast_path": _remap_path(item["ast_path"])}
        for item in row["negation_occurrences"]
    ]
    ordered = sorted(remapped, key=lambda item: (item["statement_id"], item["ast_path"], item["occurrence_id"]))
    for index, item in enumerate(ordered):
        new_id = f"occ-{index}"
        id_map[item["occurrence_id"]] = new_id
        occurrences.append({**item, "occurrence_id": new_id})

    trace = json.loads(json.dumps(row["proof_trace"]))
    trace["ablations"] = [
        {**item, "occurrence_id": id_map[item["occurrence_id"]]}
        for item in trace.get("ablations", [])
    ]
    trace["kb_presentation"] = [swapped_text, fact_text]
    trace["disjunct_order"] = "swapped"

    out = dict(row)
    out.update(
        {
            "generator_version": VERSION,
            "template_version": VERSION,
            "control_of": SOURCE_VERSION,
            "kb_order": "rule_then_fact",
            "disjunct_order": "swapped",
            "source_disjunct_order": "original",
            "knowledge_base": [swapped_text, fact_text],
            "knowledge_base_ast": [swapped_ast, fact_ast],
            "negation_occurrences": occurrences,
            "critical_negation_occurrence_ids": [id_map[item] for item in row["critical_negation_occurrence_ids"]],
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
        for case, row in by_case.items():
            rule_ast = row["knowledge_base_ast"][0]
            if rule_ast["op"] != "or":
                raise ValueError(f"{family_id}-{case} opening rule is not a disjunction")
            if case in {"A", "B"}:
                if rule_ast["left"].get("op") == "not" or rule_ast["right"].get("op") != "not":
                    raise ValueError(f"{family_id}-{case} expected M ∨ ¬W shape")
            if case in {"C", "D"}:
                if rule_ast["left"].get("op") != "not" or rule_ast["right"].get("op") == "not":
                    raise ValueError(f"{family_id}-{case} expected ¬M ∨ W shape")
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
        "disjunct_order": "swapped",
    }
    target.with_suffix(target.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    source_dir = root / "data" / "negdisj" / "rule_first"
    target_dir = root / "data" / "negdisj" / "rule_first_swap_disjuncts"
    for name in ("symbol_families300.jsonl", "formal_families300.jsonl"):
        summary = write_control(source_dir / name, target_dir / name)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

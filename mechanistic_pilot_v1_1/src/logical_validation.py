"""Re-check selected A/B formulas with Z3. Does not relabel rows."""

from __future__ import annotations

from typing import Any

from negpilot.ast import Atom, Formula, Not, Or
from negpilot.semantics import classify


def formula_from_dict(node: dict[str, Any]) -> Formula:
    op = node["op"]
    if op == "atom":
        return Atom(node["pred"], tuple(node["args"]))
    if op == "not":
        return Not(formula_from_dict(node["formula"]))
    if op == "or":
        return Or(formula_from_dict(node["left"]), formula_from_dict(node["right"]))
    raise ValueError(f"unsupported op {op}")


def flip_not(node: dict[str, Any]) -> dict[str, Any]:
    if node.get("op") != "not":
        raise ValueError("ablation target is not a negation")
    return node["formula"]


def validate_row(row: dict[str, Any]) -> dict[str, Any]:
    statements = [formula_from_dict(item) for item in row["knowledge_base_ast"]]
    query = formula_from_dict(row["query_ast"])
    decision = classify(statements, query, row["domain"], with_models=row["case_type"] == "B")
    result = {
        "sample_id": row["sample_id"],
        "z3_label": decision.label,
        "matches_stored": decision.label == row["label"],
        "kb_satisfiable": decision.kb_satisfiable,
        "query_satisfiable": decision.kb_and_query == "sat",
        "negated_query_satisfiable": decision.kb_and_not_query == "sat",
    }
    if row["case_type"] == "B":
        models = decision.models
        query_atom = f"{row['symbol_mapping']['M']}({row['symbol_mapping']['n']})"
        result["query_model_true"] = (models.get("kb_and_query") or {}).get(query_atom) is True
        result["query_model_false"] = (models.get("kb_and_not_query") or {}).get(query_atom) is False
    return result


def validate_ablation(row: dict[str, Any], occurrence: dict[str, Any], expected: str) -> dict[str, Any]:
    statements = [dict(item) if False else item for item in row["knowledge_base_ast"]]
    statements = [json_copy(item) for item in row["knowledge_base_ast"]]
    path = occurrence["ast_path"]
    index = 0 if occurrence["statement_id"] == "kb-0" else 1
    target = statements[index]
    if path == "not":
        statements[index] = flip_not(target)
    elif path == "left.not":
        target["left"] = flip_not(target["left"])
    else:
        raise ValueError(path)
    decision = classify(
        [formula_from_dict(item) for item in statements],
        formula_from_dict(row["query_ast"]),
        row["domain"],
        with_models=False,
    )
    return {
        "sample_id": row["sample_id"],
        "occurrence_id": occurrence["occurrence_id"],
        "ablated_label": decision.label,
        "expected": expected,
        "matches": decision.label == expected,
    }


def json_copy(node: dict[str, Any]) -> dict[str, Any]:
    import json

    return json.loads(json.dumps(node))

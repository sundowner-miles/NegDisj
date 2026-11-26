"""Fact-first control where every fact begins with ¬.

Positive facts W(n) become ¬¬W(n). Already-negative facts ¬W(n) stay as they
are. The rule and query are unchanged. Classical labels stay the same because
¬¬W is equivalent to W.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from negpilot.ast import Not, from_dict, to_dict
from negpilot.semantics import classify

VERSION = "negdisj-abcd-v1-fact-leading-neg"
SOURCE_VERSION = "negdisj-abcd-v1"


def _atom_text(node: dict[str, Any]) -> str:
    while node.get("op") == "not":
        node = node["formula"]
    if node.get("op") != "atom":
        raise ValueError(f"expected an atom under negation, got {node.get('op')}")
    return f"{node['pred']}({','.join(node['args'])})"


def _render_fact(ast: dict[str, Any], surface: str) -> str:
    if surface == "formal":
        if ast.get("op") == "atom":
            return f"{ast['pred']}({','.join(ast['args'])})"
        if ast.get("op") == "not" and ast["formula"].get("op") == "atom":
            inner = ast["formula"]
            return f"¬{inner['pred']}({','.join(inner['args'])})"
        if (
            ast.get("op") == "not"
            and ast["formula"].get("op") == "not"
            and ast["formula"]["formula"].get("op") == "atom"
        ):
            inner = ast["formula"]["formula"]
            return f"¬¬{inner['pred']}({','.join(inner['args'])})"
    if surface == "symbol":
        if ast.get("op") == "atom":
            return f"{ast['pred']}({','.join(ast['args'])})."
        if ast.get("op") == "not" and ast["formula"].get("op") == "atom":
            inner = ast["formula"]
            return f"Not {inner['pred']}({','.join(inner['args'])})."
        if (
            ast.get("op") == "not"
            and ast["formula"].get("op") == "not"
            and ast["formula"]["formula"].get("op") == "atom"
        ):
            inner = ast["formula"]["formula"]
            return f"Not Not {inner['pred']}({','.join(inner['args'])})."
    raise ValueError(f"cannot render fact for surface={surface}: {ast}")


def _ablate_not(ast: dict[str, Any], path: str) -> dict[str, Any]:
    """Replace the Not node at path with its immediate child."""
    if path == "not":
        if ast.get("op") != "not":
            raise ValueError("root is not a Not")
        return ast["formula"]

    def replace(current: dict[str, Any], remaining: list[str]) -> dict[str, Any]:
        if remaining == ["not"]:
            if current.get("op") != "not":
                raise ValueError("path does not point at Not")
            return current["formula"]
        head, *tail = remaining
        copied = dict(current)
        if head == "left":
            copied["left"] = replace(current["left"], tail)
            return copied
        if head == "right":
            copied["right"] = replace(current["right"], tail)
            return copied
        if head == "formula":
            copied["formula"] = replace(current["formula"], tail)
            return copied
        if head == "not":
            # Keep standing on this Not and consume the marker, then continue.
            return replace(current, tail)
        raise KeyError(head)

    return replace(ast, path.split("."))


def _collect_not_paths(node: dict[str, Any], prefix: str = "") -> list[str]:
    found: list[str] = []
    if node.get("op") == "not":
        found.append(f"{prefix}not")
        found.extend(_collect_not_paths(node["formula"], f"{prefix}not.formula."))
        return found
    if node.get("op") == "or":
        found.extend(_collect_not_paths(node["left"], f"{prefix}left."))
        found.extend(_collect_not_paths(node["right"], f"{prefix}right."))
        return found
    if node.get("op") == "atom":
        return found
    raise ValueError(f"unsupported node {node.get('op')}")


def _ensure_leading_neg_fact(fact_ast: dict[str, Any]) -> dict[str, Any]:
    if fact_ast.get("op") == "atom":
        return to_dict(Not(Not(from_dict(fact_ast))))
    if fact_ast.get("op") == "not" and fact_ast["formula"].get("op") == "atom":
        return fact_ast
    if (
        fact_ast.get("op") == "not"
        and fact_ast["formula"].get("op") == "not"
        and fact_ast["formula"]["formula"].get("op") == "atom"
    ):
        return fact_ast
    raise ValueError(f"unexpected fact shape {fact_ast}")


def _rebuild_occurrences(fact_ast: dict[str, Any], rule_ast: dict[str, Any], cue: str) -> list[dict[str, Any]]:
    rows = []
    for statement_id, ast in (("kb-0", fact_ast), ("kb-1", rule_ast)):
        for path in _collect_not_paths(ast):
            rows.append(
                {
                    "occurrence_id": "",
                    "statement_id": statement_id,
                    "ast_path": path,
                    "polarity": False,
                    "atom": _atom_text(_get_at(ast, path)),
                    "cue": cue,
                }
            )
    rows.sort(key=lambda item: (item["statement_id"], item["ast_path"]))
    for index, item in enumerate(rows):
        item["occurrence_id"] = f"occ-{index}"
    return rows


def _get_at(ast: dict[str, Any], path: str) -> dict[str, Any]:
    current = ast
    parts = path.split(".")
    i = 0
    while i < len(parts):
        part = parts[i]
        if part == "left":
            current = current["left"]
        elif part == "right":
            current = current["right"]
        elif part == "formula":
            current = current["formula"]
        elif part == "not":
            if current.get("op") != "not":
                raise KeyError(path)
            # stay on this node; atom text walks inward
        else:
            raise KeyError(path)
        i += 1
    return current


def _classify(kb_ast: list[dict[str, Any]], query_ast: dict[str, Any], domain: list[str], with_models: bool) -> Any:
    return classify(
        [from_dict(item) for item in kb_ast],
        from_dict(query_ast),
        domain,
        with_models=with_models,
    )


def reorder_row(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("generator_version") != SOURCE_VERSION:
        raise ValueError(f"{row.get('sample_id')} is not {SOURCE_VERSION}")
    fact_ast, rule_ast = row["knowledge_base_ast"]
    if rule_ast.get("op") != "or":
        raise ValueError(f"{row['sample_id']} second statement is not the disjunction")
    new_fact_ast = _ensure_leading_neg_fact(fact_ast)
    surface = row["surface"]
    new_fact_text = _render_fact(new_fact_ast, surface)
    if not new_fact_text.lstrip().startswith(("¬", "Not ")):
        raise ValueError(f"{row['sample_id']} fact does not start with negation: {new_fact_text}")
    rule_text = row["knowledge_base"][1]
    cue = "¬" if surface == "formal" else "Not"
    occurrences = _rebuild_occurrences(new_fact_ast, rule_ast, cue)

    kb_ast = [new_fact_ast, rule_ast]
    decision = _classify(kb_ast, row["query_ast"], row["domain"], with_models=row["case_type"] in {"B", "C"})
    if decision.label != row["label"]:
        raise ValueError(f"{row['sample_id']} Z3 {decision.label} != stored {row['label']}")

    ablations = []
    critical_ids = []
    critical_statements = []
    for item in occurrences:
        statement_id = item["statement_id"]
        path = item["ast_path"]
        if statement_id == "kb-0":
            ablated_kb = [_ablate_not(new_fact_ast, path), rule_ast]
        else:
            ablated_kb = [new_fact_ast, _ablate_not(rule_ast, path)]
        ablated = _classify(ablated_kb, row["query_ast"], row["domain"], with_models=False)
        critical = ablated.label != decision.label
        ablations.append(
            {
                "occurrence_id": item["occurrence_id"],
                "statement_id": statement_id,
                "original_label": decision.label,
                "ablated_label": ablated.label,
                "critical": critical,
            }
        )
        if critical:
            critical_ids.append(item["occurrence_id"])
            if statement_id not in critical_statements:
                critical_statements.append(statement_id)

    trace = json.loads(json.dumps(row["proof_trace"]))
    trace["fact"] = new_fact_text
    trace["kb_presentation"] = [new_fact_text, rule_text]
    trace["ablations"] = ablations
    trace["fact_leading_negation"] = True

    out = dict(row)
    out.update(
        {
            "generator_version": VERSION,
            "template_version": VERSION,
            "control_of": SOURCE_VERSION,
            "kb_order": "fact_then_rule",
            "fact_form": "leading_negation",
            "knowledge_base": [new_fact_text, rule_text],
            "knowledge_base_ast": kb_ast,
            "negation_count": len(occurrences),
            "negation_occurrences": occurrences,
            "negation_critical": bool(critical_ids),
            "critical_negation_occurrence_ids": critical_ids,
            "critical_statement_ids": critical_statements,
            "proof_trace": trace,
            "solver_verified": True,
            "kb_satisfiable": decision.kb_satisfiable and decision.label != "INCONSISTENT",
            "query_satisfiable": decision.kb_satisfiable and decision.kb_and_query == "sat",
            "negated_query_satisfiable": decision.kb_satisfiable and decision.kb_and_not_query == "sat",
            "entails_query": decision.label == "TRUE",
            "entails_negated_query": decision.label == "FALSE",
        }
    )
    if row["case_type"] in {"B", "C"}:
        # Keep model fields only when classify provided them.
        pass
    return out


def check_row(row: dict[str, Any]) -> str:
    decision = _classify(
        row["knowledge_base_ast"],
        row["query_ast"],
        row["domain"],
        with_models=row["case_type"] in {"B", "C"},
    )
    if decision.label != row["label"]:
        raise ValueError(f"{row['sample_id']} Z3 {decision.label} != stored {row['label']}")
    fact = row["knowledge_base"][0]
    if row["surface"] == "formal" and not fact.startswith("¬"):
        raise ValueError(f"{row['sample_id']} formal fact lacks leading ¬")
    if row["surface"] == "symbol" and not fact.startswith("Not "):
        raise ValueError(f"{row['sample_id']} symbol fact lacks leading Not")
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
        for case, row in by_case.items():
            fact_ast = row["knowledge_base_ast"][0]
            if fact_ast.get("op") != "not":
                raise ValueError(f"{family_id}-{case} fact does not begin with Not")
            if case in {"A", "C"}:
                if fact_ast["formula"].get("op") != "not":
                    raise ValueError(f"{family_id}-{case} expected double negation")
            if case in {"B", "D"}:
                if fact_ast["formula"].get("op") != "atom":
                    raise ValueError(f"{family_id}-{case} expected single negation")
        if by_case["A"]["knowledge_base"][1] != by_case["B"]["knowledge_base"][1]:
            raise ValueError(f"{family_id} A/B rules diverged")
        if by_case["C"]["knowledge_base"][1] != by_case["D"]["knowledge_base"][1]:
            raise ValueError(f"{family_id} C/D rules diverged")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "generator_version": VERSION,
        "source": str(source),
        "rows": len(rows),
        "families": len(families),
        "labels": dict(Counter(labels)),
        "cases": dict(Counter(row["case_type"] for row in rows)),
        "kb_order": "fact_then_rule",
        "fact_form": "leading_negation",
    }
    target.with_suffix(target.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    source_dir = root / "data" / "negdisj"
    target_dir = source_dir / "fact_leading_neg"
    for name in ("symbol_families300.jsonl", "formal_families300.jsonl"):
        summary = write_control(source_dir / name, target_dir / name)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

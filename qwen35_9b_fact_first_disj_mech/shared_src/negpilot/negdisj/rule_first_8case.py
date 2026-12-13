"""Rule-first eight-case families, formal surface only.

Extends each existing rule-first family with the two missing disjunctions.
The rule is statement 1 and the fact is statement 2. The query stays positive
M(n). Symbol mappings are copied from negdisj-abcd-v1-rule-first; A–D text
is unchanged. E–H are new.

| Case | Rule        | Fact | Gold    |
| A    | ¬W ∨ M      | W    | TRUE    |
| B    | ¬W ∨ M      | ¬W   | UNKNOWN |
| C    | W ∨ ¬M      | W    | UNKNOWN |
| D    | W ∨ ¬M      | ¬W   | FALSE   |
| E    | W ∨ M       | W    | UNKNOWN |
| F    | W ∨ M       | ¬W   | TRUE    |
| G    | ¬W ∨ ¬M     | W    | FALSE   |
| H    | ¬W ∨ ¬M     | ¬W   | UNKNOWN |
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from negpilot.ast import sexp
from negpilot.negdisj.instantiate import Instance
from negpilot.negdisj.logic import Literal, formula_dict, negation_count
from negpilot.negdisj.render import render_statement
from negpilot.negdisj.verifier import ablated_label, check_instance

VERSION = "negdisj-abcdefgh-v1-rule-first"
SOURCE_VERSION = "negdisj-abcd-v1-rule-first"
CASE_ORDER = tuple("ABCDEFGH")
RULE_PAIRS = (("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"))
UNKNOWN_CASES = frozenset("BCEH")
VALID_CASES = frozenset("ADFG")

# fact polarity, left polarity, right polarity. Left is W; right is M.
_SKELETON = {
    "A": (True, False, True),
    "B": (False, False, True),
    "C": (True, True, False),
    "D": (False, True, False),
    "E": (True, True, True),
    "F": (False, True, True),
    "G": (True, False, False),
    "H": (False, False, False),
}

EXPECTED_LABEL = {
    "A": "TRUE",
    "B": "UNKNOWN",
    "C": "UNKNOWN",
    "D": "FALSE",
    "E": "UNKNOWN",
    "F": "TRUE",
    "G": "FALSE",
    "H": "UNKNOWN",
}

# Removing one negation. Z3 must return these labels.
EXPECTED_ABLATION = {
    ("A", "left"): "UNKNOWN",
    ("B", "fact"): "TRUE",
    ("B", "left"): "TRUE",
    ("C", "right"): "UNKNOWN",
    ("D", "fact"): "UNKNOWN",
    ("D", "right"): "TRUE",
    ("F", "fact"): "UNKNOWN",
    ("G", "left"): "UNKNOWN",
    ("G", "right"): "TRUE",
    ("H", "fact"): "FALSE",
    ("H", "left"): "FALSE",
    ("H", "right"): "UNKNOWN",
}

_PROBE = {
    "A": "valid_positive_inference",
    "B": "invalid_denying_antecedent",
    "C": "invalid_affirming_consequent",
    "D": "valid_negative_inference",
    "E": "invalid_disjunct_satisfied",
    "F": "valid_positive_inference",
    "G": "valid_negative_inference",
    "H": "invalid_denying_antecedent",
}
_PATTERN = {
    "A": "modus_ponens",
    "B": "denying_antecedent",
    "C": "affirming_consequent",
    "D": "modus_tollens",
    "E": "affirming_one_disjunct",
    "F": "modus_ponens",
    "G": "modus_ponens",
    "H": "denying_antecedent",
}
_POSITION = {
    "A": "KB_DISJUNCTION_LEFT",
    "B": "FACT_AND_KB_DISJUNCTION_LEFT",
    "C": "KB_DISJUNCTION_RIGHT",
    "D": "FACT_AND_KB_DISJUNCTION_RIGHT",
    "E": "NONE",
    "F": "FACT",
    "G": "KB_DISJUNCTION_BOTH",
    "H": "FACT_AND_KB_DISJUNCTION_BOTH",
}
_SITE = {
    "fact": ("kb-1", "not", 2),
    "left": ("kb-0", "left.not", 0),
    "right": ("kb-0", "right.not", 1),
}


def instantiate_case(case_type: str, mapping: dict[str, str]) -> Instance:
    if set(mapping) != {"W", "M", "n"}:
        raise ValueError("mapping must define W, M, and n")
    if mapping["W"] == mapping["M"]:
        raise ValueError("W and M must be different predicates")
    fact_polarity, left_polarity, right_polarity = _SKELETON[case_type]
    return Instance(
        case_type=case_type,
        expected_label=EXPECTED_LABEL[case_type],
        fact=Literal(mapping["W"], fact_polarity),
        left=Literal(mapping["W"], left_polarity),
        right=Literal(mapping["M"], right_polarity),
        query=Literal(mapping["M"], True),
        entity=mapping["n"],
        mapping=tuple(sorted(mapping.items())),
    )


def instantiate_family(mapping: dict[str, str]) -> tuple[Instance, ...]:
    return tuple(instantiate_case(case_type, mapping) for case_type in CASE_ORDER)


def presented_formulas(instance: Instance):
    """Rule, then fact."""
    return (instance.disjunction_formula(), instance.fact_formula())


def _literal_text(polarity: bool, predicate: str, entity: str) -> str:
    atom = f"{predicate}({entity})"
    return atom if polarity else f"¬{atom}"


def _forms(instance: Instance) -> tuple[str, str]:
    antecedent = instance.mapping_dict()["W"]
    target = instance.mapping_dict()["M"]
    if instance.case_type in {"A", "B"}:
        return f"¬{antecedent} ∨ {target}", f"{antecedent} → {target}"
    if instance.case_type in {"C", "D"}:
        return f"{antecedent} ∨ ¬{target}", f"{target} → {antecedent}"
    if instance.case_type in {"E", "F"}:
        return f"{antecedent} ∨ {target}", f"¬{antecedent} → {target}"
    return f"¬{antecedent} ∨ ¬{target}", f"{antecedent} → ¬{target}"


def _ablations(instance: Instance, original: str) -> list[dict[str, Any]]:
    records = []
    for site in instance.negation_sites():
        label = ablated_label(instance, site)
        expected = EXPECTED_ABLATION[(instance.case_type, site)]
        if label != expected:
            raise ValueError(
                f"{instance.case_type} ablation {site} is {label}, expected {expected}"
            )
        statement_id, path, _order = _SITE[site]
        literal = {"fact": instance.fact, "left": instance.left, "right": instance.right}[site]
        records.append(
            {
                "site": site,
                "statement_id": statement_id,
                "ast_path": path,
                "atom": f"{literal.predicate}({instance.entity})",
                "original_label": original,
                "ablated_label": label,
                "critical": label != original,
            }
        )
    order = {site: _SITE[site][2] for site in _SITE}
    ranked = sorted(records, key=lambda item: order[item["site"]])
    for index, item in enumerate(ranked):
        item["occurrence_id"] = f"occ-{index}"
    by_site = {item["site"]: item for item in ranked}
    return [by_site[item["site"]] for item in records]


def _proof(instance: Instance, check, ablations: list[dict[str, Any]]) -> dict[str, Any]:
    antecedent = instance.mapping_dict()["W"]
    target = instance.mapping_dict()["M"]
    entity = instance.entity
    fact = _literal_text(instance.fact.polarity, antecedent, entity)
    rule = render_statement(instance.disjunction_formula(), "formal")
    trace: dict[str, Any] = {
        "fact": fact,
        "disjunction": sexp(instance.disjunction_formula()),
        "ablations": [
            {
                "occurrence_id": item["occurrence_id"],
                "statement_id": item["statement_id"],
                "original_label": item["original_label"],
                "ablated_label": item["ablated_label"],
                "critical": item["critical"],
            }
            for item in ablations
        ],
        "kb_presentation": [rule, fact],
    }
    if instance.case_type in VALID_CASES:
        eliminated = _literal_text(not instance.fact.polarity, antecedent, entity)
        conclusion = _literal_text(instance.right.polarity, target, entity)
        trace["steps"] = [
            fact,
            rule,
            f"{eliminated} is false",
            "disjunctive_syllogism",
            f"therefore {conclusion}",
        ]
    else:
        trace["steps"] = [fact, f"no valid derivation of {target}({entity}) or ¬{target}({entity})"]
        trace["countermodels"] = [check.query_model, check.negated_query_model]
    return trace


def sample_row(family_id: str, instance: Instance, seed: int) -> dict[str, Any]:
    check = check_instance(instance, with_models=instance.case_type in UNKNOWN_CASES)
    if not check.matches_template or check.label != EXPECTED_LABEL[instance.case_type]:
        raise ValueError(f"{family_id}-{instance.case_type} Z3 {check.label} != {instance.expected_label}")
    ablations = _ablations(instance, check.label)
    presented = [by_site for by_site in sorted(ablations, key=lambda item: _SITE[item["site"]][2])]
    critical = [item for item in ablations if item["critical"]]
    logical_form, conditional = _forms(instance)
    rule, fact = presented_formulas(instance)
    cue = "¬"
    return {
        "sample_id": f"{family_id}-{instance.case_type}",
        "family_id": family_id,
        "case_type": instance.case_type,
        "template_id": instance.case_type,
        "pair_id": f"{family_id}-{_rule_pair(instance.case_type)}",
        "cross_pair_id": f"{family_id}-{'pos' if instance.fact.polarity else 'neg'}",
        "generator_version": VERSION,
        "template_version": VERSION,
        "extends": SOURCE_VERSION,
        "surface": "formal",
        "seed": seed,
        "symbol_mapping": instance.mapping_dict(),
        "domain": list(instance.domain()),
        "knowledge_base": [render_statement(rule, "formal"), render_statement(fact, "formal")],
        "knowledge_base_ast": [formula_dict(rule), formula_dict(fact)],
        "query": instance.query_text("formal"),
        "query_ast": formula_dict(instance.query_formula()),
        "query_polarity": "POSITIVE",
        "logical_form": logical_form,
        "equivalent_conditional_form": conditional,
        "label": check.label,
        "expected_label": instance.expected_label,
        "inference_type": "disjunctive_syllogism" if instance.case_type in VALID_CASES else "no_valid_inference",
        "equivalent_inference_pattern": _PATTERN[instance.case_type],
        "probe_type": _PROBE[instance.case_type],
        "reasoning_depth": 1 if instance.case_type in VALID_CASES else None,
        "negation_form": "none" if instance.case_type == "E" else "negated_literal",
        "negation_position": _POSITION[instance.case_type],
        "negation_scope": [item["atom"] for item in presented],
        "negation_count": negation_count((rule, fact)),
        "negation_occurrences": [
            {
                "occurrence_id": item["occurrence_id"],
                "statement_id": item["statement_id"],
                "ast_path": item["ast_path"],
                "polarity": False,
                "atom": item["atom"],
                "cue": cue,
            }
            for item in presented
        ],
        "negation_critical": bool(critical),
        "critical_negation_occurrence_ids": [item["occurrence_id"] for item in critical],
        "critical_statement_ids": list(dict.fromkeys(item["statement_id"] for item in critical)),
        "proof_trace": _proof(instance, check, ablations),
        "solver": "z3",
        "solver_version": check.solver_version,
        "solver_verified": True,
        "kb_satisfiable": check.kb_satisfiable,
        "query_satisfiable": check.query_satisfiable,
        "negated_query_satisfiable": check.negated_query_satisfiable,
        "entails_query": check.entails_query,
        "entails_negated_query": check.entails_negated_query,
        "logical_pair_validity": True,
        "experimental_control_validity": True,
        "negation_ablation_verified": True,
        "rejection_reasons": [],
        "kb_order": "rule_then_fact",
    }


def _rule_pair(case_type: str) -> str:
    for pair in RULE_PAIRS:
        if case_type in pair:
            return "".join(pair)
    raise KeyError(case_type)


def _check_family(family_id: str, rows: list[dict[str, Any]], source: dict[str, dict[str, Any]]) -> None:
    by_case = {row["case_type"]: row for row in rows}
    if tuple(row["case_type"] for row in rows) != CASE_ORDER or set(by_case) != set(CASE_ORDER):
        raise ValueError(f"{family_id} is not an A–H family")
    mappings = {json.dumps(row["symbol_mapping"], sort_keys=True) for row in rows}
    domains = {json.dumps(row["domain"]) for row in rows}
    queries = {row["query"] for row in rows}
    if len(mappings) != 1 or len(domains) != 1 or len(queries) != 1:
        raise ValueError(f"{family_id} does not share mapping, domain, and query")
    for case_type, row in by_case.items():
        if row["label"] != EXPECTED_LABEL[case_type]:
            raise ValueError(f"{row['sample_id']} label {row['label']}")
        if " ∨ " not in row["knowledge_base"][0]:
            raise ValueError(f"{row['sample_id']} does not open with the rule")
        if row["case_type"] in UNKNOWN_CASES:
            models = row["proof_trace"].get("countermodels")
            atom = f"{row['symbol_mapping']['M']}({row['symbol_mapping']['n']})"
            if not models or models[0].get(atom) is not True or models[1].get(atom) is not False:
                raise ValueError(f"{row['sample_id']} is missing both query models")
        if case_type in "ABCD":
            prior = source[row["sample_id"]]
            for field in ("knowledge_base", "query", "label", "domain", "symbol_mapping"):
                if row[field] != prior[field]:
                    raise ValueError(f"{row['sample_id']} {field} differs from {SOURCE_VERSION}")
    for left_case, right_case in RULE_PAIRS:
        if by_case[left_case]["knowledge_base"][0] != by_case[right_case]["knowledge_base"][0]:
            raise ValueError(f"{family_id} {left_case}/{right_case} do not share the rule")
        if by_case[left_case]["knowledge_base"][1] == by_case[right_case]["knowledge_base"][1]:
            raise ValueError(f"{family_id} {left_case}/{right_case} facts are not a polarity pair")
    positive = [by_case[case]["knowledge_base"][1] for case in "ACEG"]
    negative = [by_case[case]["knowledge_base"][1] for case in "BDFH"]
    if len(set(positive)) != 1 or len(set(negative)) != 1 or positive[0] == negative[0]:
        raise ValueError(f"{family_id} fact polarity is not shared across rules")
    rules = [by_case[case]["knowledge_base"][0] for case in "ACEG"]
    if len(set(rules)) != 4:
        raise ValueError(f"{family_id} does not have four distinct rules")
    if "¬" in by_case["E"]["knowledge_base"][0] or "¬" in by_case["E"]["knowledge_base"][1]:
        raise ValueError(f"{family_id} E is not negation-free")


def load_source_families(path: Path) -> list[tuple[str, dict[str, str], int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped.setdefault(row["family_id"], []).append(row)
    families = []
    for family_id in sorted(grouped):
        members = {row["case_type"]: row for row in grouped[family_id]}
        if set(members) != set("ABCD"):
            raise ValueError(f"{family_id} source is not an A–D family")
        seed = members["A"]["seed"]
        mapping = members["A"]["symbol_mapping"]
        families.append((family_id, mapping, seed))
    return families


def build_rows(source_path: Path) -> list[dict[str, Any]]:
    source_rows = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in source_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows: list[dict[str, Any]] = []
    for family_id, mapping, seed in load_source_families(source_path):
        family_rows = [sample_row(family_id, instance, seed) for instance in instantiate_family(mapping)]
        _check_family(family_id, family_rows, source_rows)
        rows.extend(family_rows)
    if len(rows) != len(load_source_families(source_path)) * 8:
        raise ValueError("row count drifted")
    return rows


def summarize(rows: list[dict[str, Any]], source: Path) -> dict[str, Any]:
    labels = Counter(row["label"] for row in rows)
    cases = Counter(row["case_type"] for row in rows)
    return {
        "generator_version": VERSION,
        "extends": SOURCE_VERSION,
        "source": str(source),
        "surface": "formal",
        "rows": len(rows),
        "families": len({row["family_id"] for row in rows}),
        "labels": {"TRUE": labels["TRUE"], "UNKNOWN": labels["UNKNOWN"], "FALSE": labels["FALSE"]},
        "cases": {case: cases[case] for case in CASE_ORDER},
        "kb_order": "rule_then_fact",
        "query": "positive M(n)",
    }


def write_dataset(source: Path, target: Path) -> dict[str, Any]:
    rows = build_rows(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = summarize(rows, source)
    target.with_suffix(target.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    source = root / "data" / "negdisj" / "rule_first" / "formal_families300.jsonl"
    target = root / "data" / "negdisj" / "rule_first_8case" / "formal_families300.jsonl"
    print(json.dumps(write_dataset(source, target), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

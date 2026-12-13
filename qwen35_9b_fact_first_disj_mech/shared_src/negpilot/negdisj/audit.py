"""Family controls and negation-polarity ablations for A–D."""

from __future__ import annotations

from dataclasses import dataclass

from negpilot.negdisj.instantiate import Instance
from negpilot.negdisj.templates import EXPECTED_ABLATION
from negpilot.negdisj.verifier import Check, ablated_label, check_instance


@dataclass(frozen=True)
class Ablation:
    occurrence_id: str
    site: str
    statement_id: str
    ast_path: str
    atom: str
    original_label: str
    ablated_label: str
    critical: bool
    matches_expected: bool


@dataclass(frozen=True)
class FamilyAudit:
    valid: bool
    reasons: tuple[str, ...]
    checks: dict[str, Check]
    ablations: dict[str, tuple[Ablation, ...]]


_SITE = {
    "fact": ("kb-0", "not"),
    "left": ("kb-1", "left.not"),
    "right": ("kb-1", "right.not"),
}


def _atom_text(instance: Instance, site: str) -> str:
    literal = {"fact": instance.fact, "left": instance.left, "right": instance.right}[site]
    return f"{literal.predicate}({instance.entity})"


def _ablate(instance: Instance, check: Check) -> tuple[Ablation, ...]:
    found = []
    for index, site in enumerate(instance.negation_sites()):
        label = ablated_label(instance, site)
        expected = EXPECTED_ABLATION[(instance.case_type, site)]
        statement_id, path = _SITE[site]
        found.append(
            Ablation(
                occurrence_id=f"occ-{index}",
                site=site,
                statement_id=statement_id,
                ast_path=path,
                atom=_atom_text(instance, site),
                original_label=check.label,
                ablated_label=label,
                critical=label != check.label,
                matches_expected=label == expected,
            )
        )
    return tuple(found)


def _models_ok(instance: Instance, check: Check) -> bool:
    if instance.case_type not in {"B", "C"}:
        return True
    query_atom = f"{instance.query.predicate}({instance.entity})"
    true_model = check.query_model or {}
    false_model = check.negated_query_model or {}
    return bool(true_model) and bool(false_model) and true_model.get(query_atom) is True and false_model.get(query_atom) is False


def audit_family(family: tuple[Instance, ...]) -> FamilyAudit:
    reasons: list[str] = []
    by_case = {item.case_type: item for item in family}
    if set(by_case) != set("ABCD") or len(family) != 4:
        return FamilyAudit(False, ("family_shape",), {}, {})
    checks = {
        case: check_instance(item, with_models=case in {"B", "C"})
        for case, item in by_case.items()
    }
    ablations = {case: _ablate(item, checks[case]) for case, item in by_case.items()}
    for case, check in checks.items():
        if not check.matches_template or not check.kb_satisfiable:
            reasons.append(f"z3_mismatch_{case}")
        if not _models_ok(by_case[case], check):
            reasons.append(f"unknown_models_{case}")
        if any(not item.matches_expected for item in ablations[case]):
            reasons.append(f"ablation_{case}")

    queries = [item.query_formula() for item in family]
    if any(not item.query.polarity for item in family) or len(set(queries)) != 1:
        reasons.append("query")
    mappings = {item.mapping for item in family}
    domains = {item.domain() for item in family}
    if len(mappings) != 1 or len(domains) != 1:
        reasons.append("shared_symbols")

    a, b, c, d = (by_case[name] for name in "ABCD")
    if a.disjunction_formula() != b.disjunction_formula() or a.query_formula() != b.query_formula():
        reasons.append("ab_shared")
    if a.fact.polarity is not True or b.fact.polarity is not False or a.fact.predicate != b.fact.predicate:
        reasons.append("ab_fact")
    if checks["A"].label != "TRUE" or checks["B"].label != "UNKNOWN":
        reasons.append("ab_labels")

    if c.disjunction_formula() != d.disjunction_formula() or c.query_formula() != d.query_formula():
        reasons.append("cd_shared")
    if c.fact.polarity is not True or d.fact.polarity is not False or c.fact.predicate != d.fact.predicate:
        reasons.append("cd_fact")
    if checks["C"].label != "UNKNOWN" or checks["D"].label != "FALSE":
        reasons.append("cd_labels")

    if a.fact_formula() != c.fact_formula() or a.query_formula() != c.query_formula():
        reasons.append("ac_shared")
    if a.disjunction_formula() == c.disjunction_formula():
        reasons.append("ac_disjunction")
    if checks["A"].label != "TRUE" or checks["C"].label != "UNKNOWN":
        reasons.append("ac_labels")

    if b.fact_formula() != d.fact_formula() or b.query_formula() != d.query_formula():
        reasons.append("bd_shared")
    if b.disjunction_formula() == d.disjunction_formula():
        reasons.append("bd_disjunction")
    if checks["B"].label != "UNKNOWN" or checks["D"].label != "FALSE":
        reasons.append("bd_labels")

    critical = {
        "A": True,
        "B": True,
        "C": False,
        "D": True,
    }
    for case, expected in critical.items():
        observed = any(item.critical for item in ablations[case])
        if observed is not expected:
            reasons.append(f"critical_{case}")

    unique = tuple(dict.fromkeys(reasons))
    return FamilyAudit(not unique, unique, checks, ablations)

"""Z3 checks for one disjunction instance and for one polarity flip."""

from __future__ import annotations

from dataclasses import dataclass

from negpilot.semantics import classify, solver_version

from negpilot.negdisj.instantiate import Instance


@dataclass(frozen=True)
class Check:
    label: str
    matches_template: bool
    kb_satisfiable: bool
    query_satisfiable: bool
    negated_query_satisfiable: bool
    entails_query: bool
    entails_negated_query: bool
    query_model: dict[str, bool] | None
    negated_query_model: dict[str, bool] | None
    solver_version: str


def _sorted_model(assignment: dict[str, bool] | None) -> dict[str, bool] | None:
    if assignment is None:
        return None
    return {key: assignment[key] for key in sorted(assignment)}


def check_instance(instance: Instance, *, with_models: bool = False) -> Check:
    decision = classify(
        instance.knowledge_formulas(),
        instance.query_formula(),
        instance.domain(),
        with_models=with_models,
    )
    query_sat = decision.kb_satisfiable and decision.kb_and_query == "sat"
    negated_sat = decision.kb_satisfiable and decision.kb_and_not_query == "sat"
    consistent = decision.kb_satisfiable and decision.label != "INCONSISTENT"
    return Check(
        label=decision.label,
        matches_template=decision.label == instance.expected_label and consistent,
        kb_satisfiable=consistent,
        query_satisfiable=query_sat,
        negated_query_satisfiable=negated_sat,
        entails_query=consistent and not negated_sat and query_sat,
        entails_negated_query=consistent and not query_sat and negated_sat,
        query_model=_sorted_model(decision.models.get("kb_and_query")) if with_models else None,
        negated_query_model=_sorted_model(decision.models.get("kb_and_not_query")) if with_models else None,
        solver_version=solver_version(),
    )


def ablated_label(instance: Instance, site: str) -> str:
    flipped = instance.flip(site)
    decision = classify(
        flipped.knowledge_formulas(),
        flipped.query_formula(),
        flipped.domain(),
        with_models=False,
    )
    return decision.label

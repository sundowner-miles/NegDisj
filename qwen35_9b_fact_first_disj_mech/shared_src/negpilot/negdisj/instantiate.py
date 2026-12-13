"""Substitute one mapping into all four disjunction templates."""

from __future__ import annotations

from dataclasses import dataclass, replace

from negpilot.negdisj.logic import Literal, disjunction_formula, literal_formula
from negpilot.negdisj.render import render_query, render_statement
from negpilot.negdisj.templates import CASE_ORDER, EXPECTED_LABEL, skeleton


@dataclass(frozen=True)
class Instance:
    case_type: str
    expected_label: str
    fact: Literal
    left: Literal
    right: Literal
    query: Literal
    entity: str
    mapping: tuple[tuple[str, str], ...]

    def mapping_dict(self) -> dict[str, str]:
        return dict(self.mapping)

    def domain(self) -> tuple[str, ...]:
        return (self.entity,)

    def fact_formula(self):
        return literal_formula(self.fact, self.entity)

    def disjunction_formula(self):
        return disjunction_formula(self.left, self.right, self.entity)

    def knowledge_formulas(self):
        return (self.fact_formula(), self.disjunction_formula())

    def query_formula(self):
        return literal_formula(self.query, self.entity)

    def knowledge_base(self, surface: str) -> tuple[str, str]:
        fact, disjunction = self.knowledge_formulas()
        return (render_statement(fact, surface), render_statement(disjunction, surface))

    def query_text(self, surface: str) -> str:
        return render_query(self.query_formula(), surface)

    def negation_sites(self) -> tuple[str, ...]:
        sites = []
        if not self.fact.polarity:
            sites.append("fact")
        if not self.left.polarity:
            sites.append("left")
        if not self.right.polarity:
            sites.append("right")
        return tuple(sites)

    def flip(self, site: str) -> "Instance":
        if site == "fact":
            return replace(self, fact=replace(self.fact, polarity=True))
        if site == "left":
            return replace(self, left=replace(self.left, polarity=True))
        if site == "right":
            return replace(self, right=replace(self.right, polarity=True))
        raise KeyError(site)


def _rename(value: str, mapping: dict[str, str]) -> str:
    if value not in mapping:
        raise KeyError(f"placeholder {value} is not in the mapping")
    return mapping[value]


def _literal(literal: Literal, mapping: dict[str, str]) -> Literal:
    return Literal(_rename(literal.predicate, mapping), literal.polarity)


def instantiate(case_type: str, mapping: dict[str, str]) -> Instance:
    if set(mapping) != {"W", "M", "n"}:
        raise ValueError("mapping must define W, M, and n")
    if mapping["W"] == mapping["M"]:
        raise ValueError("W and M must be different predicates")
    fact, left, right, query = skeleton(case_type)
    return Instance(
        case_type=case_type,
        expected_label=EXPECTED_LABEL[case_type],
        fact=_literal(fact, mapping),
        left=_literal(left, mapping),
        right=_literal(right, mapping),
        query=_literal(query, mapping),
        entity=mapping["n"],
        mapping=tuple(sorted(mapping.items())),
    )


def instantiate_family(mapping: dict[str, str]) -> tuple[Instance, ...]:
    return tuple(instantiate(case_type, mapping) for case_type in CASE_ORDER)

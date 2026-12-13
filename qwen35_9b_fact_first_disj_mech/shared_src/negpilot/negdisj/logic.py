"""Ground facts, binary disjunctions, and positive queries.

Placeholders before substitution are the predicate names W and M and the
individual n. Substitution replaces those names on these objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from negpilot.ast import Atom, Formula, Not, Or, count_nots, to_dict


@dataclass(frozen=True)
class Literal:
    predicate: str
    polarity: bool


def literal_formula(literal: Literal, entity: str) -> Formula:
    atom: Formula = Atom(literal.predicate, (entity,))
    if literal.polarity:
        return atom
    return Not(atom)


def disjunction_formula(left: Literal, right: Literal, entity: str) -> Formula:
    return Or(literal_formula(left, entity), literal_formula(right, entity))


def formula_dict(formula: Formula) -> dict:
    return to_dict(formula)


def negation_count(formulas: tuple[Formula, ...]) -> int:
    return sum(count_nots(item) for item in formulas)

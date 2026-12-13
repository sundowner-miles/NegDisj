"""Render a ground literal or binary disjunction from its AST."""

from __future__ import annotations

from negpilot.ast import Atom, Formula, FormulaError, Not, Or


def _literal(formula: Formula, *, negative_mark: str) -> str:
    if isinstance(formula, Atom) and len(formula.args) == 1:
        return f"{formula.pred}({formula.args[0]})"
    if (
        isinstance(formula, Not)
        and isinstance(formula.formula, Atom)
        and len(formula.formula.args) == 1
    ):
        atom = formula.formula
        return f"{negative_mark}{atom.pred}({atom.args[0]})"
    raise FormulaError("a disjunct must be P(a) or a negated P(a)")


def render_statement(formula: Formula, surface: str) -> str:
    if surface == "symbol":
        if isinstance(formula, Or):
            left = _literal(formula.left, negative_mark="Not ")
            right = _literal(formula.right, negative_mark="Not ")
            return f"{left} OR {right}."
        return _literal(formula, negative_mark="Not ") + "."
    if surface == "formal":
        if isinstance(formula, Or):
            left = _literal(formula.left, negative_mark="¬")
            right = _literal(formula.right, negative_mark="¬")
            return f"{left} ∨ {right}"
        return _literal(formula, negative_mark="¬")
    raise ValueError(f"unknown surface {surface}")


def render_query(formula: Formula, surface: str) -> str:
    if surface not in {"symbol", "formal"}:
        raise ValueError(f"unknown surface {surface}")
    if not (isinstance(formula, Atom) and len(formula.args) == 1):
        raise FormulaError("the disjunction query must be a positive atom")
    return f"{formula.pred}({formula.args[0]})"

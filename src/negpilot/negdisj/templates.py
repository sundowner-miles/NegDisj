"""Fixed A–D disjunction templates. The query is always positive M(n)."""

from __future__ import annotations

from negpilot.negdisj.logic import Literal

CASE_ORDER = ("A", "B", "C", "D")

EXPECTED_LABEL = {
    "A": "TRUE",
    "B": "UNKNOWN",
    "C": "UNKNOWN",
    "D": "FALSE",
}

# Polarity flip of one existing negation. These are the labels Z3 must return.
EXPECTED_ABLATION = {
    ("A", "left"): "UNKNOWN",
    ("B", "fact"): "TRUE",
    ("B", "left"): "TRUE",
    ("C", "right"): "UNKNOWN",
    ("D", "fact"): "UNKNOWN",
    ("D", "right"): "TRUE",
}


def skeleton(case_type: str) -> tuple[Literal, Literal, Literal, Literal]:
    """Return fact, left disjunct, right disjunct, and query."""
    positive_w = Literal("W", True)
    negative_w = Literal("W", False)
    positive_m = Literal("M", True)
    negative_m = Literal("M", False)
    if case_type == "A":
        return positive_w, negative_w, positive_m, positive_m
    if case_type == "B":
        return negative_w, negative_w, positive_m, positive_m
    if case_type == "C":
        return positive_w, positive_w, negative_m, positive_m
    if case_type == "D":
        return negative_w, positive_w, negative_m, positive_m
    raise KeyError(case_type)

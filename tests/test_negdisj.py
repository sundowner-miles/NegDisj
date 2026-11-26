"""Checks for the four negated-disjunction templates."""

from __future__ import annotations

import random

from negpilot.negdisj.audit import audit_family
from negpilot.negdisj.export import global_audit, rows_for
from negpilot.negdisj.generator import generate_families
from negpilot.negdisj.instantiate import instantiate, instantiate_family

MAPPING = {"W": "W", "M": "M", "n": "n"}


def test_symbol_and_formal_text_for_the_four_cases():
    expected = {
        "A": (("W(n).", "Not W(n) OR M(n)."), ("W(n)", "¬W(n) ∨ M(n)"), "TRUE"),
        "B": (("Not W(n).", "Not W(n) OR M(n)."), ("¬W(n)", "¬W(n) ∨ M(n)"), "UNKNOWN"),
        "C": (("W(n).", "W(n) OR Not M(n)."), ("W(n)", "W(n) ∨ ¬M(n)"), "UNKNOWN"),
        "D": (("Not W(n).", "W(n) OR Not M(n)."), ("¬W(n)", "W(n) ∨ ¬M(n)"), "FALSE"),
    }
    family = instantiate_family(MAPPING)
    audit = audit_family(family)
    assert audit.valid, audit.reasons
    for item in family:
        symbol, formal, label = expected[item.case_type]
        assert item.knowledge_base("symbol") == symbol
        assert item.knowledge_base("formal") == formal
        assert item.query_text("symbol") == item.query_text("formal") == "M(n)"
        assert audit.checks[item.case_type].label == label


def test_pair_controls_and_ablation_polarity():
    audit = audit_family(instantiate_family(MAPPING))
    assert audit.checks["A"].entails_query and not audit.checks["A"].entails_negated_query
    assert not audit.checks["B"].entails_query and not audit.checks["B"].entails_negated_query
    assert not audit.checks["C"].entails_query and not audit.checks["C"].entails_negated_query
    assert audit.checks["D"].entails_negated_query and not audit.checks["D"].entails_query
    assert audit.ablations["C"][0].ablated_label == "UNKNOWN"
    assert audit.ablations["C"][0].critical is False
    assert audit.ablations["A"][0].ablated_label == "UNKNOWN"
    assert audit.ablations["D"][0].ablated_label == "UNKNOWN"
    assert audit.ablations["D"][1].ablated_label == "TRUE"
    b_models = audit.checks["B"]
    assert b_models.query_model["M(n)"] is True
    assert b_models.negated_query_model["M(n)"] is False


def test_substitution_does_not_change_operators():
    item = instantiate("A", {"W": "V", "M": "G", "n": "k"})
    assert item.knowledge_base("symbol") == ("V(k).", "Not V(k) OR G(k).")
    assert item.knowledge_base("formal") == ("V(k)", "¬V(k) ∨ G(k)")
    assert item.fact.polarity is True
    assert item.left.polarity is False
    assert item.right.polarity is True
    assert item.query.polarity is True


def test_same_seed_matches_and_duplicate_mapping_is_replaced():
    first = generate_families(3, 20261119)
    second = generate_families(3, 20261119)
    assert [item.instances[0].mapping for item in first.accepted] == [
        item.instances[0].mapping for item in second.accepted
    ]
    mappings = [
        {"W": "V", "M": "G", "n": "k"},
        {"W": "V", "M": "G", "n": "k"},
        {"W": "R", "M": "K", "n": "c"},
    ]

    def source(_rng: random.Random) -> dict[str, str]:
        return mappings.pop(0)

    generated = generate_families(2, 1, mapping_fn=source)
    assert len(generated.accepted) == 2
    assert generated.rejected[0]["reasons"] == ["duplicate_surface"]
    symbol = rows_for(generated, "symbol", 1)
    formal = rows_for(generated, "formal", 1)
    global_audit(symbol, formal, 2)
    assert symbol[0]["symbol_mapping"] == formal[0]["symbol_mapping"]
    assert symbol[0]["label"] == formal[0]["label"]
    assert symbol[0]["knowledge_base"] != formal[0]["knowledge_base"]

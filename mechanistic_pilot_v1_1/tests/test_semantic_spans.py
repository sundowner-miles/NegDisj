"""Negation occurrences, AST paths, and separate individual spans."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO / "src"))

from sample_selection import group_families, read_jsonl
from semantic_span_extractor import extract_spans


def test_b_keeps_two_negations_and_three_individual_spans():
    family = group_families(read_jsonl(REPO / "data/negdisj/formal_families300.jsonl"))["f000000"]
    extracted = extract_spans(family["B"])
    by_id = {span["span_id"]: span for span in extracted["spans"]}
    assert by_id["fact_negation"]["ast_path"] == "not"
    assert by_id["rule_left_negation"]["ast_path"] == "left.not"
    assert by_id["fact_negation"]["char_start"] != by_id["rule_left_negation"]["char_start"]
    individuals = [span for span in extracted["spans"] if span["semantic_role"] == "individual"]
    assert len(individuals) == 4
    assert len({span["char_start"] for span in individuals}) == 4
    links = {(link["source"], link["target"], link["entity_id"]) for link in extracted["entity_links"]}
    entity = family["B"]["symbol_mapping"]["n"]
    assert ("fact_individual", "rule_left_individual", entity) in links
    assert ("rule_right_individual", "query_individual", entity) in links

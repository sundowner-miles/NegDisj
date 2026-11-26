"""Paired residual arithmetic on dummy vectors."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from individual_binding import binding_table
from residual_extractor import paired_difference
from statistical_analysis import family_bootstrap


def test_paired_difference_and_binding_use_semantic_vectors():
    hidden_a = torch.tensor([1.0, 0.0])
    hidden_b = torch.tensor([0.0, 1.0])
    diff = paired_difference(hidden_b, hidden_a)
    assert abs(diff["l2_distance"] - 2**0.5) < 1e-5
    assert diff["cosine_distance"] == 1.0
    table = binding_table(
        {
            "fact_individual": hidden_a,
            "rule_left_individual": hidden_a,
            "rule_right_individual": hidden_b,
            "query_individual": hidden_a,
        }
    )
    by_source = {row["source"]: row["cosine_similarity"] for row in table}
    assert by_source["fact_individual"] == 1.0
    assert by_source["rule_right_individual"] == 0.0


def test_bootstrap_resamples_families_not_rows():
    summary = family_bootstrap([1.0, 3.0], ["f0", "f0"], seed=1, replicates=20)
    assert summary["n_families"] == 1
    assert summary["n_rows"] == 2
    assert summary["mean"] == 2.0

"""Span aggregation and correct/incorrect B labels. Weights are synthetic."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attention_extractor import mean_query_mass, span_mass
from b_outcome import split_b
from statistical_analysis import classify_b


def test_span_mass_sums_the_key_interval():
    weights = torch.tensor([[0.2, 0.3, 0.5], [0.0, 1.0, 0.0]])
    assert abs(span_mass(weights, 0, 1, 3) - 0.8) < 1e-6
    assert abs(mean_query_mass(weights, [0, 1], 0, 1) - 0.1) < 1e-6


def test_b_predictions_stay_inside_one_model():
    assert classify_b("UNKNOWN") == "correct"
    assert classify_b("TRUE") == "incorrect"
    assert classify_b("FALSE") == "incorrect"
    assert classify_b("maybe") == "invalid"
    groups = split_b(
        [
            {"case_type": "B", "predicted_label": "UNKNOWN", "family_id": "f"},
            {"case_type": "B", "predicted_label": "TRUE", "family_id": "g"},
            {"case_type": "A", "predicted_label": "TRUE", "family_id": "f"},
        ]
    )
    assert len(groups["correct"]) == 1
    assert len(groups["incorrect"]) == 1

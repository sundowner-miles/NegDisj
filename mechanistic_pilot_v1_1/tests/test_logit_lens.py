"""Three-way label margins on hand-written logits."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generation_runner import run_generation
from logit_lens import three_way
from model_adapter import PreparationOnlyError, load_weights


def test_margins_and_three_way_probabilities():
    scores = three_way(2.0, 0.0, 1.0)
    assert scores["margin_true_unknown"] == 1.0
    assert scores["margin_true_false"] == 2.0
    assert scores["margin_unknown_false"] == 1.0
    assert abs(scores["p_true"] + scores["p_false"] + scores["p_unknown"] - 1) < 1e-9
    assert scores["p_true"] > scores["p_unknown"] > scores["p_false"]


def test_weight_loading_and_generation_are_refused():
    for call in (load_weights, run_generation):
        try:
            call()
        except PreparationOnlyError:
            continue
        raise AssertionError(f"{call.__name__} did not refuse")

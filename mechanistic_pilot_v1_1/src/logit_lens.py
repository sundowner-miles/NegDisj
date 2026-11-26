"""Logit-lens arithmetic. Callers supply already-read logits; this module does not load a model."""

from __future__ import annotations

import math
from typing import Sequence


def three_way(logit_true: float, logit_false: float, logit_unknown: float) -> dict[str, float]:
    raw = (logit_true, logit_false, logit_unknown)
    peak = max(raw)
    weights = [math.exp(value - peak) for value in raw]
    total = sum(weights)
    probs = [value / total for value in weights]
    return {
        "logit_true": logit_true,
        "logit_false": logit_false,
        "logit_unknown": logit_unknown,
        "p_true": probs[0],
        "p_false": probs[1],
        "p_unknown": probs[2],
        "margin_true_unknown": logit_true - logit_unknown,
        "margin_true_false": logit_true - logit_false,
        "margin_unknown_false": logit_unknown - logit_false,
    }


def project_hidden(hidden, norm_weight, lm_weight, norm_eps: float = 1e-6):
    """RMSNorm then unembedding. Shapes are (hidden,) and (vocab, hidden)."""
    import torch

    variance = hidden.float().pow(2).mean()
    scaled = hidden.float() * torch.rsqrt(variance + norm_eps)
    if norm_weight is not None:
        scaled = scaled * norm_weight.float()
    return lm_weight.float() @ scaled


def sequence_note(token_counts: Sequence[int]) -> str:
    if any(count != 1 for count in token_counts):
        return (
            "At least one label is more than one token in this context. "
            "First-token logits are not the probability of the full label. "
            "A formal run must score the full candidate string with teacher-forced continuation."
        )
    return "All three labels are one token in the checked contexts. Three-way softmax is over those token logits only, not the full vocabulary."

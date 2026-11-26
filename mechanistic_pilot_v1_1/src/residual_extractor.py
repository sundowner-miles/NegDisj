"""Paired residual comparisons. Vectors must already be aligned by semantic role."""

from __future__ import annotations

import torch


def l2_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(left.float() - right.float()))


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(left.float()) * torch.linalg.vector_norm(right.float())
    if float(denom) == 0:
        return float("nan")
    return float(torch.dot(left.float(), right.float()) / denom)


def paired_difference(hidden_b: torch.Tensor, hidden_a: torch.Tensor) -> dict[str, float]:
    if hidden_b.shape != hidden_a.shape:
        raise ValueError("A/B vectors differ in shape; align by semantic span before subtracting")
    delta = hidden_b.float() - hidden_a.float()
    base = torch.linalg.vector_norm(hidden_a.float())
    return {
        "l2_distance": float(torch.linalg.vector_norm(delta)),
        "cosine_distance": 1.0 - cosine_similarity(hidden_a, hidden_b),
        "normalized_difference": float(torch.linalg.vector_norm(delta) / base) if float(base) else float("nan"),
    }


def hidden_norm(hidden: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(hidden.float()))

"""Span-level attention mass. Weights are an input; this module does not run a model."""

from __future__ import annotations

import torch

DIRECTIONS = (
    ("fact", "rule"),
    ("rule", "query"),
    ("query", "rule"),
    ("query", "fact"),
    ("final", "fact"),
    ("final", "rule"),
    ("final", "query"),
)


def span_mass(weights: torch.Tensor, query_index: int, key_start: int, key_end: int) -> float:
    """Sum attention from one query token onto a key span. weights is (query, key)."""
    if key_end < key_start:
        raise ValueError("empty key span")
    return float(weights[query_index, key_start:key_end].sum())


def mean_query_mass(weights: torch.Tensor, query_indexes: list[int], key_start: int, key_end: int) -> float:
    if not query_indexes:
        raise ValueError("query span is empty")
    masses = [span_mass(weights, index, key_start, key_end) for index in query_indexes]
    return sum(masses) / len(masses)

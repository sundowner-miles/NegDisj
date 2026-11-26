"""Cosine similarity between separately stored individual spans."""

from __future__ import annotations

import torch

from residual_extractor import cosine_similarity


def binding_pair(source: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    return {"cosine_similarity": cosine_similarity(source, target)}


def binding_table(vectors: dict[str, torch.Tensor]) -> list[dict[str, float | str]]:
    pairs = (
        ("fact_individual", "rule_left_individual"),
        ("rule_right_individual", "query_individual"),
    )
    rows = []
    for source, target in pairs:
        if source not in vectors or target not in vectors:
            continue
        rows.append({"source": source, "target": target, **binding_pair(vectors[source], vectors[target])})
    return rows

"""Compare correct and incorrect B rows after a formal run. No fabricated outputs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from statistical_analysis import classify_b, family_bootstrap


def split_b(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("case_type") != "B":
            continue
        grouped[classify_b(row.get("predicted_label"))].append(row)
    return grouped


def margin_summary(rows: list[dict[str, Any]], seed: int = 20261122) -> dict[str, Any] | None:
    if not rows:
        return None
    return family_bootstrap(
        [float(row["margin_true_unknown"]) for row in rows],
        [row["family_id"] for row in rows],
        seed=seed,
    )

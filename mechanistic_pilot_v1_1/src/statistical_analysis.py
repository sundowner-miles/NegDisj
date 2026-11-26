"""Family-level bootstrap. The resample unit is the family, not the row."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Sequence


def classify_b(prediction: str | None) -> str:
    if prediction == "UNKNOWN":
        return "correct"
    if prediction in {"TRUE", "FALSE"}:
        return "incorrect"
    return "invalid"


def family_bootstrap(
    values: Sequence[float],
    family_ids: Sequence[str],
    *,
    seed: int = 20261122,
    replicates: int = 1000,
) -> dict[str, float | int]:
    if len(values) != len(family_ids) or not values:
        raise ValueError("values and family ids must be the same non-empty length")
    grouped: dict[str, list[float]] = defaultdict(list)
    for family_id, value in zip(family_ids, values, strict=True):
        grouped[family_id].append(value)
    keys = sorted(grouped)
    point = sum(values) / len(values)
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        chosen = [rng.choice(keys) for _ in keys]
        pooled = [item for key in chosen for item in grouped[key]]
        draws.append(sum(pooled) / len(pooled))
    draws.sort()
    return {
        "n_rows": len(values),
        "n_families": len(keys),
        "mean": point,
        "ci95_low": draws[int(0.025 * (replicates - 1))],
        "ci95_high": draws[int(0.975 * (replicates - 1))],
        "replicates": replicates,
    }

"""Meaningless predicate and individual pools for negated disjunctions."""

from __future__ import annotations

import random

PREDICATES = tuple("ABCDEFGHIJKLMNPQRSTUVWXYZ")
INDIVIDUALS = tuple("abcdefghijklmnopqrstuvw")


def sample_mapping(rng: random.Random) -> dict[str, str]:
    antecedent, target = rng.sample(PREDICATES, 2)
    entity = rng.choice(INDIVIDUALS)
    if antecedent == target:
        raise RuntimeError("predicate sample returned identical symbols")
    return {"W": antecedent, "M": target, "n": entity}

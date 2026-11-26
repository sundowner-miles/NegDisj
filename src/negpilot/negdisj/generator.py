"""Sample mappings until the requested number of A–D families pass."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Callable

from negpilot.negdisj.audit import FamilyAudit, audit_family
from negpilot.negdisj.instantiate import Instance, instantiate_family
from negpilot.negdisj.symbols import sample_mapping

MappingFn = Callable[[random.Random], dict[str, str]]


@dataclass
class Accepted:
    family_id: str
    instances: tuple[Instance, ...]
    audit: FamilyAudit


@dataclass
class Generation:
    accepted: list[Accepted] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    attempts: int = 0
    seed: int = 0


def _surface_hash(family: tuple[Instance, ...], surface: str) -> str:
    parts: list[str] = []
    for item in family:
        parts.append(item.case_type)
        parts.extend(item.knowledge_base(surface))
        parts.append(item.query_text(surface))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def generate_families(
    families: int,
    seed: int,
    *,
    mapping_fn: MappingFn = sample_mapping,
    max_attempts: int | None = None,
) -> Generation:
    if families < 1:
        raise ValueError("families must be at least 1")
    rng = random.Random(seed)
    result = Generation(seed=seed)
    seen_symbol: set[str] = set()
    seen_formal: set[str] = set()
    limit = max_attempts if max_attempts is not None else families * 100
    while len(result.accepted) < families:
        if result.attempts >= limit:
            raise RuntimeError(
                f"stopped after {result.attempts} attempts with "
                f"{len(result.accepted)}/{families} families"
            )
        result.attempts += 1
        attempt = result.attempts
        try:
            mapping = mapping_fn(rng)
            family = instantiate_family(mapping)
        except (KeyError, ValueError) as exc:
            result.rejected.append(
                {"attempt": attempt, "symbol_mapping": None, "reasons": [f"invalid_mapping:{exc}"]}
            )
            continue
        audit = audit_family(family)
        if not audit.valid:
            result.rejected.append(
                {
                    "attempt": attempt,
                    "symbol_mapping": dict(mapping),
                    "reasons": list(audit.reasons),
                }
            )
            continue
        symbol_hash = _surface_hash(family, "symbol")
        formal_hash = _surface_hash(family, "formal")
        if symbol_hash in seen_symbol or formal_hash in seen_formal:
            result.rejected.append(
                {
                    "attempt": attempt,
                    "symbol_mapping": dict(mapping),
                    "reasons": ["duplicate_surface"],
                }
            )
            continue
        seen_symbol.add(symbol_hash)
        seen_formal.add(formal_hash)
        family_id = f"f{len(result.accepted):06d}"
        result.accepted.append(Accepted(family_id, family, audit))
    return result

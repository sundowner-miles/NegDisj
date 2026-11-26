"""Structural audit of one A/B family. Does not edit the source row."""

from __future__ import annotations

from typing import Any

from sample_selection import structure_ok


def audit_family(family_id: str, members: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ok, reasons = structure_ok(members)
    return {
        "family_id": family_id,
        "passed": ok,
        "reasons": reasons,
        "strict_minimal_pair": ok,
    }

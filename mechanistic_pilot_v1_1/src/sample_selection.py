"""Family-level sample of negdisj formal A/B pairs."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

CASE_LABEL = {"A": "TRUE", "B": "UNKNOWN"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def group_families(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("surface") != "formal":
            continue
        if row.get("case_type") not in CASE_LABEL:
            continue
        grouped[row["family_id"]][row["case_type"]] = row
    return grouped


def structure_ok(family: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if set(family) != {"A", "B"}:
        return False, ["missing_case"]
    left, right = family["A"], family["B"]
    if left["label"] != "TRUE" or left["expected_label"] != "TRUE":
        reasons.append("a_label")
    if right["label"] != "UNKNOWN" or right["expected_label"] != "UNKNOWN":
        reasons.append("b_label")
    for row in (left, right):
        if not row.get("solver_verified"):
            reasons.append(f"solver_{row['case_type']}")
        if not row.get("logical_pair_validity"):
            reasons.append(f"pair_{row['case_type']}")
        if not row.get("experimental_control_validity"):
            reasons.append(f"control_{row['case_type']}")
        if row.get("query_polarity") != "POSITIVE":
            reasons.append(f"polarity_{row['case_type']}")
    if left["domain"] != right["domain"]:
        reasons.append("domain")
    if left["symbol_mapping"] != right["symbol_mapping"]:
        reasons.append("mapping")
    if left["knowledge_base"][1:] != right["knowledge_base"][1:]:
        reasons.append("rule")
    if left["knowledge_base_ast"][1:] != right["knowledge_base_ast"][1:]:
        reasons.append("rule_ast")
    if left["query"] != right["query"] or left["query_ast"] != right["query_ast"]:
        reasons.append("query")
    if left["knowledge_base"][0] == right["knowledge_base"][0]:
        reasons.append("fact_unchanged")
    fact_a, fact_b = left["knowledge_base_ast"][0], right["knowledge_base_ast"][0]
    if fact_a.get("op") != "atom" or fact_b.get("op") != "not":
        reasons.append("fact_polarity")
    rule = left["knowledge_base_ast"][1]
    if rule.get("op") != "or" or rule.get("left", {}).get("op") != "not":
        reasons.append("rule_shape")
    if left["query_ast"].get("op") != "atom":
        reasons.append("query_shape")
    return not reasons, reasons


def eligible_ids(grouped: dict[str, dict[str, dict[str, Any]]]) -> tuple[list[str], dict[str, list[str]]]:
    accepted: list[str] = []
    rejected: dict[str, list[str]] = {}
    for family_id in sorted(grouped):
        ok, reasons = structure_ok(grouped[family_id])
        if ok:
            accepted.append(family_id)
        else:
            rejected[family_id] = reasons
    return accepted, rejected


def select_families(accepted: list[str], n: int, seed: int) -> list[str]:
    if len(accepted) < n:
        raise ValueError(f"only {len(accepted)} eligible families; refusing to lower the bar or duplicate rows")
    return random.Random(seed).sample(accepted, n)


def write_selection(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

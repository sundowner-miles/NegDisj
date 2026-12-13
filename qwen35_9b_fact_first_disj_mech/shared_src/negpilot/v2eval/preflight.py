"""Readiness checks for the frozen v2 phase-B files.

A failed check raises PreflightError. The model runner calls this before
loading a checkpoint. Gold is read here and is not passed to the model.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from negpilot.schema import PUBLIC_FIELDS
from negpilot.v2eval.prompt_builder import render_prompt

EXPERIMENTS = {
    "exp2": {
        "public": Path("data/v2.0/experiment_2_criticality/phase_b/public.jsonl"),
        "gold": Path("data/v2.0/experiment_2_criticality/phase_b/gold.jsonl"),
        "audit": Path("data/v2.0/experiment_2_criticality/phase_b/pair_audit.json"),
        "samples": 800,
        "groups": 400,
    },
    "exp4": {
        "public": Path("data/v2.0/experiment_4_reasoning_depth/phase_b/public.jsonl"),
        "gold": Path("data/v2.0/experiment_4_reasoning_depth/phase_b/gold.jsonl"),
        "audit": Path("data/v2.0/experiment_4_reasoning_depth/phase_b/matched_set_audit.json"),
        "samples": 600,
        "groups": 200,
    },
}


class PreflightError(RuntimeError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise PreflightError([f"{path}:{line_number} is not JSON"]) from exc
    return rows


def _check_public(rows: list[dict[str, Any]], name: str, errors: list[str]) -> None:
    ids = [row.get("sample_id") for row in rows]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        errors.append(f"{name}: public sample_id values are not unique")
    for row in rows:
        if set(row) != set(PUBLIC_FIELDS):
            errors.append(f"{name}: {row.get('sample_id')} public fields are {sorted(row)}")
            return
        if row.get("split") != "phase_b":
            errors.append(f"{name}: {row.get('sample_id')} split is {row.get('split')}")
            return
        try:
            render_prompt(row)
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
            return


def _check_exp2(public: list[dict[str, Any]], gold: list[dict[str, Any]], errors: list[str]) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in gold:
        groups[str(row.get("pair_id"))].append(row)
    if len(groups) != 400:
        errors.append(f"exp2: found {len(groups)} pairs")
    strata = Counter(row.get("stratum") for row in gold)
    if len(strata) != 8 or any(count != 100 for count in strata.values()):
        errors.append(f"exp2: stratum counts are {dict(strata)}")
    for pair_id, members in groups.items():
        flags = [bool(member.get("negation_critical")) for member in members]
        labels = {member.get("label") for member in members}
        if len(members) != 2 or sorted(flags) != [False, True] or len(labels) != 1 or labels == {"UNKNOWN"}:
            errors.append(f"exp2: pair {pair_id} failed the critical/distractor check")
            return
        if any(member["sample_id"] not in {row["sample_id"] for row in public} for member in members):
            errors.append(f"exp2: pair {pair_id} is missing from public")
            return


def _check_exp4(public: list[dict[str, Any]], gold: list[dict[str, Any]], errors: list[str]) -> None:
    public_ids = {row["sample_id"] for row in public}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in gold:
        groups[str(row.get("set_id"))].append(row)
    if len(groups) != 200:
        errors.append(f"exp4: found {len(groups)} sets")
    for set_id, members in groups.items():
        depths = sorted(member.get("proof_depth") for member in members)
        labels = {member.get("label") for member in members}
        queries = {member.get("query") for member in members}
        if depths != [1, 3, 5] or len(labels) != 1 or len(queries) != 1:
            errors.append(f"exp4: set {set_id} is not a depth 1/3/5 match")
            return
        if any(not member.get("negation_critical") for member in members):
            errors.append(f"exp4: set {set_id} is not entirely critical")
            return
        if any(member["sample_id"] not in public_ids for member in members):
            errors.append(f"exp4: set {set_id} is missing from public")
            return
    if any(row.get("label") == "UNKNOWN" for row in gold):
        errors.append("exp4: UNKNOWN gold is present")
    relevant = {(row.get("proof_depth"), row.get("relevant_premise_count")) for row in gold}
    if relevant != {(1, 2), (3, 4), (5, 6)}:
        errors.append(f"exp4: relevant-premise binding is {sorted(relevant)}")


def _check_audit(path: Path, expected: int, errors: list[str]) -> None:
    if not path.is_file():
        errors.append(f"missing audit {path}")
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    passed = sum(1 for item in payload if item.get("strict_pass"))
    if passed != expected or len(payload) != expected:
        errors.append(f"{path}: strict pass {passed} of {len(payload)}")


def preflight(root: Path | None = None, experiments: tuple[str, ...] = ("exp2", "exp4")) -> dict[str, Any]:
    base = root or Path.cwd()
    errors: list[str] = []
    report: dict[str, Any] = {"experiments": {}}
    for name in experiments:
        spec = EXPERIMENTS[name]
        public_path = base / spec["public"]
        gold_path = base / spec["gold"]
        if not public_path.is_file() or not gold_path.is_file():
            errors.append(f"{name}: public or gold file is missing")
            continue
        public = _jsonl(public_path)
        gold = _jsonl(gold_path)
        _check_public(public, name, errors)
        if [row["sample_id"] for row in public] != [row["sample_id"] for row in gold]:
            errors.append(f"{name}: public and gold sample_id sequences differ")
        if len(public) != spec["samples"]:
            errors.append(f"{name}: expected {spec['samples']} samples, found {len(public)}")
        labels = Counter(row.get("label") for row in gold)
        if labels.get("UNKNOWN"):
            errors.append(f"{name}: gold contains UNKNOWN")
        if name == "exp2":
            _check_exp2(public, gold, errors)
        else:
            _check_exp4(public, gold, errors)
        _check_audit(base / spec["audit"], spec["groups"], errors)
        report["experiments"][name] = {
            "public": str(spec["public"]),
            "gold": str(spec["gold"]),
            "samples": len(public),
            "public_sha256": _sha256(public_path),
            "gold_sha256": _sha256(gold_path),
            "labels": dict(labels),
        }
    if errors:
        raise PreflightError(errors)
    report["status"] = "pass"
    return report

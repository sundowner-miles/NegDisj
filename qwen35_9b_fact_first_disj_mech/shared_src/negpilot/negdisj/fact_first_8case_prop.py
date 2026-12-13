"""Propositional fact-first A–H families.

Each sentence is built from two atomic propositions. There is no individual
and no predicate argument. Fact, then disjunction. The query is the positive
atom M. This module writes a short preview until the surface is confirmed.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import z3

from negpilot.negdisj.rule_first_8case import EXPECTED_LABEL, _SKELETON
from negpilot.negdisj.symbols import PREDICATES

VERSION = "negdisj-abcdefgh-v1-fact-first-prop"
CASE_ORDER = tuple("ABCDEFGH")
PREVIEW_FAMILIES = 3


def _literal(polarity: bool, name: str) -> str:
    return name if polarity else f"¬{name}"


def _sentences(case_type: str, antecedent: str, target: str) -> tuple[str, str, str]:
    fact_polarity, left_polarity, right_polarity = _SKELETON[case_type]
    fact = _literal(fact_polarity, antecedent)
    rule = f"{_literal(left_polarity, antecedent)} ∨ {_literal(right_polarity, target)}"
    return fact, rule, target


def _bool(polarity: bool, name: str) -> z3.BoolRef:
    atom = z3.Bool(name)
    return atom if polarity else z3.Not(atom)


def _sat(constraints: list[z3.BoolRef]) -> bool:
    solver = z3.Solver()
    solver.add(constraints)
    result = solver.check()
    if result == z3.unknown:
        raise RuntimeError("Z3 returned unknown")
    return result == z3.sat


def z3_label(case_type: str, antecedent: str, target: str) -> str:
    fact_polarity, left_polarity, right_polarity = _SKELETON[case_type]
    fact = _bool(fact_polarity, antecedent)
    rule = z3.Or(_bool(left_polarity, antecedent), _bool(right_polarity, target))
    query = z3.Bool(target)
    if not _sat([fact, rule]):
        raise ValueError(f"{case_type} knowledge base is unsatisfiable")
    query_sat = _sat([fact, rule, query])
    negated_sat = _sat([fact, rule, z3.Not(query)])
    if query_sat and not negated_sat:
        return "TRUE"
    if negated_sat and not query_sat:
        return "FALSE"
    if query_sat and negated_sat:
        return "UNKNOWN"
    raise ValueError(f"{case_type} has no model of the query or its negation")


def sample_row(
    family_id: str,
    case_type: str,
    mapping: dict[str, str],
    seed: int,
    source_family_id: str | None = None,
) -> dict[str, Any]:
    antecedent = mapping["W"]
    target = mapping["M"]
    if antecedent == target:
        raise ValueError(f"{family_id} uses one letter for both atoms")
    fact, rule, query = _sentences(case_type, antecedent, target)
    label = z3_label(case_type, antecedent, target)
    if label != EXPECTED_LABEL[case_type]:
        raise ValueError(f"{family_id}-{case_type} Z3 {label} != {EXPECTED_LABEL[case_type]}")
    if "(" in fact or "(" in rule or "(" in query:
        raise ValueError(f"{family_id}-{case_type} still contains an individual argument")
    return {
        "sample_id": f"{family_id}-{case_type}",
        "family_id": family_id,
        "case_type": case_type,
        "logic": "propositional",
        "kb_order": "fact_then_rule",
        "generator_version": VERSION,
        "surface": "formal",
        "seed": seed,
        "symbol_mapping": {"W": antecedent, "M": target},
        "source_family_id": source_family_id,
        "domain": [],
        "knowledge_base": [fact, rule],
        "query": query,
        "label": label,
        "expected_label": EXPECTED_LABEL[case_type],
        "solver": "z3",
        "solver_verified": True,
    }


def _source_families(source: Path) -> list[tuple[str, dict[str, str], int]]:
    chosen: list[tuple[str, dict[str, str], int]] = []
    seen: set[str] = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["case_type"] != "A" or row["family_id"] in seen:
            continue
        seen.add(row["family_id"])
        mapping = {"W": row["symbol_mapping"]["W"], "M": row["symbol_mapping"]["M"]}
        chosen.append((row["family_id"], mapping, int(row["seed"])))
    return chosen


def load_mappings(source: Path, families: int) -> list[tuple[str, dict[str, str], int, str | None]]:
    """Return contiguous families. Reuse source letter pairs, then fill collisions.

    Dropping the individual makes some source families identical. The first
    copy of each pair is kept. Further pairs are drawn from the same letter
    pool so the file still contains `families` distinct propositional texts.
    """
    source_families = _source_families(source)
    if len(source_families) < families:
        raise ValueError(f"source has {len(source_families)} families, requested {families}")
    seed = source_families[0][2]
    picked: list[tuple[str, dict[str, str], int, str | None]] = []
    used: set[tuple[str, str]] = set()
    for source_id, mapping, row_seed in source_families:
        pair = (mapping["W"], mapping["M"])
        if pair in used:
            continue
        used.add(pair)
        picked.append((f"f{len(picked):06d}", mapping, row_seed, source_id))
        if len(picked) == families:
            return picked
    pool = [(left, right) for left in PREDICATES for right in PREDICATES if left != right and (left, right) not in used]
    rng = random.Random(seed)
    rng.shuffle(pool)
    need = families - len(picked)
    if len(pool) < need:
        raise ValueError(f"only {len(pool)} unused letter pairs remain")
    for left, right in pool[:need]:
        picked.append((f"f{len(picked):06d}", {"W": left, "M": right}, seed, None))
    return picked


def build_rows(source: Path, families: int = PREVIEW_FAMILIES) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    for family_id, mapping, seed, source_family_id in load_mappings(source, families):
        family = [
            sample_row(family_id, case_type, mapping, seed, source_family_id) for case_type in CASE_ORDER
        ]
        text = "\n".join(
            row["case_type"] + "|" + "|".join(row["knowledge_base"]) + "|" + row["query"] for row in family
        )
        if text in seen_text:
            raise ValueError(f"{family_id} repeats a propositional family")
        seen_text.add(text)
        facts = {row["knowledge_base"][0] for row in family}
        rules = {row["knowledge_base"][1] for row in family}
        queries = {row["query"] for row in family}
        if len(facts) != 2 or len(rules) != 4 or len(queries) != 1:
            raise ValueError(f"{family_id} does not have two facts and four rules")
        rows.extend(family)
    if len(rows) != families * 8:
        raise ValueError("preview row count drifted")
    return rows


def write_dataset(source: Path, target: Path, families: int, *, preview: bool) -> dict[str, Any]:
    rows = build_rows(source, families)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    labels = Counter(row["label"] for row in rows)
    summary = {
        "generator_version": VERSION,
        "source": str(source),
        "preview": preview,
        "source_letter_pairs": sum(row["case_type"] == "A" and row["source_family_id"] is not None for row in rows),
        "resampled_letter_pairs": sum(row["case_type"] == "A" and row["source_family_id"] is None for row in rows),
        "logic": "propositional",
        "kb_order": "fact_then_rule",
        "rows": len(rows),
        "families": families,
        "labels": {"TRUE": labels["TRUE"], "UNKNOWN": labels["UNKNOWN"], "FALSE": labels["FALSE"]},
        "cases": {case: families for case in CASE_ORDER},
    }
    target.with_suffix(target.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def write_preview(source: Path, target: Path, families: int = PREVIEW_FAMILIES) -> dict[str, Any]:
    return write_dataset(source, target, families, preview=True)


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    source = root / "data" / "negdisj" / "fact_first_8case" / "formal_families300.jsonl"
    target = root / "data" / "negdisj" / "fact_first_8case_prop" / "formal_families300.jsonl"
    print(json.dumps(write_dataset(source, target, 300, preview=False), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

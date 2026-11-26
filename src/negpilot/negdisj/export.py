"""JSONL rows, summaries, and the cross-surface audit."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from negpilot.ast import sexp

from negpilot.negdisj import GENERATOR_VERSION, TEMPLATE_VERSION
from negpilot.negdisj.audit import Ablation
from negpilot.negdisj.generator import Accepted, Generation
from negpilot.negdisj.instantiate import Instance
from negpilot.negdisj.logic import formula_dict, negation_count
from negpilot.negdisj.verifier import Check

_PROBE = {
    "A": "valid_positive_inference",
    "B": "invalid_denying_antecedent",
    "C": "invalid_affirming_consequent",
    "D": "valid_negative_inference",
}
_PATTERN = {
    "A": "modus_ponens",
    "B": "denying_antecedent",
    "C": "affirming_consequent",
    "D": "modus_tollens",
}
_POSITION = {
    "A": "KB_DISJUNCTION_LEFT",
    "B": "FACT_AND_KB_DISJUNCTION_LEFT",
    "C": "KB_DISJUNCTION_RIGHT",
    "D": "FACT_AND_KB_DISJUNCTION_RIGHT",
}


def _forms(instance: Instance) -> tuple[str, str]:
    antecedent = instance.mapping_dict()["W"]
    target = instance.mapping_dict()["M"]
    if instance.case_type in {"A", "B"}:
        return f"¬{antecedent} ∨ {target}", f"{antecedent} → {target}"
    return f"{antecedent} ∨ ¬{target}", f"{target} → {antecedent}"


def _proof(instance: Instance, check: Check, ablations: tuple[Ablation, ...]) -> dict:
    antecedent = instance.mapping_dict()["W"]
    target = instance.mapping_dict()["M"]
    entity = instance.entity
    fact = f"{antecedent}({entity})" if instance.fact.polarity else f"¬{antecedent}({entity})"
    disjunction = sexp(instance.disjunction_formula())
    trace: dict = {
        "fact": fact,
        "disjunction": disjunction,
        "ablations": [
            {
                "occurrence_id": item.occurrence_id,
                "statement_id": item.statement_id,
                "original_label": item.original_label,
                "ablated_label": item.ablated_label,
                "critical": item.critical,
            }
            for item in ablations
        ],
    }
    if instance.case_type == "A":
        trace["steps"] = [
            fact,
            f"¬{antecedent}({entity}) ∨ {target}({entity})",
            f"¬{antecedent}({entity}) is false",
            "disjunctive_syllogism",
            f"therefore {target}({entity})",
        ]
    elif instance.case_type == "D":
        trace["steps"] = [
            fact,
            f"{antecedent}({entity}) ∨ ¬{target}({entity})",
            f"{antecedent}({entity}) is false",
            "disjunctive_syllogism",
            f"therefore ¬{target}({entity})",
        ]
    else:
        trace["steps"] = [
            fact,
            f"no valid derivation of {target}({entity}) or ¬{target}({entity})",
        ]
        trace["countermodels"] = [check.query_model, check.negated_query_model]
    return trace


def sample_row(accepted: Accepted, instance: Instance, surface: str, seed: int) -> dict:
    check = accepted.audit.checks[instance.case_type]
    ablations = accepted.audit.ablations[instance.case_type]
    if check.label != instance.expected_label:
        raise RuntimeError(f"{accepted.family_id} {instance.case_type} label drifted after acceptance")
    cue = "¬" if surface == "formal" else "Not"
    logical_form, conditional = _forms(instance)
    critical_ids = [item.occurrence_id for item in ablations if item.critical]
    critical_statements = list(dict.fromkeys(item.statement_id for item in ablations if item.critical))
    scope = [item.atom for item in ablations]
    pair = f"{accepted.family_id}-AB" if instance.case_type in {"A", "B"} else f"{accepted.family_id}-CD"
    cross = f"{accepted.family_id}-AC" if instance.case_type in {"A", "C"} else f"{accepted.family_id}-BD"
    return {
        "sample_id": f"{accepted.family_id}-{instance.case_type}",
        "family_id": accepted.family_id,
        "case_type": instance.case_type,
        "template_id": instance.case_type,
        "pair_id": pair,
        "cross_pair_id": cross,
        "generator_version": GENERATOR_VERSION,
        "template_version": TEMPLATE_VERSION,
        "surface": surface,
        "seed": seed,
        "symbol_mapping": instance.mapping_dict(),
        "domain": list(instance.domain()),
        "knowledge_base": list(instance.knowledge_base(surface)),
        "knowledge_base_ast": [formula_dict(item) for item in instance.knowledge_formulas()],
        "query": instance.query_text(surface),
        "query_ast": formula_dict(instance.query_formula()),
        "query_polarity": "POSITIVE",
        "logical_form": logical_form,
        "equivalent_conditional_form": conditional,
        "label": check.label,
        "expected_label": instance.expected_label,
        "inference_type": "disjunctive_syllogism" if instance.case_type in {"A", "D"} else "no_valid_inference",
        "equivalent_inference_pattern": _PATTERN[instance.case_type],
        "probe_type": _PROBE[instance.case_type],
        "reasoning_depth": 1 if instance.case_type in {"A", "D"} else None,
        "negation_form": "negated_disjunct",
        "negation_position": _POSITION[instance.case_type],
        "negation_scope": scope,
        "negation_count": negation_count(instance.knowledge_formulas()),
        "negation_occurrences": [
            {
                "occurrence_id": item.occurrence_id,
                "statement_id": item.statement_id,
                "ast_path": item.ast_path,
                "polarity": False,
                "atom": item.atom,
                "cue": cue,
            }
            for item in ablations
        ],
        "negation_critical": any(item.critical for item in ablations),
        "critical_negation_occurrence_ids": critical_ids,
        "critical_statement_ids": critical_statements,
        "proof_trace": _proof(instance, check, ablations),
        "solver": "z3",
        "solver_version": check.solver_version,
        "solver_verified": True,
        "kb_satisfiable": check.kb_satisfiable,
        "query_satisfiable": check.query_satisfiable,
        "negated_query_satisfiable": check.negated_query_satisfiable,
        "entails_query": check.entails_query,
        "entails_negated_query": check.entails_negated_query,
        "logical_pair_validity": True,
        "experimental_control_validity": True,
        "negation_ablation_verified": all(item.matches_expected for item in ablations),
        "rejection_reasons": [],
    }


def rows_for(generation: Generation, surface: str, seed: int) -> list[dict]:
    rows = []
    for accepted in generation.accepted:
        for instance in accepted.instances:
            rows.append(sample_row(accepted, instance, surface, seed))
    return rows


def _family_groups(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["family_id"], []).append(row)
    return grouped


def global_audit(symbol_rows: list[dict], formal_rows: list[dict], families: int) -> None:
    errors: list[str] = []
    if len(symbol_rows) != families * 4 or len(formal_rows) != families * 4:
        errors.append("row_count")
    for surface_name, rows in (("symbol", symbol_rows), ("formal", formal_rows)):
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)):
            errors.append(f"duplicate_id_{surface_name}")
        grouped = _family_groups(rows)
        if len(grouped) != families:
            errors.append(f"family_count_{surface_name}")
        seen_surface: set[str] = set()
        for family_id, members in grouped.items():
            cases = [row["case_type"] for row in members]
            if cases != ["A", "B", "C", "D"]:
                errors.append(f"order_{family_id}")
            mappings = {json.dumps(row["symbol_mapping"], sort_keys=True) for row in members}
            domains = {json.dumps(row["domain"]) for row in members}
            if len(mappings) != 1 or len(domains) != 1:
                errors.append(f"shared_{family_id}")
            text = "\n".join(row["case_type"] + "|" + "|".join(row["knowledge_base"]) + "|" + row["query"] for row in members)
            if text in seen_surface:
                errors.append(f"duplicate_surface_{surface_name}_{family_id}")
            seen_surface.add(text)
            for row in members:
                if row["label"] != row["expected_label"] or not row["kb_satisfiable"]:
                    errors.append(f"label_{row['sample_id']}")
                if row["query_polarity"] != "POSITIVE" or row["query_ast"].get("op") != "atom":
                    errors.append(f"query_{row['sample_id']}")
                if len(row["knowledge_base"]) != 2 or len(row["knowledge_base_ast"]) != 2:
                    errors.append(f"kb_{row['sample_id']}")
                if not (
                    row["solver_verified"]
                    and row["logical_pair_validity"]
                    and row["experimental_control_validity"]
                    and row["negation_ablation_verified"]
                ):
                    errors.append(f"flags_{row['sample_id']}")
                if row["case_type"] in {"B", "C"}:
                    models = row["proof_trace"].get("countermodels")
                    atom = f"{row['symbol_mapping']['M']}({row['symbol_mapping']['n']})"
                    if not models or models[0].get(atom) is not True or models[1].get(atom) is not False:
                        errors.append(f"models_{row['sample_id']}")
                if row["case_type"] == "C" and row["negation_critical"]:
                    errors.append(f"critical_{row['sample_id']}")
                if row["case_type"] != "C" and not row["negation_critical"]:
                    errors.append(f"critical_{row['sample_id']}")
    if [row["sample_id"] for row in symbol_rows] != [row["sample_id"] for row in formal_rows]:
        errors.append("id_alignment")
    for left, right in zip(symbol_rows, formal_rows):
        for field in ("family_id", "symbol_mapping", "knowledge_base_ast", "query_ast", "label"):
            if left[field] != right[field]:
                errors.append(f"cross_{field}_{left['sample_id']}")
                break
        if left["knowledge_base"] == right["knowledge_base"]:
            errors.append(f"surface_same_{left['sample_id']}")
    if errors:
        raise ValueError("global audit failed: " + ", ".join(errors[:12]))


def summarize(rows: list[dict], generation: Generation, surface: str) -> dict:
    labels = Counter(row["label"] for row in rows)
    cases = Counter(row["case_type"] for row in rows)
    reasons = Counter(reason for item in generation.rejected for reason in item["reasons"])
    return {
        "generated_families": len(generation.accepted),
        "generated_samples": len(rows),
        "attempts": generation.attempts,
        "accepted_families": len(generation.accepted),
        "rejected_families": len(generation.rejected),
        "rejection_reasons": dict(reasons),
        "rejected": generation.rejected,
        "case_counts": {case: cases.get(case, 0) for case in "ABCD"},
        "label_counts": {
            "TRUE": labels.get("TRUE", 0),
            "FALSE": labels.get("FALSE", 0),
            "UNKNOWN": labels.get("UNKNOWN", 0),
        },
        "z3_verification_rate": 1.0 if rows and all(row["solver_verified"] for row in rows) else 0.0,
        "pair_audit_pass_rate": 1.0 if generation.accepted else 0.0,
        "solver": "z3",
        "solver_version": rows[0]["solver_version"] if rows else None,
        "seed": generation.seed,
        "surface": surface,
        "generator_version": GENERATOR_VERSION,
        "template_version": TEMPLATE_VERSION,
        "global_audit_passed": True,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def render_report(symbol_summary: dict, formal_summary: dict) -> str:
    reasons = symbol_summary["rejection_reasons"]
    reason_text = "无" if not reasons else ", ".join(f"{name} {count}" for name, count in reasons.items())
    counts = symbol_summary["case_counts"]
    labels = symbol_summary["label_counts"]
    return "\n".join(
        [
            "# negdisj_abcd 生成审计",
            "",
            f"生成器 `{symbol_summary['generator_version']}`，种子 `{symbol_summary['seed']}`，Z3 `{symbol_summary['solver_version']}`。",
            "symbol 与 formal 来自同一次通过审计的家族，符号映射和金标签一致。",
            "",
            f"尝试 {symbol_summary['attempts']} 次，接受 {symbol_summary['accepted_families']} 组，拒绝 {symbol_summary['rejected_families']} 组。",
            f"拒绝原因：{reason_text}。",
            "",
            (
                f"每份文件 {symbol_summary['generated_families']} 组、{symbol_summary['generated_samples']} 条。"
                f"A/B/C/D 各 {counts['A']}/{counts['B']}/{counts['C']}/{counts['D']}。"
                f"TRUE {labels['TRUE']}，FALSE {labels['FALSE']}，UNKNOWN {labels['UNKNOWN']}。"
            ),
            "全局审计通过：家族完整、查询都是正向 M(n)、Z3 与预期标签一致、B/C 有真假两个模型、极性消融和两份表面对照都通过。",
            "",
        ]
    )

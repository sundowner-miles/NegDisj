"""Paired statistics for experiments 2 and 4.

Accuracy uses successful generations. Invalid labels count as incorrect.
RUN_FAILED rows stay in the coverage count and stay out of the accuracy
denominator. Pairs and triplets with a missing member stay out of the
paired tests and are counted.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from negpilot.evalkit.phase2_stats import mcnemar_exact, paired_difference_ci, wilson_interval

SEED = 20261116
LABELS = ("TRUE", "FALSE")


def chi2_sf(statistic: float, df: int) -> float:
    """Survival function for chi-square with 1 or 2 degrees of freedom."""
    if statistic < 0:
        raise ValueError("chi-square statistic must be non-negative")
    if df == 1:
        return math.erfc(math.sqrt(statistic / 2.0))
    if df == 2:
        return math.exp(-statistic / 2.0) if statistic else 1.0
    raise ValueError("this evaluation only needs chi-square df 1 or 2")


def holm(p_values: dict[str, float | None]) -> dict[str, dict[str, float | None]]:
    """Holm step-down adjustment. Missing p-values are left unadjusted."""
    usable = [(name, value) for name, value in p_values.items() if value is not None]
    ordered = sorted(usable, key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = min(1.0, max(running, (count - rank) * value))
        adjusted[name] = running
    return {
        name: {"p_value": value, "p_holm": adjusted.get(name)}
        for name, value in p_values.items()
    }


def cochrans_q(blocks: list[list[int]]) -> dict[str, Any]:
    """Cochran's Q for binary repeated measures. Each block is one triplet."""
    if not blocks:
        raise ValueError("Cochran's Q needs at least one block")
    width = len(blocks[0])
    if width < 2 or any(len(block) != width or any(bit not in (0, 1) for bit in block) for block in blocks):
        raise ValueError("blocks must be equal-length 0/1 vectors")
    columns = [sum(block[index] for block in blocks) for index in range(width)]
    row_sums = [sum(block) for block in blocks]
    column_total = sum(columns)
    denominator = width * sum(row_sums) - sum(value * value for value in row_sums)
    if denominator == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (width - 1) * (width * sum(value * value for value in columns) - column_total**2) / denominator
        p_value = chi2_sf(statistic, width - 1)
    return {"Q": statistic, "df": width - 1, "p_value": p_value, "n_blocks": len(blocks)}


def _ready(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("run_status") == "SUCCESS" and row.get("is_correct") is not None]


def classification_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ready = _ready(rows)
    n = len(ready)
    correct = sum(1 for row in ready if row["is_correct"])
    invalid = sum(1 for row in ready if row.get("format_status") == "invalid_format")
    per_class = {}
    recalls = []
    f1_values = []
    for label in LABELS:
        support_rows = [row for row in ready if row.get("gold_label") == label]
        support = len(support_rows)
        true_positive = sum(1 for row in support_rows if row.get("parsed_label") == label)
        predicted = sum(1 for row in ready if row.get("parsed_label") == label)
        recall = true_positive / support if support else None
        precision = true_positive / predicted if predicted else None
        if recall is None or precision is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        per_class[label] = {
            "support": support,
            "accuracy": recall,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if recall is not None:
            recalls.append(recall)
        if f1 is not None:
            f1_values.append(f1)
    latencies = [float(row["latency_seconds"]) for row in ready if row.get("latency_seconds") is not None]
    elapsed = sum(latencies)
    interval = wilson_interval(correct, n) if n else None
    return {
        "n_planned": len(rows),
        "n_success": n,
        "n_failed": sum(1 for row in rows if row.get("run_status") == "RUN_FAILED"),
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "accuracy_ci95": list(interval) if interval else None,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "invalid_format": invalid,
        "invalid_format_rate": invalid / n if n else None,
        "unknown_support": sum(1 for row in ready if row.get("gold_label") == "UNKNOWN"),
        "per_class": per_class,
        "mean_latency_seconds": elapsed / len(latencies) if latencies else None,
        "throughput_per_second": len(latencies) / elapsed if elapsed else None,
        "input_tokens": sum(int(row["input_tokens"]) for row in ready if row.get("input_tokens") is not None),
        "output_tokens": sum(int(row["output_tokens"]) for row in ready if row.get("output_tokens") is not None),
    }


def _paired(first: list[bool], second: list[bool], *, seed: int = SEED) -> dict[str, Any]:
    b = sum(1 for left, right in zip(first, second) if not left and right)
    c = sum(1 for left, right in zip(first, second) if left and not right)
    both_right = sum(1 for left, right in zip(first, second) if left and right)
    both_wrong = sum(1 for left, right in zip(first, second) if not left and not right)
    return {
        "n": len(first),
        "both_correct": both_right,
        "first_only": c,
        "second_only": b,
        "both_wrong": both_wrong,
        "mcnemar": mcnemar_exact(b, c),
        "difference": paired_difference_ci(second, first, seed=seed),
    }


def _accuracy(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return sum(1 for row in rows if row["is_correct"]) / len(rows)


def _gap(critical: list[dict[str, Any]], distractor: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    if not critical:
        return {
            "n_pairs": 0,
            "critical_accuracy": None,
            "distractor_accuracy": None,
            "gap_distractor_minus_critical": None,
            "transition": {
                "critical_correct_distractor_correct": 0,
                "critical_correct_distractor_wrong": 0,
                "critical_wrong_distractor_correct": 0,
                "critical_wrong_distractor_wrong": 0,
            },
            "discordant_pairs": 0,
            "mcnemar": mcnemar_exact(0, 0),
            "difference_ci95": None,
        }
    paired = _paired(
        [bool(row["is_correct"]) for row in critical],
        [bool(row["is_correct"]) for row in distractor],
        seed=seed,
    )
    critical_accuracy = _accuracy(critical)
    distractor_accuracy = _accuracy(distractor)
    gap = None if critical_accuracy is None or distractor_accuracy is None else distractor_accuracy - critical_accuracy
    return {
        "n_pairs": len(critical),
        "critical_accuracy": critical_accuracy,
        "distractor_accuracy": distractor_accuracy,
        "gap_distractor_minus_critical": gap,
        "transition": {
            "critical_correct_distractor_correct": paired["both_correct"],
            "critical_correct_distractor_wrong": paired["first_only"],
            "critical_wrong_distractor_correct": paired["second_only"],
            "critical_wrong_distractor_wrong": paired["both_wrong"],
        },
        "discordant_pairs": paired["mcnemar"]["n_discordant"],
        "mcnemar": paired["mcnemar"],
        "difference_ci95": paired["difference"],
    }


def _complete_pairs(rows: list[dict[str, Any]]) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _ready(rows):
        grouped[str(row["pair_id"])].append(row)
    complete = []
    for members in grouped.values():
        critical = [row for row in members if row.get("negation_critical") is True]
        distractor = [row for row in members if row.get("negation_critical") is False]
        if len(critical) == 1 and len(distractor) == 1:
            complete.append((critical[0], distractor[0]))
    planned = {row.get("pair_id") for row in rows}
    return complete, len(planned) - len(complete)


def analyze_criticality(rows: list[dict[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    complete, dropped = _complete_pairs(rows)
    critical = [pair[0] for pair in complete]
    distractor = [pair[1] for pair in complete]
    overall = _gap(critical, distractor, seed=seed)

    def subset(predicate) -> dict[str, Any]:
        chosen = [pair for pair in complete if predicate(pair[0])]
        return _gap([pair[0] for pair in chosen], [pair[1] for pair in chosen], seed=seed)

    contrasts = {
        "label_TRUE": subset(lambda row: row.get("gold_label") == "TRUE"),
        "label_FALSE": subset(lambda row: row.get("gold_label") == "FALSE"),
        "polarity_POSITIVE": subset(lambda row: row.get("query_polarity") == "POSITIVE"),
        "polarity_NEGATIVE": subset(lambda row: row.get("query_polarity") == "NEGATIVE"),
        "depth_1": subset(lambda row: row.get("proof_depth") == 1),
        "depth_3": subset(lambda row: row.get("proof_depth") == 3),
    }
    strata = {}
    for stratum in sorted({row.get("stratum") for row in critical}):
        chosen = [pair for pair in complete if pair[0].get("stratum") == stratum]
        strata[str(stratum)] = {
            "n_pairs": len(chosen),
            "critical_accuracy": _accuracy([pair[0] for pair in chosen]),
            "distractor_accuracy": _accuracy([pair[1] for pair in chosen]),
        }
    return {
        "coverage": classification_summary(rows),
        "pairs_complete": len(complete),
        "pairs_dropped": dropped,
        "overall": overall,
        "contrasts": contrasts,
        "holm": holm({name: item["mcnemar"]["p_value"] for name, item in contrasts.items()}),
        "strata": strata,
    }


def _depth_blocks(rows: list[dict[str, Any]]) -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], int]:
    buckets: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in _ready(rows):
        buckets[str(row["set_id"])][int(row["proof_depth"])] = row
    complete = []
    for members in buckets.values():
        if set(members) == {1, 3, 5}:
            complete.append((members[1], members[3], members[5]))
    planned = {row.get("set_id") for row in rows}
    return complete, len(planned) - len(complete)


def _pair_from_depths(low: list[dict[str, Any]], high: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    if not low:
        return {
            "n_triplets": 0,
            "low_accuracy": None,
            "high_accuracy": None,
            "change_high_minus_low": None,
            "low_correct_high_correct": 0,
            "low_correct_high_wrong": 0,
            "low_wrong_high_correct": 0,
            "low_wrong_high_wrong": 0,
            "mcnemar": mcnemar_exact(0, 0),
            "difference_ci95": None,
        }
    paired = _paired(
        [bool(row["is_correct"]) for row in low],
        [bool(row["is_correct"]) for row in high],
        seed=seed,
    )
    low_accuracy = _accuracy(low)
    high_accuracy = _accuracy(high)
    return {
        "n_triplets": len(low),
        "low_accuracy": low_accuracy,
        "high_accuracy": high_accuracy,
        "change_high_minus_low": None if low_accuracy is None or high_accuracy is None else high_accuracy - low_accuracy,
        "low_correct_high_correct": paired["both_correct"],
        "low_correct_high_wrong": paired["first_only"],
        "low_wrong_high_correct": paired["second_only"],
        "low_wrong_high_wrong": paired["both_wrong"],
        "mcnemar": paired["mcnemar"],
        "difference_ci95": paired["difference"],
    }


def depth_confounds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ready = rows
    by_depth: dict[str, dict[str, Any]] = {}
    for depth in (1, 3, 5):
        chosen = [row for row in ready if row.get("proof_depth") == depth]
        by_depth[str(depth)] = {
            "n": len(chosen),
            "gold_label": dict(Counter(row.get("gold_label") for row in chosen)),
            "query_polarity": dict(Counter(row.get("query_polarity") for row in chosen)),
            "template_family": dict(Counter(row.get("template_family") for row in chosen)),
            "inference_type": dict(Counter(row.get("inference_type") for row in chosen)),
            "relevant_premise_count": dict(Counter(row.get("relevant_premise_count") for row in chosen)),
            "irrelevant_premise_count": dict(Counter(row.get("irrelevant_premise_count") for row in chosen)),
        }
    relevant_values = {
        depth: set(payload["relevant_premise_count"])
        for depth, payload in by_depth.items()
        if payload["n"]
    }
    bound = all(len(values) == 1 for values in relevant_values.values()) and len({next(iter(values)) for values in relevant_values.values()}) == len(relevant_values)
    return {"by_depth": by_depth, "relevant_premise_bound_to_depth": bound}


def analyze_depth(rows: list[dict[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    complete, dropped = _depth_blocks(rows)
    depths = {depth: [triplet[index] for triplet in complete] for index, depth in enumerate((1, 3, 5))}
    blocks = [[int(bool(triplet[index]["is_correct"])) for index in range(3)] for triplet in complete]
    pairwise = {
        "1_vs_3": _pair_from_depths(depths[1], depths[3], seed=seed),
        "3_vs_5": _pair_from_depths(depths[3], depths[5], seed=seed),
        "1_vs_5": _pair_from_depths(depths[1], depths[5], seed=seed),
    }

    def sliced(predicate) -> dict[str, Any]:
        chosen = [triplet for triplet in complete if predicate(triplet[0])]
        return {
            "n_triplets": len(chosen),
            "depth_1": _accuracy([triplet[0] for triplet in chosen]),
            "depth_3": _accuracy([triplet[1] for triplet in chosen]),
            "depth_5": _accuracy([triplet[2] for triplet in chosen]),
        }

    return {
        "coverage": classification_summary(rows),
        "triplets_complete": len(complete),
        "triplets_dropped": dropped,
        "depth_accuracy": {str(depth): _accuracy(members) for depth, members in depths.items()},
        "depth_n": {str(depth): len(members) for depth, members in depths.items()},
        "invalid_by_depth": {
            str(depth): sum(1 for row in members if row.get("format_status") == "invalid_format")
            for depth, members in depths.items()
        },
        "cochran_q": cochrans_q(blocks) if blocks else None,
        "pairwise": pairwise,
        "holm": holm({name: item["mcnemar"]["p_value"] for name, item in pairwise.items()}),
        "by_label": {
            "TRUE": sliced(lambda row: row.get("gold_label") == "TRUE"),
            "FALSE": sliced(lambda row: row.get("gold_label") == "FALSE"),
        },
        "by_polarity": {
            "POSITIVE": sliced(lambda row: row.get("query_polarity") == "POSITIVE"),
            "NEGATIVE": sliced(lambda row: row.get("query_polarity") == "NEGATIVE"),
        },
        "confounds": depth_confounds([member for triplet in complete for member in triplet]),
    }


def compare_models(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    """Paired model comparison on the same sample ids. left is the first model."""
    right_by_id = {row["sample_id"]: row for row in _ready(right_rows)}
    shared_left = []
    shared_right = []
    for row in _ready(left_rows):
        other = right_by_id.get(row["sample_id"])
        if other is not None:
            shared_left.append(row)
            shared_right.append(other)
    if not shared_left:
        return {
            "n": 0,
            "left_accuracy": None,
            "right_accuracy": None,
            "difference_right_minus_left": None,
            "left_only_correct": 0,
            "right_only_correct": 0,
            "both_correct": 0,
            "both_wrong": 0,
            "mcnemar": mcnemar_exact(0, 0),
            "difference_ci95": None,
        }
    paired = _paired(
        [bool(row["is_correct"]) for row in shared_left],
        [bool(row["is_correct"]) for row in shared_right],
        seed=seed,
    )
    left_accuracy = _accuracy(shared_left)
    right_accuracy = _accuracy(shared_right)
    return {
        "n": len(shared_left),
        "left_accuracy": left_accuracy,
        "right_accuracy": right_accuracy,
        "difference_right_minus_left": None if left_accuracy is None or right_accuracy is None else right_accuracy - left_accuracy,
        "left_only_correct": paired["first_only"],
        "right_only_correct": paired["second_only"],
        "both_correct": paired["both_correct"],
        "both_wrong": paired["both_wrong"],
        "mcnemar": paired["mcnemar"],
        "difference_ci95": paired["difference"],
    }

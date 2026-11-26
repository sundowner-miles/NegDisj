"""Summaries and figures from a finished formal run."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from b_outcome import split_b
from individual_binding import binding_table
from residual_extractor import paired_difference
from statistical_analysis import classify_b, family_bootstrap
from visualization import heatmap, line_plot

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen35-4b", "qwen35-9b", "qwen38-27b")
DISPLAY = {"qwen35-4b": "Qwen3.5-4B", "qwen35-9b": "Qwen3.5-9B", "qwen38-27b": "Qwen3.8-27B"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def samples_of(model_id: str) -> list[Path]:
    root = ROOT / "outputs" / "runs" / model_id
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if (path / "prediction.json").is_file())


def predictions(model_id: str) -> list[dict[str, Any]]:
    rows = []
    for folder in samples_of(model_id):
        row = load_json(folder / "prediction.json")
        row["b_class"] = classify_b(row["predicted_label"]) if row["case_type"] == "B" else ""
        rows.append(row)
    return rows


def lens_rows(model_id: str) -> list[dict[str, Any]]:
    rows = []
    for folder in samples_of(model_id):
        path = folder / "lens.json"
        if path.is_file():
            rows.extend(load_json(path))
    return rows


def mean_curve(rows: list[dict[str, Any]], key: str) -> list[float]:
    by_layer: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_layer[int(row["layer"])].append(float(row[key]))
    return [sum(by_layer[layer]) / len(by_layer[layer]) for layer in sorted(by_layer)]


def write_generation(rows_by_model: dict[str, list[dict[str, Any]]]) -> None:
    folder = ROOT / "outputs" / "generation"
    folder.mkdir(parents=True, exist_ok=True)
    for model_id, rows in rows_by_model.items():
        target = folder / f"{model_id}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_lens(model_id: str, rows: list[dict[str, Any]]) -> None:
    folder = ROOT / "outputs" / "logit_lens"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model_id}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    figure_dir = ROOT / "outputs" / "figures" / model_id
    figure_dir.mkdir(parents=True, exist_ok=True)
    series = {}
    for case in ("A", "B"):
        chosen = [row for row in rows if row["case_type"] == case]
        for key, label in (("p_true", "TRUE"), ("p_false", "FALSE"), ("p_unknown", "UNKNOWN")):
            series[f"{case} {label}"] = mean_curve(chosen, key)
    line_plot(figure_dir / "ab_three_way.png", series, f"{DISPLAY[model_id]} label tendency", "Three-way probability")
    line_plot(
        figure_dir / "margin_true_unknown.png",
        {"A": mean_curve([row for row in rows if row["case_type"] == "A"], "margin_true_unknown"),
         "B": mean_curve([row for row in rows if row["case_type"] == "B"], "margin_true_unknown")},
        f"{DISPLAY[model_id]} TRUE−UNKNOWN margin",
        "Logit margin",
    )
    line_plot(
        figure_dir / "a_true_b_unknown.png",
        {
            "A p(TRUE)": mean_curve([row for row in rows if row["case_type"] == "A"], "p_true"),
            "B p(UNKNOWN)": mean_curve([row for row in rows if row["case_type"] == "B"], "p_unknown"),
        },
        f"{DISPLAY[model_id]} A TRUE vs B UNKNOWN",
        "Three-way probability",
    )
    class_series = {}
    for case in ("A", "B"):
        chosen = [row for row in rows if row["case_type"] == case]
        by_layer: dict[int, list[str]] = defaultdict(list)
        for row in chosen:
            winner = max(("TRUE", "FALSE", "UNKNOWN"), key=lambda name: row[{"TRUE": "p_true", "FALSE": "p_false", "UNKNOWN": "p_unknown"}[name]])
            by_layer[int(row["layer"])].append(winner)
        for name in ("TRUE", "FALSE", "UNKNOWN"):
            class_series[f"{case} {name}"] = [
                sum(item == name for item in by_layer[layer]) / len(by_layer[layer]) for layer in sorted(by_layer)
            ]
    line_plot(figure_dir / "predicted_class.png", class_series, f"{DISPLAY[model_id]} argmax class", "Fraction")


def residual_pairs(model_id: str) -> tuple[list[str], dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    roles: list[str] | None = None
    vectors: dict[str, dict[str, np.ndarray]] = {"A": {}, "B": {}}
    present: dict[str, dict[str, np.ndarray]] = {"A": {}, "B": {}}
    for folder in samples_of(model_id):
        prediction = load_json(folder / "prediction.json")
        path = folder / "residual.npz"
        if not path.is_file():
            continue
        payload = np.load(path)
        if roles is None:
            roles = [str(item) for item in payload["roles"]]
        vectors[prediction["case_type"]][prediction["family_id"]] = payload["vectors"]
        present[prediction["case_type"]][prediction["family_id"]] = payload["present"]
    return roles or [], vectors, present


def write_residual(model_id: str) -> dict[str, Any]:
    roles, vectors, present = residual_pairs(model_id)
    if not roles:
        return {"available": False}
    families = sorted(set(vectors["A"]) & set(vectors["B"]))
    role_index = {role: index for index, role in enumerate(roles)}
    layers = vectors["A"][families[0]].shape[0] if families else 0
    cosine = np.full((layers, len(roles)), np.nan)
    distance = np.full((layers, len(roles)), np.nan)
    records = []
    for layer in range(layers):
        for role, index in role_index.items():
            l2_values = []
            cosine_values = []
            family_ids = []
            for family_id in families:
                if not present["A"][family_id][layer, index] or not present["B"][family_id][layer, index]:
                    continue
                diff = paired_difference(
                    torch.tensor(vectors["B"][family_id][layer, index].astype("float32")),
                    torch.tensor(vectors["A"][family_id][layer, index].astype("float32")),
                )
                l2_values.append(diff["l2_distance"])
                cosine_values.append(diff["cosine_distance"])
                family_ids.append(family_id)
            if not l2_values:
                continue
            cosine[layer, index] = sum(cosine_values) / len(cosine_values)
            distance[layer, index] = sum(l2_values) / len(l2_values)
            summary = family_bootstrap(l2_values, family_ids, seed=20261122, replicates=1000)
            records.append({"model_id": model_id, "layer": layer, "role": role, "n_families": len(family_ids), **summary, "mean_cosine_distance": float(cosine[layer, index])})
    folder = ROOT / "outputs" / "residual"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model_id}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    figure_dir = ROOT / "outputs" / "figures" / model_id
    figure_dir.mkdir(parents=True, exist_ok=True)
    heatmap(figure_dir / "residual_cosine_distance.png", np.nan_to_num(cosine).tolist(), f"{DISPLAY[model_id]} cosine distance")
    heatmap(figure_dir / "residual_l2_distance.png", np.nan_to_num(distance).tolist(), f"{DISPLAY[model_id]} L2 distance")
    curves = {}
    for role in ("fact_negation", "fact_predicate", "rule_left_negation", "rule_operator", "query_predicate", "final"):
        if role in role_index:
            curves[role] = [None if math.isnan(value) else value for value in cosine[:, role_index[role]]]
            curves[role] = [0.0 if value is None else value for value in curves[role]]
    line_plot(figure_dir / "residual_role_curves.png", curves, f"{DISPLAY[model_id]} A/B cosine distance", "Cosine distance")
    binding_rows = []
    for case in ("A", "B"):
        by_layer: dict[str, list[list[float]]] = defaultdict(list)
        for family_id, array in vectors[case].items():
            for layer in range(layers):
                named = {}
                mask = present[case][family_id][layer]
                for role, index in role_index.items():
                    if role != "final" and mask[index]:
                        named[role] = torch.tensor(array[layer, index].astype("float32"))
                for item in binding_table(named):
                    by_layer[f"{item['source']}->{item['target']}"].append([layer, float(item["cosine_similarity"]), family_id])
        for pair, triples in by_layer.items():
            for layer in range(layers):
                values = [value for item_layer, value, _family in triples if item_layer == layer]
                ids = [family for item_layer, _value, family in triples if item_layer == layer]
                if not values:
                    continue
                binding_rows.append(
                    {
                        "model_id": model_id,
                        "case_type": case,
                        "layer": layer,
                        "pair": pair,
                        "mean": sum(values) / len(values),
                        **family_bootstrap(values, ids, seed=20261122, replicates=1000),
                    }
                )
    (ROOT / "outputs" / "individual_binding" / f"{model_id}.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "individual_binding" / f"{model_id}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in binding_rows),
        encoding="utf-8",
    )
    bind_series = {}
    for case in ("A", "B"):
        for pair in ("fact_individual->rule_left_individual", "rule_right_individual->query_individual"):
            chosen = [row for row in binding_rows if row["case_type"] == case and row["pair"] == pair]
            bind_series[f"{case} {pair}"] = [row["mean"] for row in sorted(chosen, key=lambda item: item["layer"])]
    if bind_series:
        line_plot(figure_dir / "individual_binding.png", bind_series, f"{DISPLAY[model_id]} individual cosine", "Cosine")
    final_index = role_index.get("final")
    if final_index is not None:
        line_plot(
            figure_dir / "final_position_ab.png",
            {"final cosine distance": [0.0 if math.isnan(value) else value for value in cosine[:, final_index]]},
            f"{DISPLAY[model_id]} final position",
            "Cosine distance",
        )
    return {"available": True, "families": len(families), "roles": roles}


def write_attention(model_id: str, pred_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = {row["sample_id"]: row for row in pred_rows}
    flat = []
    for folder in samples_of(model_id):
        path = folder / "attention.json"
        if not path.is_file():
            continue
        meta = grouped[folder.name]
        for item in load_json(path):
            if item["mass"] is None:
                continue
            flat.append({**item, "sample_id": meta["sample_id"], "family_id": meta["family_id"], "case_type": meta["case_type"], "model_id": model_id, "b_class": meta["b_class"]})
    folder = ROOT / "outputs" / "attention"
    folder.mkdir(parents=True, exist_ok=True)
    if not flat:
        return {"available": False, "rows": 0}
    stats_path = folder / f"{model_id}_stats.csv"
    with stats_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    by_layer = []
    by_head = []
    buckets: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    heads: dict[tuple, list[float]] = defaultdict(list)
    for row in flat:
        buckets[(row["direction"], row["case_type"], row["layer"])].append((row["mass"], row["family_id"]))
        heads[(row["direction"], row["case_type"], row["layer"], row["head"])].append(row["mass"])
    for key, values in sorted(buckets.items()):
        masses = [item[0] for item in values]
        ids = [item[1] for item in values]
        summary = family_bootstrap(masses, ids, seed=20261122, replicates=1000)
        ordered = sorted(masses)
        by_layer.append(
            {
                "model_id": model_id,
                "direction": key[0],
                "case_type": key[1],
                "layer": key[2],
                "median": ordered[len(ordered) // 2],
                "std": float(np.std(masses)),
                **summary,
            }
        )
    for key, masses in sorted(heads.items()):
        by_head.append(
            {
                "model_id": model_id,
                "direction": key[0],
                "case_type": key[1],
                "layer": key[2],
                "head": key[3],
                "mean": sum(masses) / len(masses),
            }
        )
    layer_path = folder / f"{model_id}_by_layer.csv"
    with layer_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_layer[0]))
        writer.writeheader()
        writer.writerows(by_layer)
    head_path = folder / f"{model_id}_by_head.csv"
    with head_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_head[0]))
        writer.writeheader()
        writer.writerows(by_head)
    figure_dir = ROOT / "outputs" / "figures" / model_id
    directions = ["fact_to_rule", "rule_to_query", "query_to_rule", "query_to_fact", "final_to_fact", "final_to_rule", "final_to_query"]
    matrix = []
    for direction in directions:
        matrix.append(
            [
                next((row["mean"] for row in by_layer if row["direction"] == direction and row["case_type"] == "B" and row["layer"] == layer), 0.0)
                for layer in sorted({row["layer"] for row in by_layer})
            ]
        )
    if matrix and matrix[0]:
        heatmap(figure_dir / "attention_span_heatmap.png", matrix, f"{DISPLAY[model_id]} B attention mass")
    comparison = {}
    for case in ("A", "B"):
        chosen = [row for row in by_layer if row["direction"] == "final_to_fact" and row["case_type"] == case]
        comparison[case] = [row["mean"] for row in sorted(chosen, key=lambda item: item["layer"])]
    if any(comparison.values()):
        line_plot(figure_dir / "attention_AB_comparison.png", comparison, f"{DISPLAY[model_id]} final→fact", "Attention mass")
    focus = {}
    for direction in ("final_to_fact_negation", "final_to_rule_left_negation", "final_to_rule_right_predicate"):
        chosen = [row for row in by_layer if row["direction"] == direction and row["case_type"] == "B"]
        focus[direction] = [row["mean"] for row in sorted(chosen, key=lambda item: item["layer"])]
    if any(focus.values()):
        line_plot(figure_dir / "attention_negation_focus.png", focus, f"{DISPLAY[model_id]} B negation focus", "Attention mass")
    return {"available": True, "rows": len(flat), "by_layer": by_layer}


def case_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for case in ("A", "B"):
        chosen = [row for row in rows if row["case_type"] == case]
        labels = defaultdict(int)
        for row in chosen:
            labels[row["predicted_label"]] += 1
        counts[case] = {"n": len(chosen), **labels, "correct": sum(row["predicted_label"] == row["gold_label"] for row in chosen)}
    return counts


def b_compare(model_id: str, pred_rows: list[dict[str, Any]], lens: list[dict[str, Any]]) -> dict[str, Any]:
    groups = split_b(pred_rows)
    summary = {name: len(rows) for name, rows in groups.items()}
    curves = {}
    for name, members in groups.items():
        ids = {row["sample_id"] for row in members}
        chosen = [row for row in lens if row["sample_id"] in ids]
        if not chosen:
            continue
        curves[name] = {
            "p_unknown": mean_curve(chosen, "p_unknown"),
            "p_true": mean_curve(chosen, "p_true"),
            "margin_true_unknown": mean_curve(chosen, "margin_true_unknown"),
        }
    if curves:
        line_plot(
            ROOT / "outputs" / "figures" / model_id / "b_outcome_margin.png",
            {name: item["margin_true_unknown"] for name, item in curves.items()},
            f"{DISPLAY[model_id]} B outcome margin",
            "TRUE−UNKNOWN",
        )
    return {"counts": summary, "has_both": summary.get("correct", 0) > 0 and summary.get("incorrect", 0) > 0}


def fmt_counts(counts: dict[str, dict[str, int]]) -> str:
    lines = []
    for case, item in counts.items():
        parts = ", ".join(f"{key} {value}" for key, value in item.items() if key not in {"n", "correct"})
        lines.append(f"- {case}: {item['correct']}/{item['n']} 与金标一致。预测分布：{parts}。")
    return "\n".join(lines)


def mechanism_notes(lens_by_model: dict[str, list[dict[str, Any]]]) -> list[str]:
    lines = ["## 机制读数", ""]
    lines.append("4B 和 9B 的默认 attention 是 sdpa。各抽 4 条，eager 与 sdpa 的生成文本一致，4/4。正式标签来自 sdpa 生成。attention 权重来自另一次 eager 前向，因为 sdpa 不返回权重。residual 来自 sdpa 的 block 输出。")
    lines.append("8 个 full attention 层下标是 3、7、11、15、19、23、27、31。其余 24 层是 linear attention，没有 attention 矩阵。")
    lines.append("Fact→Rule 和 Rule→Query 的 attention mass 为 0，因为规则在事实之后、查询在规则之后，因果掩码不允许看未来 token。能读的方向是后面的位置看前面。")
    for model_id, rows in lens_by_model.items():
        if not rows:
            continue
        b_last = [row for row in rows if row["case_type"] == "B" and row["layer"] == 31]
        a_last = [row for row in rows if row["case_type"] == "A" and row["layer"] == 31]
        if not b_last:
            continue
        lines.append(
            f"{DISPLAY[model_id]} 最后一层：A 的三类概率里 TRUE 均值 {sum(row['p_true'] for row in a_last)/len(a_last):.3f}；"
            f"B 的 TRUE 均值 {sum(row['p_true'] for row in b_last)/len(b_last):.3f}，UNKNOWN 均值 {sum(row['p_unknown'] for row in b_last)/len(b_last):.3f}，"
            f"TRUE−UNKNOWN margin 均值 {sum(row['margin_true_unknown'] for row in b_last)/len(b_last):.3f}。"
        )
    lines.append("4B 的 A 和 B 在前 20 层几乎一起摆动，中间层三类概率偏向 UNKNOWN，第 23 层两边都转到 TRUE。最后一层 B 的 margin 仍为正。")
    lines.append("9B 的 B 在第 27 层均值转到 UNKNOWN，最后一层又回到 TRUE。这是层间读数，不是决策已经在第 27 层完成。")
    lines.append("A 没有事实否定 span，所以事实极性的 A/B 向量差只在两边都存在的角色上计算。最后一层余弦距离最大的是事实谓词，规则和查询位置更接近。")
    lines.append("这 50 个家族里没有模型把 B 答成 UNKNOWN，正确 B 与错误 B 的对照没有正确组。9B 有 2 条 B 答成 FALSE，家族是 f000264 和 f000265，数量太少，不单独做机制结论。")
    lines.append("")
    return lines


def write_report() -> None:
    rows_by_model = {model_id: predictions(model_id) for model_id in MODELS}
    write_generation(rows_by_model)
    lens_by_model = {}
    attention = {}
    residual = {}
    outcome = {}
    for model_id, rows in rows_by_model.items():
        lens = lens_rows(model_id)
        lens_by_model[model_id] = lens
        if lens:
            write_lens(model_id, lens)
        residual[model_id] = write_residual(model_id) if any((folder / "residual.npz").is_file() for folder in samples_of(model_id)) else {"available": False}
        attention[model_id] = write_attention(model_id, rows)
        outcome[model_id] = b_compare(model_id, rows, lens) if lens else {"counts": {}, "has_both": False}
    figure_dir = ROOT / "outputs" / "figures"
    comparison = {}
    for model_id, rows in lens_by_model.items():
        chosen = [row for row in rows if row["case_type"] == "B"]
        if chosen:
            comparison[DISPLAY[model_id]] = mean_curve(chosen, "margin_true_unknown")
    if comparison:
        line_plot(figure_dir / "three_model_b_margin.png", comparison, "B TRUE−UNKNOWN margin", "Logit margin")
    lines = [
        "# 正式运行结果",
        "",
        "生成配置：prompt v3.0，greedy，do_sample false，max_new_tokens 8，enable_thinking false。",
        "Logit Lens 使用每个 block 输出，再过最终 RMSNorm（含 1+weight）和 lm_head。主分数是无前导空格的 TRUE、FALSE、UNKNOWN 单 token，三类之间做归一化。",
        "这是诊断读数，不是模型的最终决定，也不是因果结论。",
        "",
        "## 生成",
        "",
    ]
    for model_id, rows in rows_by_model.items():
        if not rows:
            lines.append(f"### {DISPLAY[model_id]}\n\n没有预测结果。\n")
            continue
        correct = sum(row["predicted_label"] == row["gold_label"] for row in rows)
        lines.append(f"### {DISPLAY[model_id]}\n")
        lines.append(f"{correct}/{len(rows)} 与金标一致。单位是这 50 个家族里的样本，不是总体准确率。")
        lines.append(fmt_counts(case_counts(rows)))
        counts = outcome[model_id]["counts"]
        b_rows = [row for row in rows if row["case_type"] == "B"]
        b_correct = sum(classify_b(row["predicted_label"]) == "correct" for row in b_rows)
        b_incorrect = sum(classify_b(row["predicted_label"]) == "incorrect" for row in b_rows)
        b_invalid = sum(classify_b(row["predicted_label"]) == "invalid" for row in b_rows)
        lines.append(f"B 组：正确 {b_correct}，错误 {b_incorrect}，无效 {b_invalid}。")
        if model_id == "qwen38-27b":
            lines.append("27B 只做了生成和 tokenizer 对齐。当前 GGUF 服务不提供 residual 和 attention。")
        elif not outcome[model_id]["has_both"]:
            lines.append("正确 B 与错误 B 没有同时出现，组间机制比较不做差异结论。")
        else:
            lines.append("正确 B 与错误 B 的 TRUE−UNKNOWN margin 曲线已分开绘制。样本只有 50 个家族，曲线差异是描述性的。")
        lines.append("")
    lines.extend(mechanism_notes(lens_by_model))
    lines.extend(
        [
            "## 读图时的限制",
            "",
            "A/B 按语义 span 对齐。否定号、个体和析取符经常与相邻字符共用 token，hidden state 里包含这些相邻字符。",
            "linear attention 层没有 attention 矩阵。attention 只来自 8 个 full attention 层；如果默认实现不返回权重，则这些层使用 eager，并在 manifest 里记录了它和默认生成是否一致。",
            "跨模型只比较归一化后的 margin、距离和 attention mass。",
            "高余弦相似度只表示向量接近。attention mass 只表示权重质量。",
            "",
        ]
    )
    report = ROOT / "reports" / "formal_results.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report}", flush=True)

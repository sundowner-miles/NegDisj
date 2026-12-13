"""Cumulative Attention Ablation (adapted) on Qwen3.5-9B.

Same test set, prompt, and intervention as the Qwen3.5-4B run. The 9B model
has the same 32-layer mix of gated-delta linear attention and softmax full
attention, so the adapted definition is unchanged.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

from negpilot.probe import cumulative_sink as shared

ROOT = Path(__file__).resolve().parents[3]
MODEL = "/root/autodl-tmp/models/Qwen/Qwen3.5-9B"
SCORED = ROOT / "pilot_runs/negdisj-fact-first-8case-prop-v33/qwen35-9b-formal/scored.jsonl"
OUT = ROOT / "results/cumulative_sink_qwen35_9b"
FIG = ROOT / "figures/cumulative_sink_qwen35_9b"
REPORT = ROOT / "reports/cumulative_attention_sink_qwen35_9b_report.md"
N_LAYERS = 32
FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def bind_shared() -> None:
    shared.MODEL = MODEL
    shared.SCORED = SCORED
    shared.OUT = OUT
    shared.FIG = FIG
    shared.REPORT = REPORT
    shared.N_LAYERS = N_LAYERS
    shared.FULL_LAYERS = FULL_LAYERS
    shared.LAYER_KIND_OTHER = "linear"


def write_report(payload: dict) -> None:
    base = payload["baseline"]
    sink = payload["curves"]["sink"]
    control = payload["curves"]["control"]
    best = max(sink, key=lambda row: row["recall_unknown"])
    best_control = max(control, key=lambda row: row["recall_unknown"])
    positive = [row for row in sink if row["delta_u_ci_low"] > 0]
    positive_bh = [row for row in sink if row["delta_u_ci_low"] > 0 and row["p_bh"] < 0.05]
    band = shared._longest_band([row["delta_u_ci_low"] > 0 for row in sink])
    control_same = best_control["recall_unknown"] >= best["recall_unknown"] - 0.02
    true_drop = base["recall"]["TRUE"] - best["recall_true"]
    false_drop = base["recall"]["FALSE"] - best["recall_false"]
    if not positive:
        grade = "不支持假设"
        grade_reason = "没有任何起始层的 family bootstrap 95% 区间把 ΔUNKNOWN Recall 放在 0 以上。"
    elif not (positive_bh and band[1] - band[0] >= 2 and not control_same):
        grade = "部分支持假设"
        grade_reason = "出现过高于基线的层，但连续区间、BH 校正和中点对照不能同时把结果收成特异的后期 Attention 干扰。"
    elif true_drop >= 0.05 or false_drop >= 0.05:
        grade = "部分支持假设"
        grade_reason = "UNKNOWN Recall 有连续恢复，但同一起始层上 TRUE 或 FALSE Recall 下降至少 0.05。"
    else:
        grade = "支持假设"
        grade_reason = "连续起始层的校正后区间高于基线，中点对照没有同样恢复，TRUE/FALSE Recall 下降小于 0.05。"

    lines = [
        "# Cumulative Attention Ablation (adapted) — Qwen3.5-9B",
        "",
        "## 1. 实验目的",
        "",
        "与 Qwen3.5-4B / Gemma3-4B 相同：检验中间层是否已有 UNKNOWN 相关信息，而后期 Attention 计算削弱了它向 UNKNOWN 输出的转化。操作对应 Zhou et al. 2026 §4.2，但因 9B 含 gated-delta linear 层，命名为 Cumulative Attention Ablation (adapted)。",
        "",
        "## 2. 方法",
        "",
        "模型是 Qwen3.5-9B，bfloat16。提示词 v3.3 fact-first，析取数据与种子 20261208 的 60 个 test families（480 条）不变。解码是单条 `generate`、greedy、`enable_thinking=False`、`max_new_tokens=1`。基线必须与 `qwen35-9b-formal/scored.jsonl` 的 480 条预测逐条一致。",
        "",
        f"层结构与 4B 相同：{N_LAYERS} 层，full attention 在 {', '.join(map(str, FULL_LAYERS))}，其余为 linear attention。Full 层限制最后 prompt token 只看句首与自身；linear 层对 `[允许位置, 最后 token]` 重算 mixer。对照允许位置为 `seq_len // 2`。",
        "",
        "Family bootstrap 1000 次，种子 20261208；BH 在 32 个 sink 起始层内校正。",
        "",
        "## 3. 实验有效性",
        "",
        "基线 480 / 480 对齐官方预测。命中数为 `480 × (32 − i)`。权重指纹运行前后相同。中点位置对照是控制干预。",
        "",
        "## 4. 实验结果",
        "",
        f"基线：Overall {shared._fmt(base['accuracy'])}，TRUE {shared._fmt(base['recall']['TRUE'])}，FALSE {shared._fmt(base['recall']['FALSE'])}，UNKNOWN {shared._fmt(base['recall']['UNKNOWN'])}，Macro-F1 {shared._fmt(base['macro_f1'])}。无效输出 {base['invalid']}。U→T {shared._fmt(base['unknown_to_true'])}，U→F {shared._fmt(base['unknown_to_false'])}，U→U {shared._fmt(base['unknown_to_unknown'])}。",
        "",
        shared._confusion_markdown(base["confusion"]),
        "",
        f"Sink 最高 UNKNOWN Recall 在起始层 {best['start_layer']}，Recall {shared._fmt(best['recall_unknown'])}，Δ {shared._fmt(best['delta_unknown'])}，95% 区间 [{shared._fmt(best['delta_u_ci_low'])}, {shared._fmt(best['delta_u_ci_high'])}]，BH p {best['p_bh']:.4f}。该层 TRUE {shared._fmt(best['recall_true'])}，FALSE {shared._fmt(best['recall_false'])}，Macro-F1 {shared._fmt(best['macro_f1'])}。",
        "",
        f"区间整体高于 0 的起始层有 {len(positive)} 个；BH p < 0.05 的有 {len(positive_bh)} 个。最长连续段是 {band[0]} 到 {band[1]}。" if positive else "没有任何起始层的 ΔUNKNOWN Recall 区间整体高于 0。",
        "",
        f"中点对照最高在起始层 {best_control['start_layer']}，UNKNOWN Recall {shared._fmt(best_control['recall_unknown'])}，Δ {shared._fmt(best_control['delta_unknown'])}，区间 [{shared._fmt(best_control['delta_u_ci_low'])}, {shared._fmt(best_control['delta_u_ci_high'])}]。",
        "",
        "| 起始层 | 干预层数 | Acc | TRUE | FALSE | UNKNOWN | ΔU | ΔU 区间 | Macro-F1 | U→T | U→F | U→U | BH p |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in sink:
        lines.append(
            f"| {row['start_layer']} | {row['n_layers_sunk']} | {shared._fmt(row['accuracy'])} | {shared._fmt(row['recall_true'])} | {shared._fmt(row['recall_false'])} | {shared._fmt(row['recall_unknown'])} | {shared._fmt(row['delta_unknown'])} | [{shared._fmt(row['delta_u_ci_low'])}, {shared._fmt(row['delta_u_ci_high'])}] | {shared._fmt(row['macro_f1'])} | {shared._fmt(row['unknown_to_true'])} | {shared._fmt(row['unknown_to_false'])} | {shared._fmt(row['unknown_to_unknown'])} | {row['p_bh']:.4f} |"
        )
    lines.extend([
        "",
        shared._case_line(base, best),
        "",
        "![UNKNOWN Recall](../figures/cumulative_sink_qwen35_9b/fig1_unknown_recall.png)",
        "",
        "![整体指标](../figures/cumulative_sink_qwen35_9b/fig2_overall_metrics.png)",
        "",
        "![UNKNOWN 流向](../figures/cumulative_sink_qwen35_9b/fig3_error_transitions.png)",
        "",
        "![A–H 准确率](../figures/cumulative_sink_qwen35_9b/fig4_abh_group_heatmap.png)",
        "",
        "## 5. 结果解释",
        "",
        shared._answer_questions(base, sink, control, best, best_control, positive, positive_bh, band, true_drop, false_drop),
        "",
        "## 6. 结论分级",
        "",
        f"**{grade}。** {grade_reason}",
        "",
        "## 7. 复现",
        "",
        "配置在 `results/cumulative_sink_qwen35_9b/experiment_config.json`。命令：`PYTHONPATH=src OMP_NUM_THREADS=4 python -m negpilot.probe.cumulative_sink_qwen35_9b`。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def retitle_figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = json.loads((OUT / "baseline_metrics.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((OUT / "sink_layer_all_metrics.csv").open(encoding="utf-8")))
    case_rows = list(csv.DictReader((OUT / "case_metrics.csv").open(encoding="utf-8")))
    curves = {"sink": [], "control": []}
    for condition in ("sink", "control"):
        for start in range(N_LAYERS):
            metric = next(row for row in rows if row["condition"] == condition and int(row["start_layer"]) == start)
            case = {}
            for case_name in shared.CASES:
                item = next(row for row in case_rows if row["condition"] == condition and int(row["start_layer"]) == start and row["case_type"] == case_name)
                case[case_name] = {
                    "n": int(item["n"]),
                    "gold": item["gold"],
                    "accuracy": float(item["accuracy"]),
                    "unknown_recall": None if item["unknown_recall"] == "" else float(item["unknown_recall"]),
                }
            curves[condition].append({
                "start_layer": start,
                "recall_unknown": float(metric["recall_unknown"]),
                "acc_u_ci_low": float(metric["acc_u_ci_low"]),
                "acc_u_ci_high": float(metric["acc_u_ci_high"]),
                "accuracy": float(metric["accuracy"]),
                "recall_true": float(metric["recall_true"]),
                "recall_false": float(metric["recall_false"]),
                "macro_f1": float(metric["macro_f1"]),
                "unknown_to_true": float(metric["unknown_to_true"]),
                "unknown_to_false": float(metric["unknown_to_false"]),
                "unknown_to_unknown": float(metric["unknown_to_unknown"]),
                "case": case,
            })
    sink = curves["sink"]
    control = curves["control"]
    layers = np.arange(N_LAYERS)
    title_suffix = "Qwen3.5-9B, v3.3 fact-first, disjunction test 60 families"
    FIG.mkdir(parents=True, exist_ok=True)

    def finish(figure, path: Path) -> None:
        figure.tight_layout()
        figure.savefig(path.with_suffix(".png"), dpi=160)
        figure.savefig(path.with_suffix(".pdf"))
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    recall = np.array([row["recall_unknown"] for row in sink])
    low = np.array([row["acc_u_ci_low"] for row in sink])
    high = np.array([row["acc_u_ci_high"] for row in sink])
    axis.plot(layers, recall, color="#0072B2", linewidth=1.8, label="Adapted cumulative ablation")
    axis.fill_between(layers, low, high, color="#0072B2", alpha=0.18, linewidth=0)
    axis.plot(layers, [row["recall_unknown"] for row in control], color="#D55E00", linewidth=1.4, linestyle="--", label="Mid-token control")
    axis.axhline(base["recall"]["UNKNOWN"], color="black", linewidth=0.9, linestyle=":", label="Baseline")
    best = int(np.argmax(recall))
    axis.scatter([best], [recall[best]], color="#0072B2", zorder=3)
    axis.annotate(f"best L{best} {recall[best]:.3f}", (best, recall[best]), textcoords="offset points", xytext=(6, 8), fontsize=8)
    axis.set_xlim(0, N_LAYERS - 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("UNKNOWN recall")
    axis.set_title(f"Cumulative attention ablation\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8)
    finish(figure, FIG / "fig1_unknown_recall")

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    series = {
        "Overall accuracy": [row["accuracy"] for row in sink],
        "TRUE recall": [row["recall_true"] for row in sink],
        "FALSE recall": [row["recall_false"] for row in sink],
        "UNKNOWN recall": [row["recall_unknown"] for row in sink],
        "Macro-F1": [row["macro_f1"] for row in sink],
    }
    colors = ["#000000", "#009E73", "#E69F00", "#0072B2", "#CC79A7"]
    for (name, values), color in zip(series.items(), colors):
        axis.plot(layers, values, color=color, linewidth=1.6, label=name)
    axis.set_xlim(0, N_LAYERS - 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("Score")
    axis.set_title(f"Performance across sink starts\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8, ncol=2)
    finish(figure, FIG / "fig2_overall_metrics")

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    for key, label, color in (
        ("unknown_to_true", "UNKNOWN → TRUE", "#D55E00"),
        ("unknown_to_false", "UNKNOWN → FALSE", "#E69F00"),
        ("unknown_to_unknown", "UNKNOWN → UNKNOWN", "#0072B2"),
    ):
        axis.plot(layers, [row[key] for row in sink], color=color, linewidth=1.6, label=label)
    axis.set_xlim(0, N_LAYERS - 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("Share of gold UNKNOWN")
    axis.set_title(f"Gold UNKNOWN prediction flow\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8)
    finish(figure, FIG / "fig3_error_transitions")

    heat = np.array([[row["case"][case]["accuracy"] for row in sink] for case in shared.CASES])
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    image = axis.imshow(heat, aspect="auto", cmap="coolwarm", vmin=0, vmax=1, interpolation="nearest")
    axis.set_yticks(range(8), [f"{case} n={sink[0]['case'][case]['n']} gold={sink[0]['case'][case]['gold']}" for case in shared.CASES])
    axis.set_xticks(range(0, N_LAYERS, 2))
    axis.set_xlabel("Sink start layer")
    axis.set_title(f"Case accuracy\n{title_suffix}")
    figure.colorbar(image, ax=axis, label="Accuracy")
    finish(figure, FIG / "fig4_abh_group_heatmap")


def main() -> None:
    import sys

    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    bind_shared()
    if command in {"run", "all"}:
        shared.run()
        # rewrite experiment label after shared.run wrote the 4B-oriented name
        config_path = OUT / "experiment_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["experiment"] = "Cumulative Attention Ablation (adapted) — Qwen3.5-9B"
        config["model"] = MODEL
        config["scored_sha256"] = shared.sha256(SCORED)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if command in {"evaluate", "visualize", "report", "all"}:
        payload = shared.evaluate()
        if command in {"visualize", "all"}:
            shared.visualize(payload)
            retitle_figures()
        if command in {"report", "evaluate", "all"}:
            write_report(payload)
            print(json.dumps({"report": str(REPORT)}), flush=True)


if __name__ == "__main__":
    main()

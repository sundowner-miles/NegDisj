"""Chinese reports and PNG charts from scored rows.

These functions do not invent model accuracy. They only format statistics
computed from scored predictions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from negpilot.v2eval.statistics import analyze_criticality, analyze_depth


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_exp2(model_name: str, analysis: dict[str, Any]) -> str:
    overall = analysis["overall"]
    lines = [
        f"# 实验二：否定关键性 — {model_name}",
        "",
        "模型输入只有一份任务说明，外加该样本的论域、知识库和查询。gold 在离线评分时才加入。",
        "CRITICAL 与 DISTRACTOR 的备用事实个体不同。下面的差异是在这一操作化条件下的配对结果。",
        "",
        "## 覆盖",
        "",
        f"计划 {analysis['coverage']['n_planned']} 条，成功推理 {analysis['coverage']['n_success']} 条，"
        f"基础设施失败 {analysis['coverage']['n_failed']} 条，格式无效 {analysis['coverage']['invalid_format']} 条。",
        f"完整 pair {analysis['pairs_complete']}，未能配成对的 pair {analysis['pairs_dropped']}。",
        f"总体准确率见成功样本：CRITICAL {_pct(overall['critical_accuracy'])}，"
        f"DISTRACTOR {_pct(overall['distractor_accuracy'])}，"
        f"差距（DISTRACTOR − CRITICAL）{_pct(overall['gap_distractor_minus_critical'])}。",
        f"McNemar 双侧 p={_num(overall['mcnemar']['p_value'])}，不一致 pair {overall['discordant_pairs']}。",
        f"配对差 95% 区间 {_fmt_ci(overall['difference_ci95'])}。",
        "",
        "## 八个分层",
        "",
        "| 分层 | pair 数 | CRITICAL | DISTRACTOR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in analysis["strata"].items():
        lines.append(
            f"| {name} | {row['n_pairs']} | {_pct(row['critical_accuracy'])} | {_pct(row['distractor_accuracy'])} |"
        )
    lines.extend(["", "## 计划内的子组比较", "", "| 比较 | pair 数 | 差距 | p | Holm p |", "| --- | ---: | ---: | ---: | ---: |"])
    for name, row in analysis["contrasts"].items():
        holm = analysis["holm"][name]["p_holm"]
        lines.append(
            f"| {name} | {row['n_pairs']} | {_pct(row['gap_distractor_minus_critical'])} | "
            f"{_num(row['mcnemar']['p_value'])} | {_num(holm)} |"
        )
    transition = overall["transition"]
    lines.extend(
        [
            "",
            "## 配对转移",
            "",
            f"两者都对 {transition['critical_correct_distractor_correct']}，"
            f"只有 CRITICAL 对 {transition['critical_correct_distractor_wrong']}，"
            f"只有 DISTRACTOR 对 {transition['critical_wrong_distractor_correct']}，"
            f"两者都错 {transition['critical_wrong_distractor_wrong']}。",
            "",
            "格式无效的成功回复按错误计入准确率，并已单独计入格式无效条数。基础设施失败不进入准确率分母。",
            "",
        ]
    )
    return "\n".join(lines)


def render_exp4(model_name: str, analysis: dict[str, Any]) -> str:
    cochran = analysis["cochran_q"] or {}
    lines = [
        f"# 实验四：推理深度 — {model_name}",
        "",
        "每个 triplet 的三个深度是重复测量。配对检验以 triplet 为单位。",
        "相关前提数随深度增加。如果 `relevant_premise_bound_to_depth` 为真，深度差异同时对应前提数量差异。",
        "",
        "## 覆盖",
        "",
        f"计划 {analysis['coverage']['n_planned']} 条，成功推理 {analysis['coverage']['n_success']} 条，"
        f"基础设施失败 {analysis['coverage']['n_failed']} 条。",
        f"完整 triplet {analysis['triplets_complete']}，未配齐的 triplet {analysis['triplets_dropped']}。",
        "",
        "## 三个深度",
        "",
        "| 深度 | n | 准确率 | 格式无效 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for depth in ("1", "3", "5"):
        lines.append(
            f"| {depth} | {analysis['depth_n'][depth]} | {_pct(analysis['depth_accuracy'][depth])} | "
            f"{analysis['invalid_by_depth'][depth]} |"
        )
    lines.extend(
        [
            "",
            f"Cochran's Q={_num(cochran.get('Q'))}，df={cochran.get('df', '—')}，p={_num(cochran.get('p_value'))}，"
            f"triplet 数 {cochran.get('n_blocks', 0)}。",
            "",
            "## 两两比较",
            "",
            "| 比较 | 低对高对 | 低对高错 | 低错高对 | 两者都错 | 变化 | p | Holm p |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in analysis["pairwise"].items():
        lines.append(
            f"| {name} | {row['low_correct_high_correct']} | {row['low_correct_high_wrong']} | "
            f"{row['low_wrong_high_correct']} | {row['low_wrong_high_wrong']} | "
            f"{_pct(row['change_high_minus_low'])} | {_num(row['mcnemar']['p_value'])} | "
            f"{_num(analysis['holm'][name]['p_holm'])} |"
        )
    confounds = analysis["confounds"]
    lines.extend(
        [
            "",
            f"相关前提是否与深度一一对应：{confounds['relevant_premise_bound_to_depth']}。",
            "",
            "标签和极性的深度准确率：",
            "",
        ]
    )
    for group_name, group in (("标签", analysis["by_label"]), ("极性", analysis["by_polarity"])):
        for name, row in group.items():
            lines.append(
                f"- {group_name} {name}：n={row['n_triplets']}，"
                f"深度 1/3/5 = {_pct(row['depth_1'])} / {_pct(row['depth_3'])} / {_pct(row['depth_5'])}"
            )
    lines.append("")
    return "\n".join(lines)


def render_combined(exp2_by_model: dict[str, dict[str, Any]], exp4_by_model: dict[str, dict[str, Any]], comparisons: list[dict[str, Any]]) -> str:
    lines = [
        "# 实验二与实验四",
        "",
        "本报告只汇总已经评分的运行。没有预测文件的模型不出现在这里。",
        "两个模型的比较是同一批样本上的配对观察，不是参数规模的因果结论。",
        "",
    ]
    for item in comparisons:
        lines.append(
            f"- {item['experiment']} {item['left']} vs {item['right']}：n={item['result']['n']}，"
            f"准确率 {_pct(item['result']['left_accuracy'])} vs {_pct(item['result']['right_accuracy'])}，"
            f"差 {_pct(item['result']['difference_right_minus_left'])}，"
            f"McNemar p={_num(item['result']['mcnemar']['p_value'])}。"
        )
    lines.append("")
    lines.append(f"实验二已评分模型：{', '.join(exp2_by_model) or '无'}。")
    lines.append(f"实验四已评分模型：{', '.join(exp4_by_model) or '无'}。")
    lines.append("")
    return "\n".join(lines)


def _fmt_ci(payload: dict[str, Any]) -> str:
    interval = payload.get("ci95") if isinstance(payload, dict) else None
    if not interval:
        return "—"
    return f"[{interval[0] * 100:.1f}%, {interval[1] * 100:.1f}%]"


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def write_exp2_charts(directory: Path, model_name: str, analysis: dict[str, Any]) -> None:
    plt = _matplotlib()
    directory.mkdir(parents=True, exist_ok=True)
    overall = analysis["overall"]
    figure, axis = plt.subplots(figsize=(6, 4))
    labels = ["CRITICAL", "DISTRACTOR"]
    values = [overall["critical_accuracy"] or 0, overall["distractor_accuracy"] or 0]
    axis.bar(labels, values)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Accuracy")
    axis.set_title(f"{model_name} criticality accuracy (n={overall['n_pairs']} pairs)")
    figure.tight_layout()
    figure.savefig(directory / "criticality_accuracy.png", dpi=120)
    plt.close(figure)

    strata = list(analysis["strata"])
    if strata:
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar(range(len(strata)), [analysis["strata"][name]["critical_accuracy"] or 0 for name in strata])
        axis.set_xticks(range(len(strata)), strata, rotation=45, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("CRITICAL accuracy")
        axis.set_title(f"{model_name} eight strata (pair n shown in the report)")
        figure.tight_layout()
        figure.savefig(directory / "strata_critical_accuracy.png", dpi=120)
        plt.close(figure)

    transition = overall["transition"]
    figure, axis = plt.subplots(figsize=(5, 4))
    matrix = [
        [transition["critical_correct_distractor_correct"], transition["critical_correct_distractor_wrong"]],
        [transition["critical_wrong_distractor_correct"], transition["critical_wrong_distractor_wrong"]],
    ]
    image = axis.imshow(matrix)
    axis.set_xticks([0, 1], ["distractor correct", "distractor wrong"])
    axis.set_yticks([0, 1], ["critical correct", "critical wrong"])
    axis.set_title(f"{model_name} paired outcomes (n={overall['n_pairs']})")
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(column_index, row_index, str(value), ha="center", va="center")
    figure.colorbar(image)
    figure.tight_layout()
    figure.savefig(directory / "paired_transition.png", dpi=120)
    plt.close(figure)


def write_exp4_charts(directory: Path, model_name: str, analysis: dict[str, Any]) -> None:
    plt = _matplotlib()
    directory.mkdir(parents=True, exist_ok=True)
    depths = [1, 3, 5]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(depths, [analysis["depth_accuracy"][str(depth)] or 0 for depth in depths], marker="o")
    axis.set_xticks(depths)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Proof depth (rule applications)")
    axis.set_ylabel("Accuracy")
    axis.set_title(f"{model_name} depth accuracy (n={analysis['triplets_complete']} triplets)")
    figure.tight_layout()
    figure.savefig(directory / "depth_accuracy.png", dpi=120)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    for name, style in (("TRUE", "-"), ("FALSE", "--")):
        row = analysis["by_label"].get(name)
        if row is None:
            continue
        axis.plot(depths, [row["depth_1"] or 0, row["depth_3"] or 0, row["depth_5"] or 0], linestyle=style, marker="o", label=f"{name} n={row['n_triplets']}")
    axis.set_xticks(depths)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Proof depth (rule applications)")
    axis.set_ylabel("Accuracy")
    axis.legend()
    axis.set_title(f"{model_name} depth by gold label")
    figure.tight_layout()
    figure.savefig(directory / "depth_by_label.png", dpi=120)
    plt.close(figure)


def write_model_comparison_chart(path: Path, title: str, left_name: str, right_name: str, labels: list[str], left_values: list[float], right_values: list[float]) -> None:
    plt = _matplotlib()
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = list(range(len(labels)))
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar([item - 0.15 for item in positions], left_values, width=0.3, label=left_name)
    axis.bar([item + 0.15 for item in positions], right_values, width=0.3, label=right_name)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Accuracy")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def analyze_scored(experiment: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if experiment == "exp2":
        return analyze_criticality(rows)
    if experiment == "exp4":
        return analyze_depth(rows)
    raise ValueError(experiment)

"""Score the rule-first A–H formal families on the three local Qwen models.

Formal only. Gold is joined after the prediction file is complete. The prompt
receives the domain, knowledge base, and query.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from negpilot.evalkit import negdisj_eval as base
from negpilot.evalkit.exp1_surfaces import (
    MAX_NEW_TOKENS,
    MODELS,
    SEED,
    _generate_llama,
    _generate_transformers,
)
from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.score import LABELS
from negpilot.negdisj.rule_first_8case import CASE_ORDER, EXPECTED_LABEL
from negpilot.v2eval.model_adapter import LocalQwen

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/negdisj/rule_first_8case/formal_families300.jsonl"
OUTPUT_ROOT = ROOT / "pilot_runs/negdisj-rule-first-8case-v3"
REPORT_DIR = ROOT / "reports/negdisj_rule_first_8case"
DATASET_NAME = "negdisj-abcdefgh-v1-rule-first"
ORDER_TITLE = "Rule-first"
ORDER_PHRASE = "规则在前、事实在后"
KB_ORDER = "rule_then_fact"
PROMPT_LINE = "提示词是 `v3.0`。"
SCOPE_LINE = "提示只包含论域、知识库和查询。金标在预测文件写完后才对齐。invalid 计为错误。"
REPORT_HEADING = "4B、9B、27B"
DECODE_LINE = "解码是贪心，关闭 thinking，`max_new_tokens=8`。4B 和 9B 是 bfloat16。27B 是 `Qwen3.8-27B-UD-Q4_K_M`。"
GOLD_LINE = "金标分布是 TRUE 600、FALSE 600、UNKNOWN 1200。A/F 为 TRUE，D/G 为 FALSE，B/C/E/H 为 UNKNOWN。"
TITLE_TAG = "v3.0"
N_EXPECTED = 2400
CELL_MAX = 1200
MODEL_COLORS = {
    "qwen35-4b": "#9ecae1",
    "qwen35-9b": "#4292c6",
    "qwen38-27b": "#084594",
}
PREDICTION_COLORS = {
    "TRUE": "#74c476",
    "FALSE": "#fb6a4a",
    "UNKNOWN": "#9e9ac8",
    "invalid_output": "#737373",
}


def _load_formal() -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    rows = read_jsonl(DATA)
    if len(rows) != N_EXPECTED:
        raise ValueError(f"{DATA} has {len(rows)} rows, expected {N_EXPECTED}")
    records = []
    gold = []
    for row in rows:
        if row["case_type"] not in CASE_ORDER or row["label"] != EXPECTED_LABEL[row["case_type"]]:
            raise ValueError(f"{row['sample_id']} has an unexpected case or label")
        if row["surface"] != "formal" or row["kb_order"] != KB_ORDER:
            raise ValueError(f"{row['sample_id']} is not {KB_ORDER} formal")
        records.append({field: row[field] for field in base.PROMPT_FIELDS})
        gold.append(
            {
                "sample_id": row["sample_id"],
                "label": row["label"],
                "case_type": row["case_type"],
                "family_id": row["family_id"],
            }
        )
    prompts = base._prompts(records)
    return records, prompts, gold


def _prepare_base() -> None:
    base.CASES = CASE_ORDER
    base.CELL_MAX = CELL_MAX
    base.OUTPUT_ROOT = OUTPUT_ROOT
    base.REPORT_DIR = REPORT_DIR
    base.DATASET_NAME = DATASET_NAME


def _bar_labels(axis, bars, heights, upper) -> None:
    for bar, height, extra in zip(bars, heights, upper, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height + extra + 0.012,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def write_report(results: list[tuple[dict[str, str], dict[str, Any]]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_slug = {spec["slug"]: (spec, summary) for spec, summary in results}

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    positions = list(range(len(MODELS)))
    heights, lower, upper, colors = [], [], [], []
    for spec in MODELS:
        summary = by_slug[spec["slug"]][1]
        accuracy = summary["accuracy"]
        low, high = summary["accuracy_ci95"]
        heights.append(accuracy)
        lower.append(accuracy - low)
        upper.append(high - accuracy)
        colors.append(MODEL_COLORS[spec["slug"]])
    bars = axis.bar(positions, heights, width=0.62, color=colors, zorder=2)
    axis.errorbar(positions, heights, yerr=[lower, upper], fmt="none", ecolor="#222222", elinewidth=1, capsize=3, zorder=3)
    _bar_labels(axis, bars, heights, upper)
    axis.set_xticks(positions, [spec["display"] for spec in MODELS])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Accuracy")
    axis.set_xlabel("Model")
    axis.set_title(f"{ORDER_TITLE} A–H formal accuracy, {TITLE_TAG}, n=2400\n95% Wilson interval")
    axis.yaxis.grid(True, linestyle=":", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "accuracy_bars.png", dpi=160)
    plt.close(figure)

    n_labels = len(LABELS)
    figure, axes = plt.subplots(1, len(MODELS), figsize=(max(4.0 * len(MODELS), 8.0), 4.4 if n_labels <= 3 else 5.2))
    if len(MODELS) == 1:
        axes = [axes]
    for column_index, spec in enumerate(MODELS):
        summary = by_slug[spec["slug"]][1]
        axis = axes[column_index]
        values = [[summary["confusion"][gold][pred] for pred in LABELS] for gold in LABELS]
        axis.imshow(values, cmap="Blues", vmin=0, vmax=CELL_MAX)
        tick_size = 7 if n_labels > 3 else 8
        axis.set_xticks(range(n_labels), list(LABELS), fontsize=tick_size, rotation=30 if n_labels > 3 else 0)
        axis.set_yticks(range(n_labels), list(LABELS), fontsize=tick_size)
        axis.set_xlabel("Predicted")
        if column_index == 0:
            axis.set_ylabel("Gold")
        axis.set_title(f"{spec['display']}\n{summary['correct']}/{summary['n']}", fontsize=10)
        for gold_index, row in enumerate(values):
            for pred_index, value in enumerate(row):
                axis.text(
                    pred_index,
                    gold_index,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7 if n_labels > 3 else 8,
                    color="white" if value >= CELL_MAX / 2 else "black",
                )
    figure.suptitle(f"{DATASET_NAME} confusion, formal, n=2400")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_overview.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(12.4, 2.2 * len(MODELS) + 6.0), 4.8))
    width = min(0.24, 0.72 / max(len(MODELS), 1))
    case_positions = list(range(len(CASE_ORDER)))
    for index, spec in enumerate(MODELS):
        summary = by_slug[spec["slug"]][1]
        heights = [summary["by_case"][case]["accuracy"] for case in CASE_ORDER]
        offset = (index - (len(MODELS) - 1) / 2) * width
        bars = axis.bar(
            [position + offset for position in case_positions],
            heights,
            width=width,
            color=MODEL_COLORS[spec["slug"]],
            label=spec["display"],
            zorder=2,
        )
        for bar, height in zip(bars, heights, strict=True):
            axis.text(bar.get_x() + bar.get_width() / 2, height + 0.015, f"{height:.2f}", ha="center", va="bottom", fontsize=6)
    axis.set_xticks(case_positions, [f"{case}\n{EXPECTED_LABEL[case]}" for case in CASE_ORDER])
    axis.set_ylim(0, 1.18)
    axis.set_ylabel("Accuracy")
    axis.set_xlabel("Case")
    axis.set_title(f"{ORDER_TITLE} A–H formal accuracy by case, n=300")
    axis.legend(frameon=False, ncol=min(len(MODELS), 5))
    axis.yaxis.grid(True, linestyle=":", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "case_accuracy.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(MODELS), figsize=(max(4.2 * len(MODELS), 8.0), 4.6), sharey=True)
    if len(MODELS) == 1:
        axes = [axes]
    prediction_labels = (*LABELS, "invalid_output")
    for column_index, spec in enumerate(MODELS):
        summary = by_slug[spec["slug"]][1]
        axis = axes[column_index]
        bottoms = [0] * len(CASE_ORDER)
        for label in prediction_labels:
            heights = [summary["by_case"][case]["predictions"].get(label, 0) for case in CASE_ORDER]
            axis.bar(
                case_positions,
                heights,
                bottom=bottoms,
                color=PREDICTION_COLORS[label],
                label=label if column_index == 0 else None,
                width=0.72,
            )
            bottoms = [bottom + height for bottom, height in zip(bottoms, heights, strict=True)]
        axis.set_xticks(case_positions, list(CASE_ORDER))
        axis.set_title(spec["display"])
        axis.set_xlabel("Case")
        if column_index == 0:
            axis.set_ylabel("Predictions")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"{ORDER_TITLE} A–H formal predicted labels, 300 per case")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "case_predictions.png", dpi=160)
    plt.close(figure)

    lines = [
        f"# {DATASET_NAME}：{REPORT_HEADING}",
        "",
        f"数据是 `{DATASET_NAME}` 的 formal：300 个 A–H 家族，{ORDER_PHRASE}，共 2400 条。{PROMPT_LINE}",
        SCOPE_LINE,
        DECODE_LINE,
        GOLD_LINE,
        "",
        "| 模型 | 表面 | n | 正确 | Accuracy | 95% Wilson | Macro-F1 | invalid | 八题全对家族 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for spec, summary in results:
        low, high = summary["accuracy_ci95"]
        families = summary["families"]
        lines.append(
            f"| {spec['display']} | 形式化 | {summary['n']} | {summary['correct']} | {summary['accuracy']:.3f} | "
            f"[{low:.3f}, {high:.3f}] | {summary['macro_f1']:.3f} | {summary['invalid_output']} | "
            f"{families['families_all_correct']}/{families['families']} |"
        )
    header = " | ".join(f"{case} {EXPECTED_LABEL[case]}" for case in CASE_ORDER)
    lines.extend(["", "## 按案例", "", f"| 模型 | {header} |", "| --- | " + " | ".join(["---:"] * len(CASE_ORDER)) + " |"])
    for spec, summary in results:
        cells = " | ".join(
            base._cell(summary["by_case"][case]["correct"], summary["by_case"][case]["n"], summary["by_case"][case]["accuracy"])
            for case in CASE_ORDER
        )
        lines.append(f"| {spec['display']} | {cells} |")
    lines.extend(
        [
            "",
            f"准确率：`{REPORT_DIR.relative_to(ROOT)}/accuracy_bars.png`。案例准确率：`{REPORT_DIR.relative_to(ROOT)}/case_accuracy.png`。",
            f"混淆矩阵：`{REPORT_DIR.relative_to(ROOT)}/confusion_overview.png`。预测分布：`{REPORT_DIR.relative_to(ROOT)}/case_predictions.png`。",
            "误差线是 95% Wilson 区间。混淆矩阵颜色上限按 UNKNOWN 的 1200 条设置。",
            "",
        ]
    )
    (REPORT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.negdisj_rule_first_8case_eval")
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    args = parser.parse_args(argv)
    _prepare_base()
    records, prompts, gold = _load_formal()
    selected = MODELS if args.model == "all" else tuple(item for item in MODELS if item["slug"] == args.model)
    results = []
    for spec in selected:
        server = None
        model = None
        try:
            if spec["backend"] == "transformers":
                model = LocalQwen(
                    {
                        "model_path": spec["model_path"],
                        "do_sample": False,
                        "temperature": 0,
                        "top_p": None,
                        "batch_size": 1,
                        "enable_thinking": False,
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "seed": SEED,
                        "trust_remote_code": False,
                        "device": "cuda",
                        "dtype": "bfloat16",
                    }
                )
                model.load()
                generator = lambda prompt, model=model: _generate_transformers(model, prompt)
            else:
                server = base.LlamaServer(spec["model_path"])
                server.start()
                generator = _generate_llama
            summary = base.run_dataset(spec, "formal", records, prompts, gold, generator)
            results.append((spec, summary))
        finally:
            if model is not None:
                model.close()
            if server is not None:
                server.stop()
    if args.model == "all" and len(results) == len(selected):
        write_report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

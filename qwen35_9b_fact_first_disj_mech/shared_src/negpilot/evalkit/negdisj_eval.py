"""Score the negdisj A–D families on the three local Qwen models.

Symbol and formal files are the 300-family sets. The prompt receives only
the domain, knowledge base, and query. Gold is joined after a prediction
file is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from negpilot.evalkit.exp1_surfaces import (
    MAX_NEW_TOKENS,
    MODELS,
    SEED,
    _generate_llama,
    _generate_transformers,
    write_confusion_png,
)
from negpilot.evalkit.exp1_v3 import PROMPT_VERSION, _render, _template
from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.phase2_stats import summarize_predictions
from negpilot.evalkit.score import LABELS, write_confusion_csv
from negpilot.v2eval.model_adapter import LocalQwen
from negpilot.v2eval.parser import parse_model_output

ROOT = Path(__file__).resolve().parents[3]
DATA = {
    "symbol": ROOT / "data/negdisj/symbol_families300.jsonl",
    "formal": ROOT / "data/negdisj/formal_families300.jsonl",
}
SURFACES = ("symbol", "formal")
OUTPUT_ROOT = ROOT / "pilot_runs/negdisj-v3"
REPORT_DIR = ROOT / "reports/negdisj"
DATASET_NAME = "negdisj-abcd-v1"
DATASET_BLURB = "数据是 `negdisj-abcd-v1` 的 300 个 A–D 家族，symbol 与 formal 各 1200 条。提示词是 `v3.0`。"
LLAMA_SERVER = Path("/root/autodl-tmp/llama.cpp/build/bin/llama-server")
N_EXPECTED = 1200
CASES = "ABCD"
CELL_MAX = 600
PROMPT_FIELDS = ("sample_id", "domain", "knowledge_base", "query")


def _prompt_sha() -> str:
    return hashlib.sha256(_template().encode("utf-8")).hexdigest()


def _load_pair() -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    loaded = {name: read_jsonl(path) for name, path in DATA.items()}
    if any(len(rows) != N_EXPECTED for rows in loaded.values()):
        raise ValueError("negdisj files are not 1200 rows each")
    symbol, formal = loaded["symbol"], loaded["formal"]
    for left, right in zip(symbol, formal, strict=True):
        if left["sample_id"] != right["sample_id"] or left["label"] != right["label"]:
            raise ValueError(f"{left['sample_id']} symbol and formal rows disagree")
        if left["case_type"] != right["case_type"] or left["domain"] != right["domain"]:
            raise ValueError(f"{left['sample_id']} symbol and formal controls disagree")
        if left["knowledge_base"] == right["knowledge_base"]:
            raise ValueError(f"{left['sample_id']} surfaces are identical")
    packed = {}
    for name, rows in loaded.items():
        prompts = []
        gold = []
        for row in rows:
            if row["label"] not in LABELS or row["case_type"] not in CASES:
                raise ValueError(f"{row['sample_id']} has an unexpected label or case")
            record = {field: row[field] for field in PROMPT_FIELDS}
            prompts.append(record)
            gold.append(
                {
                    "sample_id": row["sample_id"],
                    "label": row["label"],
                    "case_type": row["case_type"],
                    "family_id": row["family_id"],
                }
            )
        packed[name] = (prompts, gold)
    return packed


def _prompts(records: list[dict[str, Any]]) -> list[str]:
    rendered = [_render(row) for row in records]
    forbidden = ("gold_label", "proof_trace", "case_type", "negation_critical", "solver_verified")
    for row, prompt in zip(records, rendered, strict=True):
        lowered = prompt.lower()
        if any(word in lowered for word in forbidden):
            raise ValueError(f"{row['sample_id']} prompt contains a gold field")
        if set(row) != set(PROMPT_FIELDS):
            raise ValueError(f"{row['sample_id']} prompt record is not limited to public fields")
    return rendered


def _prediction(row: dict[str, Any], raw: str | None, status: str, extra: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_model_output(raw)
    label = parsed["parsed_label"] if parsed["format_status"] != "invalid_format" and status == "SUCCESS" else "invalid_output"
    return {
        "sample_id": row["sample_id"],
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _prompt_sha(),
        "raw_output": raw,
        "predicted_label": label,
        "parse_status": parsed["format_status"] if status == "SUCCESS" else "error",
        "run_status": status,
        "gold_label": None,
        **extra,
    }


def _load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _aligned(gold: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aligned = []
    for meta, prediction in zip(gold, predictions, strict=True):
        if prediction.get("gold_label") is not None:
            raise ValueError(f"{meta['sample_id']} prediction contains a gold label")
        if prediction["sample_id"] != meta["sample_id"]:
            raise ValueError(f"prediction order drifted at {meta['sample_id']}")
        predicted = prediction["predicted_label"]
        aligned.append(
            {
                "sample_id": meta["sample_id"],
                "family_id": meta["family_id"],
                "case_type": meta["case_type"],
                "gold_label": meta["label"],
                "predicted_label": predicted,
                "correct": predicted == meta["label"],
                "parse_status": prediction.get("parse_status"),
            }
        )
    return aligned


def _case_breakdown(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    breakdown = {}
    for case in CASES:
        members = [row for row in rows if row["case_type"] == case]
        correct = sum(1 for row in members if row["correct"])
        counts = Counter(row["predicted_label"] for row in members)
        breakdown[case] = {
            "n": len(members),
            "correct": correct,
            "accuracy": correct / len(members) if members else None,
            "gold_label": members[0]["gold_label"] if members else None,
            "predictions": {label: counts.get(label, 0) for label in (*LABELS, "invalid_output")},
        }
    return breakdown


def _family_accuracy(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[row["family_id"]].append(row["correct"])
    complete = sum(1 for marks in grouped.values() if len(marks) == len(CASES) and all(marks))
    return {"families": len(grouped), "families_all_correct": complete}


class LlamaServer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.process = None

    def start(self) -> None:
        import subprocess

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        log_path = OUTPUT_ROOT / "llama-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [
                str(LLAMA_SERVER),
                "-m",
                self.model_path,
                "-ngl",
                "99",
                "-c",
                "4096",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--jinja",
                "--reasoning",
                "off",
                "--temp",
                "0",
                "-t",
                "4",
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited {self.process.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2)
        raise TimeoutError("llama-server did not become ready")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except Exception:
            self.process.kill()


def run_dataset(
    spec: dict[str, str],
    dataset: str,
    records: list[dict[str, Any]],
    prompts: list[str],
    gold: list[dict[str, Any]],
    generator,
) -> dict[str, Any]:
    output_dir = OUTPUT_ROOT / f"{spec['slug']}-{dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    done = _load_done(prediction_path)
    pending = [(row, prompt) for row, prompt in zip(records, prompts, strict=True) if row["sample_id"] not in done]
    print(f"{spec['slug']} {dataset}: {len(done)} done, {len(pending)} pending", flush=True)
    with prediction_path.open("a", encoding="utf-8") as handle:
        for index, (row, prompt) in enumerate(pending, start=1):
            extra = {"dataset": dataset, "model_id": spec["model_id"]}
            try:
                raw, usage = generator(prompt)
                prediction = _prediction(row, raw, "SUCCESS", {**extra, **usage})
            except Exception as exc:  # noqa: BLE001 — one failed sample stays in the file
                prediction = _prediction(row, None, "RUN_FAILED", {**extra, "error": f"{type(exc).__name__}: {exc}"})
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 100 == 0 or index == len(pending):
                print(
                    f"{spec['slug']} {dataset} {len(done) + index}/{len(records)} {prediction['predicted_label']}",
                    flush=True,
                )
    predictions = [done_row for done_row in (_load_done(prediction_path)[row["sample_id"]] for row in records)]
    aligned = _aligned(gold, predictions)
    summary = summarize_predictions(aligned)
    summary["by_case"] = _case_breakdown(aligned)
    summary["families"] = _family_accuracy(aligned)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "scored.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in aligned),
        encoding="utf-8",
    )
    errors = [row for row in aligned if not row["correct"]]
    (output_dir / "errors.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors),
        encoding="utf-8",
    )
    write_confusion_csv(output_dir / "confusion.csv", summary["confusion"])
    write_confusion_png(
        output_dir / "confusion.png",
        summary["confusion"],
        f"{spec['display']} · {dataset} · {summary['correct']}/{summary['n']}",
        vmax=CELL_MAX,
    )
    failed = sum(1 for row in predictions if row.get("run_status") != "SUCCESS")
    manifest = {
        "model_id": spec["model_id"],
        "model_path": spec["model_path"],
        "model_revision": spec["model_revision"],
        "backend": spec["backend"],
        "dataset": "negdisj",
        "surface": dataset,
        "n": len(predictions),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _prompt_sha(),
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "enable_thinking": False,
        "seed": SEED,
        "correct": summary["correct"],
        "accuracy": summary["accuracy"],
        "macro_f1": summary["macro_f1"],
        "invalid_output": summary["invalid_output"],
        "failed": failed,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _cell(correct: int, n: int, accuracy: float) -> str:
    return f"{correct}/{n} ({accuracy:.3f})"


def write_report(results: list[tuple[dict[str, str], str, dict[str, Any]]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(spec["slug"], dataset): summary for spec, dataset, summary in results}
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    positions = list(range(len(MODELS)))
    width = 0.36
    surface_colors = {"symbol": "#2171b5", "formal": "#9ecae1"}
    surface_count = len(SURFACES)
    for index, dataset in enumerate(SURFACES):
        offset = (index - (surface_count - 1) / 2) * width
        color = surface_colors[dataset]
        heights, lower, upper = [], [], []
        for spec in MODELS:
            summary = by_key[(spec["slug"], dataset)]
            accuracy = summary["accuracy"]
            low, high = summary["accuracy_ci95"]
            heights.append(accuracy)
            lower.append(accuracy - low)
            upper.append(high - accuracy)
        bars = axis.bar(
            [position + offset for position in positions],
            heights,
            width=width,
            color=color,
            label=dataset,
            zorder=2,
        )
        axis.errorbar(
            [position + offset for position in positions],
            heights,
            yerr=[lower, upper],
            fmt="none",
            ecolor="#222222",
            elinewidth=1,
            capsize=3,
            zorder=3,
        )
        for bar, height, extra in zip(bars, heights, upper, strict=True):
            axis.text(bar.get_x() + bar.get_width() / 2, height + extra + 0.012, f"{height:.3f}", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions, [spec["display"] for spec in MODELS])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Accuracy")
    axis.set_xlabel("Model")
    axis.set_title("negdisj accuracy, v3.0, n=1200\n95% Wilson interval")
    axis.legend(frameon=False)
    axis.yaxis.grid(True, linestyle=":", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "accuracy_bars.png", dpi=160)
    plt.close(figure)

    n_rows = len(SURFACES)
    figure, axes = plt.subplots(n_rows, len(MODELS), figsize=(13.2, 4.0 * n_rows))
    if n_rows == 1:
        axes = [axes]
    for row_index, dataset in enumerate(SURFACES):
        for column_index, spec in enumerate(MODELS):
            summary = by_key[(spec["slug"], dataset)]
            axis = axes[row_index][column_index]
            values = [[summary["confusion"][gold][pred] for pred in LABELS] for gold in LABELS]
            axis.imshow(values, cmap="Blues", vmin=0, vmax=CELL_MAX)
            axis.set_xticks(range(3), list(LABELS), fontsize=8)
            axis.set_yticks(range(3), list(LABELS), fontsize=8)
            axis.set_title(f"{spec['display']}\n{summary['correct']}/{summary['n']}", fontsize=10)
            for gold_index, row in enumerate(values):
                for pred_index, value in enumerate(row):
                    axis.text(pred_index, gold_index, str(value), ha="center", va="center", fontsize=8, color="white" if value >= CELL_MAX / 2 else "black")
        axes[row_index][0].annotate(dataset, xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)
    figure.suptitle(f"{DATASET_NAME} confusion matrices, v3.0, n=1200")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_overview.png", dpi=160)
    plt.close(figure)

    lines = [
        f"# {DATASET_NAME}：4B、9B、27B",
        "",
        DATASET_BLURB,
        "提示只包含论域、知识库和查询。金标在预测文件写完后才对齐。invalid 计为错误。",
        "解码是贪心，关闭 thinking，`max_new_tokens=8`。4B 和 9B 是 bfloat16。27B 是 `Qwen3.8-27B-UD-Q4_K_M`。",
        "金标分布是 TRUE 300、FALSE 300、UNKNOWN 600。A 为 TRUE，B/C 为 UNKNOWN，D 为 FALSE。",
        "",
        "| 模型 | 表面 | n | 正确 | Accuracy | 95% Wilson | Macro-F1 | invalid | 四题全对家族 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for spec, dataset, summary in results:
        surface = "原符号句" if dataset == "symbol" else "形式化"
        low, high = summary["accuracy_ci95"]
        families = summary["families"]
        lines.append(
            f"| {spec['display']} | {surface} | {summary['n']} | {summary['correct']} | {summary['accuracy']:.3f} | "
            f"[{low:.3f}, {high:.3f}] | {summary['macro_f1']:.3f} | {summary['invalid_output']} | "
            f"{families['families_all_correct']}/{families['families']} |"
        )
    lines.extend(["", "## 按案例", "", "| 模型 | 表面 | A TRUE | B UNKNOWN | C UNKNOWN | D FALSE |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for spec, dataset, summary in results:
        surface = "原符号句" if dataset == "symbol" else "形式化"
        cells = " | ".join(
            _cell(summary["by_case"][case]["correct"], summary["by_case"][case]["n"], summary["by_case"][case]["accuracy"])
            for case in CASES
        )
        lines.append(f"| {spec['display']} | {surface} | {cells} |")
    lines.extend(
        [
            "",
            f"混淆矩阵：`{REPORT_DIR.relative_to(ROOT)}/confusion_overview.png`。准确率：`{REPORT_DIR.relative_to(ROOT)}/accuracy_bars.png`。",
            "误差线是 95% Wilson 区间。颜色上限按最大金标类 600 条设置。",
            "",
        ]
    )
    (REPORT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.negdisj_eval")
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    args = parser.parse_args(argv)
    packed = _load_pair()
    rendered = {name: _prompts(records) for name, (records, _gold) in packed.items()}
    if any(left == right for left, right in zip(rendered["symbol"], rendered["formal"], strict=True)):
        raise RuntimeError("a symbol prompt is identical to its formal prompt")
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
                server = LlamaServer(spec["model_path"])
                server.start()
                generator = _generate_llama
            for dataset in SURFACES:
                records, gold = packed[dataset]
                summary = run_dataset(spec, dataset, records, rendered[dataset], gold, generator)
                results.append((spec, dataset, summary))
        finally:
            if model is not None:
                model.close()
            if server is not None:
                server.stop()
    if args.model == "all" and len(results) == len(selected) * len(SURFACES):
        write_report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

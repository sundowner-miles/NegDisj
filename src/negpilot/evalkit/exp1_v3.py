"""Experiment 1 with the v3.0 single-message prompt.

Symbol and formal surfaces each contribute 240 test items. Three models
make six runs. Gold is joined only after a prediction file is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from negpilot.evalkit.exp1_surfaces import (
    LLAMA_URL,
    MAX_NEW_TOKENS,
    MODELS,
    ROOT,
    SEED,
    LlamaServer,
    _formal_records,
    _generate_llama,
    _generate_transformers,
    _public_test,
    write_confusion_png,
)
from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.phase2_stats import summarize_predictions
from negpilot.evalkit.score import LABELS, write_confusion_csv
from negpilot.v2eval.model_adapter import LocalQwen
from negpilot.v2eval.parser import parse_model_output

PROMPT_VERSION = "v3.0"
TEMPLATE_PATH = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3.txt"
OUTPUT_ROOT = ROOT / "pilot_runs/exp1-v3"
REPORT_DIR = ROOT / "reports/exp1_v3"


def _template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def _render(record: dict[str, Any]) -> str:
    knowledge_base = "\n".join(
        f"{index}. {text}" for index, text in enumerate(record["knowledge_base"], start=1)
    )
    rendered = _template().format(
        domain=", ".join(record["domain"]),
        knowledge_base=knowledge_base,
        query=record["query"].strip(),
    )
    sample_id = str(record["sample_id"]).lower()
    lowered = rendered.lower()
    if sample_id in lowered or "label:" in lowered:
        raise ValueError(f"{record['sample_id']} leaked into the v3 prompt")
    if rendered.count("Output exactly one of:") != 1:
        raise ValueError(f"{record['sample_id']} prompt does not contain one output instruction")
    return rendered


def _prediction(sample_id: str, raw: str | None, status: str, extra: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_model_output(raw)
    label = parsed["parsed_label"] if parsed["format_status"] != "invalid_format" and status == "SUCCESS" else "invalid_output"
    return {
        "sample_id": sample_id,
        "split": "test",
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_template().encode("utf-8")).hexdigest(),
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


def run_dataset(spec: dict[str, str], dataset: str, records: list[dict[str, Any]], prompts: list[str], generator) -> dict[str, Any]:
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
                prediction = _prediction(row["sample_id"], raw, "SUCCESS", {**extra, **usage})
            except Exception as exc:  # noqa: BLE001
                prediction = _prediction(row["sample_id"], None, "RUN_FAILED", {**extra, "error": f"{type(exc).__name__}: {exc}"})
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 40 == 0 or index == len(pending):
                print(f"{spec['slug']} {dataset} {len(done) + index}/240 {prediction['predicted_label']}", flush=True)
    predictions = [_load_done(prediction_path)[row["sample_id"]] for row in records]
    gold = {row["sample_id"]: row for row in read_jsonl(ROOT / "data/generated/pilot.gold.jsonl")}
    aligned = []
    for prediction in predictions:
        label = gold[prediction["sample_id"]]["label"]
        predicted = prediction["predicted_label"]
        aligned.append(
            {
                "sample_id": prediction["sample_id"],
                "split": "test",
                "gold_label": label,
                "predicted_label": predicted,
                "correct": predicted == label,
                "parse_status": prediction.get("parse_status"),
            }
        )
    summary = summarize_predictions(aligned)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "scored.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in aligned), encoding="utf-8")
    write_confusion_csv(output_dir / "confusion.csv", summary["confusion"])
    write_confusion_png(output_dir / "confusion.png", summary["confusion"], f"{spec['display']} · {dataset} · acc {summary['accuracy']:.3f}")
    failed = sum(1 for row in predictions if row.get("run_status") != "SUCCESS")
    manifest = {
        "model_id": spec["model_id"],
        "model_path": spec["model_path"],
        "model_revision": spec["model_revision"],
        "backend": spec["backend"],
        "dataset": dataset,
        "n": len(predictions),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_template().encode("utf-8")).hexdigest(),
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


def _overview(results: list[tuple[dict[str, str], str, dict[str, Any]]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(spec["slug"], dataset): summary for spec, dataset, summary in results}
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    for row_index, dataset in enumerate(("symbol", "formal")):
        for column_index, spec in enumerate(MODELS):
            summary = by_key[(spec["slug"], dataset)]
            axis = axes[row_index][column_index]
            values = [[summary["confusion"][gold][pred] for pred in LABELS] for gold in LABELS]
            axis.imshow(values, cmap="Blues", vmin=0, vmax=80)
            axis.set_xticks(range(3), list(LABELS), fontsize=8)
            axis.set_yticks(range(3), list(LABELS), fontsize=8)
            axis.set_title(f"{spec['display']}\n{summary['correct']}/240", fontsize=10)
            for gold_index, row in enumerate(values):
                for pred_index, value in enumerate(row):
                    axis.text(pred_index, gold_index, str(value), ha="center", va="center", fontsize=8, color="white" if value >= 40 else "black")
    axes[0][0].annotate("symbol", xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)
    axes[1][0].annotate("formal", xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)
    figure.suptitle("Experiment 1 confusion matrices, v3.0")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_overview.png", dpi=160)
    plt.close(figure)
    for spec, dataset, _summary in results:
        source = OUTPUT_ROOT / f"{spec['slug']}-{dataset}" / "confusion.png"
        (REPORT_DIR / f"confusion_{spec['slug']}_{dataset}.png").write_bytes(source.read_bytes())
    lines = [
        "# 实验 1：v3.0",
        "",
        "提示词是 `v3.0`，一条用户消息。原符号句和形式化句子各 240 条，金标相同。金标没有进入提示。",
        "解码是贪心，关闭 thinking，`max_new_tokens=8`。invalid 计为错误。",
        "4B 和 9B 是 bfloat16。27B 是 `Qwen3.8-27B-UD-Q4_K_M`。",
        "",
        "| 模型 | 表面 | n | 正确 | Accuracy | Macro-F1 | invalid |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for spec, dataset, summary in results:
        surface = "原符号句" if dataset == "symbol" else "形式化"
        lines.append(
            f"| {spec['display']} | {surface} | {summary['n']} | {summary['correct']} | "
            f"{summary['accuracy']:.3f} | {summary['macro_f1']:.3f} | {summary['invalid_output']} |"
        )
    lines.extend(["", "上面一行是原符号句，下面一行是形式化句子。总图：`reports/exp1_v3/confusion_overview.png`。", ""])
    (REPORT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.exp1_v3")
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    args = parser.parse_args(argv)
    public_rows = _public_test()
    formal_rows = _formal_records(public_rows)
    symbol_prompts = [_render(row) for row in public_rows]
    formal_prompts = [_render(row) for row in formal_rows]
    if any(prompt == other for prompt, other in zip(symbol_prompts, formal_prompts, strict=True)):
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
            for dataset, records, prompts in (
                ("symbol", public_rows, symbol_prompts),
                ("formal", formal_rows, formal_prompts),
            ):
                summary = run_dataset(spec, dataset, records, prompts, generator)
                results.append((spec, dataset, summary))
        finally:
            if model is not None:
                model.close()
            if server is not None:
                server.stop()
    if args.model == "all" and len(results) == 6:
        _overview(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

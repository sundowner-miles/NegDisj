"""Experiment 1 on the symbol test set and the formal test set.

Both surfaces use the current v2-unified-2 template. Gold is joined only
after a prediction file is complete. The frozen public and gold files are
not rewritten.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.phase2_stats import summarize_predictions
from negpilot.evalkit.score import LABELS, write_confusion_csv
from negpilot.schema import PUBLIC_FIELDS
from negpilot.v2eval.model_adapter import LocalQwen
from negpilot.v2eval.parser import parse_model_output
from negpilot.v2eval.prompt_builder import PROMPT_VERSION, render_prompt, template_sha256

ROOT = Path(__file__).resolve().parents[3]
PUBLIC_PATH = ROOT / "data/generated/pilot.public.jsonl"
GOLD_PATH = ROOT / "data/generated/pilot.gold.jsonl"
FORMAL_PATH = ROOT / "data/formal/v1.1_test240.jsonl"
OUTPUT_ROOT = ROOT / "pilot_runs/exp1-v2u2"
REPORT_DIR = ROOT / "reports/exp1_v2u2"
LLAMA_SERVER = Path("/root/autodl-tmp/llama.cpp/build/bin/llama-server")
LLAMA_URL = "http://127.0.0.1:8081/v1/chat/completions"
MAX_NEW_TOKENS = 8
SEED = 20261116

MODELS = (
    {
        "slug": "qwen35-4b",
        "display": "Qwen3.5-4B",
        "backend": "transformers",
        "model_id": "Qwen/Qwen3.5-4B",
        "model_path": "/root/autodl-tmp/models/Qwen/Qwen3.5-4B",
        "model_revision": "modelscope-master-ed182e32",
    },
    {
        "slug": "qwen35-9b",
        "display": "Qwen3.5-9B",
        "backend": "transformers",
        "model_id": "Qwen/Qwen3.5-9B",
        "model_path": "/root/autodl-tmp/models/Qwen/Qwen3.5-9B",
        "model_revision": "modelscope-master-460979c3",
    },
    {
        "slug": "qwen38-27b",
        "display": "Qwen3.8-27B",
        "backend": "llama-server",
        "model_id": "Qwen3.8-27B-UD-Q4_K_M",
        "model_path": "/root/autodl-tmp/models/Qwen/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf",
        "model_revision": "gguf-q4-k-m",
    },
)
DATASETS = ("symbol", "formal")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _public_test() -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl(PUBLIC_PATH) if row.get("split") == "test"]
    if len(rows) != 240:
        raise ValueError(f"symbol test split has {len(rows)} rows")
    return rows


def _formal_records(public_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {row["sample_id"]: row for row in public_rows}
    formal = _read_jsonl(FORMAL_PATH)
    if len(formal) != 240:
        raise ValueError(f"formal file has {len(formal)} rows")
    records = []
    for row in formal:
        source = by_id[row["sample_id"]]
        record = {
            "sample_id": row["sample_id"],
            "split": "test",
            "domain": row["domain"],
            "knowledge_base": row["knowledge_base"],
            "query": row["query"],
            "prompt": "formal-surface",
            "generator_version": source["generator_version"],
            "seed": source["seed"],
        }
        if set(record) != set(PUBLIC_FIELDS):
            raise ValueError(f"{row['sample_id']} formal record is not a public record")
        if row["label"] not in LABELS:
            raise ValueError(f"{row['sample_id']} formal label is {row['label']}")
        records.append(record)
    return records


def _prompts(records: list[dict[str, Any]]) -> list[str]:
    return [render_prompt(row) for row in records]


def _prediction(sample_id: str, prompt: str, raw: str | None, status: str, extra: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_model_output(raw)
    label = parsed["parsed_label"] if parsed["format_status"] != "invalid_format" else "invalid_output"
    if status != "SUCCESS":
        label = "invalid_output"
    return {
        "sample_id": sample_id,
        "split": "test",
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": template_sha256(),
        "raw_output": raw,
        "predicted_label": label,
        "parse_status": parsed["format_status"],
        "run_status": status,
        "gold_label": None,
        **extra,
    }


def _generate_transformers(model: LocalQwen, prompt: str) -> tuple[str, dict[str, Any]]:
    result = model.generate(prompt)
    return result["raw_response"], {
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "latency_seconds": result["latency_seconds"],
    }


def _generate_llama(prompt: str) -> tuple[str, dict[str, Any]]:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0,
            "top_k": 1,
            "top_p": 1,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    request = urllib.request.Request(LLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    message = payload["choices"][0]["message"]
    usage = payload.get("usage") or {}
    return message.get("content") or "", {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "latency_seconds": time.perf_counter() - started,
    }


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


def _load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row["sample_id"]: row for row in _read_jsonl(path)}


def run_dataset(spec: dict[str, str], dataset: str, records: list[dict[str, Any]], prompts: list[str], generator) -> Path:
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
                prediction = _prediction(row["sample_id"], prompt, raw, "SUCCESS", {**extra, **usage})
            except Exception as exc:  # noqa: BLE001 — one sample must stay in the file
                prediction = _prediction(
                    row["sample_id"],
                    prompt,
                    None,
                    "RUN_FAILED",
                    {**extra, "error": f"{type(exc).__name__}: {exc}"},
                )
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 40 == 0 or index == len(pending):
                print(
                    f"{spec['slug']} {dataset} {len(done) + index}/240 {prediction['predicted_label']}",
                    flush=True,
                )
    predictions = [_load_done(prediction_path)[row["sample_id"]] for row in records]
    _score(output_dir, spec, dataset, predictions)
    return output_dir


def _score(output_dir: Path, spec: dict[str, str], dataset: str, predictions: list[dict[str, Any]]) -> dict[str, Any]:
    gold = {row["sample_id"]: row for row in read_jsonl(GOLD_PATH)}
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
    (output_dir / "scored.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in aligned),
        encoding="utf-8",
    )
    write_confusion_csv(output_dir / "confusion.csv", summary["confusion"])
    title = f"{spec['display']} · {dataset} · acc {summary['accuracy']:.3f}"
    write_confusion_png(output_dir / "confusion.png", summary["confusion"], title)
    failed = sum(1 for row in predictions if row.get("run_status") != "SUCCESS")
    manifest = {
        "model_id": spec["model_id"],
        "model_path": spec["model_path"],
        "model_revision": spec["model_revision"],
        "backend": spec["backend"],
        "dataset": dataset,
        "n": len(predictions),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": template_sha256(),
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "enable_thinking": False,
        "seed": SEED,
        "correct": summary["correct"],
        "accuracy": summary["accuracy"],
        "macro_f1": summary["macro_f1"],
        "invalid_output": summary["invalid_output"],
        "failed": failed,
        "finished_at": _now(),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def write_confusion_png(path: Path, matrix: dict[str, dict[str, int]], title: str, vmax: int = 80) -> None:
    columns = list(LABELS)
    if any(matrix[gold]["invalid_output"] for gold in LABELS):
        columns.append("invalid_output")
    values = [[matrix[gold][pred] for pred in columns] for gold in LABELS]
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
    axis.set_xticks(range(len(columns)), [column.replace("_", "\n") for column in columns])
    axis.set_yticks(range(len(LABELS)), list(LABELS))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Gold")
    axis.set_title(title)
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            color = "white" if value >= vmax / 2 else "black"
            axis.text(column_index, row_index, str(value), ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _overview(results: list[tuple[dict[str, str], str, dict[str, Any]]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    by_key = {(spec["slug"], dataset): (spec, summary) for spec, dataset, summary in results}
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    for row_index, dataset in enumerate(("symbol", "formal")):
        for column_index, spec in enumerate(MODELS):
            _spec, summary = by_key[(spec["slug"], dataset)]
            axis = axes[row_index][column_index]
            values = [[summary["confusion"][gold][pred] for pred in LABELS] for gold in LABELS]
            axis.imshow(values, cmap="Blues", vmin=0, vmax=80)
            axis.set_xticks(range(3), list(LABELS), fontsize=8)
            axis.set_yticks(range(3), list(LABELS), fontsize=8)
            axis.set_title(f"{spec['display']}\n{summary['correct']}/240", fontsize=10)
            for gold_index, row in enumerate(values):
                for pred_index, value in enumerate(row):
                    axis.text(
                        pred_index,
                        gold_index,
                        str(value),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value >= 40 else "black",
                    )
    axes[0][0].annotate("symbol", xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)
    axes[1][0].annotate("formal", xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)
    figure.suptitle("Experiment 1 confusion matrices, v2-unified-2")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "confusion_overview.png", dpi=160)
    plt.close(figure)
    for spec, dataset, _summary in results:
        source = OUTPUT_ROOT / f"{spec['slug']}-{dataset}" / "confusion.png"
        target = REPORT_DIR / f"confusion_{spec['slug']}_{dataset}.png"
        target.write_bytes(source.read_bytes())


def _report(results: list[tuple[dict[str, str], str, dict[str, Any]]]) -> None:
    lines = [
        "# 实验 1：符号句与形式化句子",
        "",
        "两套都是 Dataset v1.1 的 test 240 条，金标相同。提示词是 `v2-unified-2`。原符号句用 public 里的知识库和查询填入；形式化句子用 `data/formal/v1.1_test240.jsonl` 的知识库和查询填入。`LABEL` 没有进入提示。",
        "解码是贪心，关闭 thinking，`max_new_tokens=8`。invalid 计为错误。",
        "4B 和 9B 是 bfloat16 的 Transformers 权重。27B 是 `Qwen3.8-27B-UD-Q4_K_M`，由 llama-server 加载到 GPU。",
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
    lines.extend(["", "混淆矩阵图：`reports/exp1_v2u2/confusion_overview.png`，以及同目录下每个模型、每种表面各一张。", ""])
    (REPORT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.exp1_surfaces")
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    args = parser.parse_args(argv)
    public_rows = _public_test()
    formal_rows = _formal_records(public_rows)
    symbol_prompts = _prompts(public_rows)
    formal_prompts = _prompts(formal_rows)
    if any("Every " in prompt or "LABEL:" in prompt for prompt in formal_prompts):
        raise RuntimeError("a formal prompt still contains an English frame or a gold label")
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
                run_dataset(spec, dataset, records, prompts, generator)
                summary = json.loads((OUTPUT_ROOT / f"{spec['slug']}-{dataset}" / "metrics.json").read_text(encoding="utf-8"))
                results.append((spec, dataset, summary))
        finally:
            if model is not None:
                model.close()
            if server is not None:
                server.stop()
    if args.model == "all" and len(results) == 6:
        _overview(results)
        _report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score propositional disjunction A–H families on all six local models.

Uses the shared v3.2-prop prompt. Gold is joined after predictions are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from negpilot.evalkit import negdisj_eval as ev
from negpilot.evalkit import negdisj_rule_first_8case_eval as report
from negpilot.evalkit.exp1_surfaces import LLAMA_URL, MAX_NEW_TOKENS, SEED, _generate_transformers
from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.negdisj_prop_v32_models import (
    CAUSAL_LM_SLUGS,
    MODELS,
    MODEL_COLORS,
    REPORT_HEADING,
    LocalGemma,
    LocalLlama,
)
from negpilot.negdisj.rule_first_8case import CASE_ORDER, EXPECTED_LABEL
from negpilot.v2eval.model_adapter import LocalQwen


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


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/negdisj/fact_first_8case_prop/formal_families300.jsonl"
PROMPT_PATH = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v32.txt"
OUTPUT_ROOT = ROOT / "pilot_runs/negdisj-fact-first-8case-prop-v32"
REPORT_DIR = ROOT / "reports/negdisj_fact_first_8case_prop_v32"
DATASET_NAME = "negdisj-abcdefgh-v1-fact-first-prop"
PROMPT_VERSION = "v3.2-prop"
N_EXPECTED = 2400


def _render(record: dict[str, Any]) -> str:
    knowledge_base = "\n".join(
        f"{index}. {text}" for index, text in enumerate(record["knowledge_base"], start=1)
    )
    rendered = PROMPT_PATH.read_text(encoding="utf-8").format(
        knowledge_base=knowledge_base,
        query=record["query"].strip(),
    )
    lowered = rendered.lower()
    sample_id = str(record["sample_id"]).lower()
    forbidden = ("gold_label", "proof_trace", "case_type", "sample_id", "domain:", "first-order")
    if sample_id in lowered or any(word in lowered for word in forbidden):
        raise ValueError(f"{record['sample_id']} prompt contains a hidden or domain field")
    if "(" in rendered.split("Knowledge Base:", 1)[-1]:
        raise ValueError(f"{record['sample_id']} prompt still contains an argument")
    if rendered.count("Output exactly one of:") != 1:
        raise ValueError(f"{record['sample_id']} prompt does not contain one output instruction")
    return rendered


def _load() -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    rows = read_jsonl(DATA)
    if len(rows) != N_EXPECTED:
        raise ValueError(f"{DATA} has {len(rows)} rows, expected {N_EXPECTED}")
    records = []
    prompts = []
    gold = []
    for row in rows:
        if row["logic"] != "propositional" or row["domain"] != [] or row["kb_order"] != "fact_then_rule":
            raise ValueError(f"{row['sample_id']} is not propositional fact-first")
        if row["case_type"] not in CASE_ORDER or row["label"] != EXPECTED_LABEL[row["case_type"]]:
            raise ValueError(f"{row['sample_id']} has an unexpected case or label")
        record = {field: row[field] for field in ("sample_id", "knowledge_base", "query")}
        records.append(
            {
                "sample_id": row["sample_id"],
                "domain": [],
                "knowledge_base": row["knowledge_base"],
                "query": row["query"],
            }
        )
        prompts.append(_render(record))
        gold.append(
            {
                "sample_id": row["sample_id"],
                "label": row["label"],
                "case_type": row["case_type"],
                "family_id": row["family_id"],
            }
        )
    return records, prompts, gold


def _configure() -> None:
    report.DATA = DATA
    report.OUTPUT_ROOT = OUTPUT_ROOT
    report.REPORT_DIR = REPORT_DIR
    report.DATASET_NAME = DATASET_NAME
    report.ORDER_TITLE = "Propositional disjunction fact-first"
    report.ORDER_PHRASE = "命题逻辑析取，事实在前、规则在后，没有个体"
    report.KB_ORDER = "fact_then_rule"
    report.PROMPT_LINE = "提示词是 `v3.2-prop`，与合取、条件推理共用同一文件。无法给出确切真假时，包括知识库不可满足，输出 UNKNOWN。"
    report.SCOPE_LINE = "提示只包含知识库和查询。金标在预测文件写完后才对齐。invalid 计为错误。"
    report.MODELS = MODELS
    report.MODEL_COLORS = MODEL_COLORS
    report.REPORT_HEADING = REPORT_HEADING
    report.DECODE_LINE = (
        f"解码是贪心，`do_sample=false`，`max_new_tokens={MAX_NEW_TOKENS}`。"
        "Qwen 4B/9B、Gemma、Llama 与 Mistral 是 bfloat16。27B 是 `Qwen3.8-27B-UD-Q4_K_M`。"
    )
    report.GOLD_LINE = (
        "金标分布是 TRUE 600、FALSE 600、UNKNOWN 1200。"
        "A/F 为 TRUE，D/G 为 FALSE，B/C/E/H 为 UNKNOWN。八个 case 的知识库都可满足。"
    )
    report.TITLE_TAG = "v3.2-prop"
    report.EXPECTED_LABEL = EXPECTED_LABEL
    report.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report._prepare_base()
    template = PROMPT_PATH.read_text(encoding="utf-8")
    ev.PROMPT_VERSION = PROMPT_VERSION
    ev._prompt_sha = lambda: hashlib.sha256(template.encode("utf-8")).hexdigest()
    ev.MAX_NEW_TOKENS = MAX_NEW_TOKENS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.negdisj_fact_first_8case_prop_eval")
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    args = parser.parse_args(argv)
    _configure()
    records, prompts, gold = _load()
    selected = MODELS if args.model == "all" else tuple(item for item in MODELS if item["slug"] == args.model)
    results = []
    for spec in selected:
        server = None
        model = None
        try:
            if spec["slug"].startswith("gemma"):
                model = LocalGemma(spec["model_path"], SEED, MAX_NEW_TOKENS)
                model.load()
                generator = lambda prompt, model=model: _generate_transformers(model, prompt)
            elif spec["slug"] in CAUSAL_LM_SLUGS:
                model = LocalLlama(spec["model_path"], SEED, MAX_NEW_TOKENS)
                model.load()
                generator = lambda prompt, model=model: _generate_transformers(model, prompt)
            elif spec["backend"] == "transformers":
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
                server = ev.LlamaServer(spec["model_path"])
                server.start()
                generator = _generate_llama
            summary = ev.run_dataset(spec, "formal", records, prompts, gold, generator)
            results.append((spec, summary))
        finally:
            if model is not None:
                model.close()
            if server is not None:
                server.stop()
    if args.model == "all" and len(results) == len(selected):
        report.write_report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

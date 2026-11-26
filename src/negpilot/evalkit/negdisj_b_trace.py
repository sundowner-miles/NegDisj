"""Sample negdisj case-B errors and collect a short derivation.

The default command only writes the 30-item sample and its prompts.
Model calls happen only with --run. Raise --max-new-tokens if a derivation
is cut off. Gold stays out of the prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from negpilot.evalkit.exp1_surfaces import (
    LLAMA_URL,
    MODELS,
    SEED,
    _generate_transformers,
)
from negpilot.evalkit.io import read_jsonl
from negpilot.evalkit.negdisj_eval import DATA, OUTPUT_ROOT as PRIOR_ROOT
from negpilot.v2eval.model_adapter import LocalQwen

ROOT = Path(__file__).resolve().parents[3]
PROMPT_VARIANTS = {
    "reasoning-first": {
        "template": ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_trace.txt",
        "prompt_version": "v3-trace",
        "output_root": ROOT / "pilot_runs/negdisj-b-trace",
        "dataset": "negdisj-b-trace",
    },
    "answer-first": {
        "template": ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_trace_answer_first.txt",
        "prompt_version": "v3-trace-answer-first",
        "output_root": ROOT / "pilot_runs/negdisj-b-trace-answer-first",
        "dataset": "negdisj-b-trace-answer-first",
    },
}
LLAMA_SERVER = Path("/root/autodl-tmp/llama.cpp/build/bin/llama-server")
SURFACES = ("symbol", "formal")
DEFAULT_N = 30
DEFAULT_SAMPLE_SEED = 20261121
DEFAULT_MAX_NEW_TOKENS = 512
_ANSWER = re.compile(r"(?im)^[ \t>*-]*Answer:\s*(TRUE|FALSE|UNKNOWN)\b")
_FORBIDDEN = ("gold_label", "proof_trace", "case_type", "negation_critical", "solver_verified")

ACTIVE = PROMPT_VARIANTS["reasoning-first"]
TEMPLATE_PATH = ACTIVE["template"]
TRACE_ROOT = ACTIVE["output_root"]
PROMPT_VERSION = ACTIVE["prompt_version"]
DATASET_NAME = ACTIVE["dataset"]


def configure_variant(name: str) -> None:
    global ACTIVE, TEMPLATE_PATH, TRACE_ROOT, PROMPT_VERSION, DATASET_NAME
    if name not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {name}")
    ACTIVE = PROMPT_VARIANTS[name]
    TEMPLATE_PATH = ACTIVE["template"]
    TRACE_ROOT = ACTIVE["output_root"]
    PROMPT_VERSION = ACTIVE["prompt_version"]
    DATASET_NAME = ACTIVE["dataset"]


def template_text() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def template_sha256() -> str:
    return hashlib.sha256(template_text().encode("utf-8")).hexdigest()


def render_trace(record: dict[str, Any]) -> str:
    statements = record["knowledge_base"]
    if not isinstance(statements, list) or not all(isinstance(item, str) for item in statements):
        raise ValueError(f"{record.get('sample_id')} has no knowledge-base statements")
    knowledge_base = "\n".join(f"{index}. {text}" for index, text in enumerate(statements, start=1))
    rendered = template_text().format(
        domain=", ".join(record["domain"]),
        knowledge_base=knowledge_base,
        query=str(record["query"]).strip(),
    )
    sample_id = str(record["sample_id"]).lower()
    lowered = rendered.lower()
    if sample_id and sample_id in lowered:
        raise ValueError(f"{record['sample_id']} leaked into the trace prompt")
    leaked = [word for word in _FORBIDDEN if word in lowered]
    if leaked:
        raise ValueError(f"{record['sample_id']} prompt contains {leaked}")
    if rendered.count("Reasoning:") != 1 or rendered.count("Answer:") != 1:
        raise ValueError(f"{record['sample_id']} prompt does not contain one reasoning format")
    answer_at = rendered.index("Answer:")
    reasoning_at = rendered.index("Reasoning:")
    if ACTIVE is PROMPT_VARIANTS["answer-first"] and answer_at > reasoning_at:
        raise ValueError(f"{record['sample_id']} answer-first template has Reasoning before Answer")
    if ACTIVE is PROMPT_VARIANTS["reasoning-first"] and reasoning_at > answer_at:
        raise ValueError(f"{record['sample_id']} reasoning-first template has Answer before Reasoning")
    return rendered


def parse_trace_answer(raw: str | None) -> str:
    if not raw:
        return "invalid_output"
    found = _ANSWER.findall(raw)
    if not found:
        return "invalid_output"
    # Prefer the first Answer line so later mentions in Reasoning do not override it.
    return found[0].upper()


def llama_request(prompt: str, max_new_tokens: int) -> dict[str, Any]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new_tokens,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _scored(slug: str, surface: str) -> list[dict[str, Any]]:
    path = PRIOR_ROOT / f"{slug}-{surface}" / "scored.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing prior scores: {path}")
    return read_jsonl(path)


def shared_b_errors() -> list[str]:
    """Case B items every completed 4B, 9B, and 27B run answered incorrectly."""
    shared: set[str] | None = None
    for spec in MODELS:
        for surface in SURFACES:
            wrong = {
                row["sample_id"]
                for row in _scored(spec["slug"], surface)
                if row["case_type"] == "B" and row["gold_label"] == "UNKNOWN" and row["correct"] is False
            }
            shared = wrong if shared is None else shared & wrong
    if not shared:
        raise ValueError("no case B item is wrong in every run")
    return sorted(shared)


def sample_b_errors(n: int = DEFAULT_N, seed: int = DEFAULT_SAMPLE_SEED) -> list[dict[str, Any]]:
    candidates = shared_b_errors()
    if n > len(candidates):
        raise ValueError(f"asked for {n} case B errors, only {len(candidates)} are shared")
    chosen = random.Random(seed).sample(candidates, n)
    by_surface = {surface: {row["sample_id"]: row for row in read_jsonl(path)} for surface, path in DATA.items()}
    prior = {
        (spec["slug"], surface): {row["sample_id"]: row for row in _scored(spec["slug"], surface)}
        for spec in MODELS
        for surface in SURFACES
    }
    records = []
    for sample_id in chosen:
        symbol = by_surface["symbol"][sample_id]
        formal = by_surface["formal"][sample_id]
        if symbol["case_type"] != "B" or formal["case_type"] != "B":
            raise ValueError(f"{sample_id} is not case B in the source files")
        if symbol["label"] != "UNKNOWN" or formal["label"] != "UNKNOWN":
            raise ValueError(f"{sample_id} gold is not UNKNOWN")
        if symbol["domain"] != formal["domain"] or symbol["query_ast"] != formal["query_ast"]:
            raise ValueError(f"{sample_id} surfaces do not share the query")
        records.append(
            {
                "sample_id": sample_id,
                "family_id": symbol["family_id"],
                "case_type": "B",
                "gold_label": "UNKNOWN",
                "symbol_mapping": symbol["symbol_mapping"],
                "domain": symbol["domain"],
                "surfaces": {
                    surface: {
                        "knowledge_base": by_surface[surface][sample_id]["knowledge_base"],
                        "query": by_surface[surface][sample_id]["query"],
                    }
                    for surface in SURFACES
                },
                "original_predictions": {
                    f"{spec['slug']}-{surface}": prior[(spec["slug"], surface)][sample_id]["predicted_label"]
                    for spec in MODELS
                    for surface in SURFACES
                },
            }
        )
    return records


def prompt_record(item: dict[str, Any], surface: str) -> dict[str, Any]:
    surface_row = item["surfaces"][surface]
    return {
        "sample_id": item["sample_id"],
        "domain": item["domain"],
        "knowledge_base": surface_row["knowledge_base"],
        "query": surface_row["query"],
    }


def write_sample(path: Path, records: list[dict[str, Any]], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    prompts = []
    for item in records:
        for surface in SURFACES:
            prompts.append(
                {
                    "sample_id": item["sample_id"],
                    "surface": surface,
                    "prompt": render_trace(prompt_record(item, surface)),
                }
            )
    path.with_name("prompts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts),
        encoding="utf-8",
    )
    manifest = {
        "n": len(records),
        "seed": seed,
        "case_type": "B",
        "gold_label": "UNKNOWN",
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": template_sha256(),
        "prompt_variant": next(name for name, item in PROMPT_VARIANTS.items() if item is ACTIVE),
        "source_runs": [f"{spec['slug']}-{surface}" for spec in MODELS for surface in SURFACES],
        "sample_ids": [item["sample_id"] for item in records],
        "model_run": False,
    }
    path.with_name("sample_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _generate_llama(prompt: str, max_new_tokens: int, timeout: int) -> tuple[str, dict[str, Any]]:
    body = json.dumps(llama_request(prompt, max_new_tokens)).encode("utf-8")
    request = urllib.request.Request(LLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    message = payload["choices"][0]["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    usage = payload.get("usage") or {}
    return content or reasoning, {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "latency_seconds": time.perf_counter() - started,
        "reasoning_content": reasoning or None,
        "finish_reason": payload["choices"][0].get("finish_reason"),
    }


class LlamaServer:
    def __init__(self, model_path: str, context: int):
        self.model_path = model_path
        self.context = context
        self.process = None

    def start(self) -> None:
        import subprocess

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        log_path = TRACE_ROOT / "llama-server.log"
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
                str(self.context),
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
    return {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def run_surface(
    spec: dict[str, str],
    surface: str,
    records: list[dict[str, Any]],
    generator,
    max_new_tokens: int,
) -> Path:
    output_dir = TRACE_ROOT / f"{spec['slug']}-{surface}"
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    done = _load_done(prediction_path)
    pending = [item for item in records if item["sample_id"] not in done]
    print(f"{spec['slug']} {surface}: {len(done)} done, {len(pending)} pending", flush=True)
    with prediction_path.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(pending, start=1):
            prompt = render_trace(prompt_record(item, surface))
            extra = {
                "dataset": DATASET_NAME,
                "surface": surface,
                "model_id": spec["model_id"],
                "max_new_tokens": max_new_tokens,
                "prompt_variant": next(name for name, item in PROMPT_VARIANTS.items() if item is ACTIVE),
            }
            try:
                raw, usage = generator(prompt)
                status = "SUCCESS"
            except Exception as exc:  # noqa: BLE001 — one sample stays in the file
                raw = None
                usage = {"error": f"{type(exc).__name__}: {exc}"}
                status = "RUN_FAILED"
            prediction = {
                "sample_id": item["sample_id"],
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": template_sha256(),
                "raw_output": raw,
                "predicted_label": parse_trace_answer(raw) if status == "SUCCESS" else "invalid_output",
                "run_status": status,
                "gold_label": None,
                **extra,
                **usage,
            }
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{spec['slug']} {surface} {len(done) + index}/{len(records)} {prediction['predicted_label']}", flush=True)
    return prediction_path


def run_models(records: list[dict[str, Any]], model: str, max_new_tokens: int, context: int, timeout: int) -> None:
    selected = MODELS if model == "all" else tuple(item for item in MODELS if item["slug"] == model)
    for spec in selected:
        server = None
        loaded = None
        try:
            if spec["backend"] == "transformers":
                loaded = LocalQwen(
                    {
                        "model_path": spec["model_path"],
                        "do_sample": False,
                        "temperature": 0,
                        "top_p": None,
                        "batch_size": 1,
                        "enable_thinking": False,
                        "max_new_tokens": max_new_tokens,
                        "seed": SEED,
                        "trust_remote_code": False,
                        "device": "cuda",
                        "dtype": "bfloat16",
                    }
                )
                loaded.load()
                generator = lambda prompt, model=loaded: _generate_transformers(model, prompt)
            else:
                server = LlamaServer(spec["model_path"], context)
                server.start()
                generator = lambda prompt: _generate_llama(prompt, max_new_tokens, timeout)
            for surface in SURFACES:
                run_surface(spec, surface, records, generator, max_new_tokens)
        finally:
            if loaded is not None:
                loaded.close()
            if server is not None:
                server.stop()


def load_sample(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.evalkit.negdisj_b_trace")
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--model", choices=tuple(item["slug"] for item in MODELS) + ("all",), default="all")
    parser.add_argument(
        "--prompt-order",
        choices=tuple(PROMPT_VARIANTS),
        default="reasoning-first",
        help="reasoning-first asks for Reasoning then Answer; answer-first reverses that order.",
    )
    parser.add_argument(
        "--reuse-sample",
        type=Path,
        default=None,
        help="Reuse an existing sample JSONL instead of drawing a new one.",
    )
    parser.add_argument("--run", action="store_true", help="Call the local models. Omit this to only write the sample.")
    args = parser.parse_args(argv)
    configure_variant(args.prompt_order)
    if args.context < args.max_new_tokens + 512:
        raise ValueError("--context must leave room for the prompt above --max-new-tokens")
    if args.reuse_sample is not None:
        records = load_sample(args.reuse_sample)
        if len(records) != args.n:
            raise ValueError(f"--reuse-sample has {len(records)} rows, expected {args.n}")
    else:
        records = sample_b_errors(args.n, args.seed)
    sample_path = TRACE_ROOT / f"sample{args.n}.jsonl"
    write_sample(sample_path, records, args.seed)
    print(f"wrote {len(records)} case B errors to {sample_path}", flush=True)
    print(f"prompt order: {args.prompt_order}; version: {PROMPT_VERSION}", flush=True)
    print("sample ids: " + ", ".join(item["sample_id"] for item in records), flush=True)
    if args.run:
        run_models(records, args.model, args.max_new_tokens, args.context, args.timeout)
    else:
        print(
            f"models not called. max_new_tokens is set to {args.max_new_tokens}. "
            "Add --run after choosing the limit.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

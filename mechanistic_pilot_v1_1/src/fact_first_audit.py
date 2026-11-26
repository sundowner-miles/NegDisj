"""Token-position audit and attention-sink measurement for fact-first formal prompts.

Position audit uses tokenizers only. The sink measurement runs an eager forward
on 4B and 9B and keeps column means, not full attention matrices. 27B is
position-only: the GGUF server does not return attention.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "fact": {
        "data": ROOT / "data" / "negdisj" / "formal_families300.jsonl",
        "out": ROOT / "reports" / "fact_first_position_sink",
        "kb_order": "fact_then_rule",
        "title": "Fact-first token 位置与 attention sink",
        "blurb": "数据是 `data/negdisj/formal_families300.jsonl`，事实在前、规则在后，300 个家族 × A/B/C/D。",
    },
    "rule": {
        "data": ROOT / "data" / "negdisj" / "rule_first" / "formal_families300.jsonl",
        "out": ROOT / "reports" / "rule_first_position_sink",
        "kb_order": "rule_then_fact",
        "title": "Rule-first token 位置与 attention sink",
        "blurb": "数据是 `data/negdisj/rule_first/formal_families300.jsonl`，规则在前、事实在后，300 个家族 × A/B/C/D。家族、映射和金标与 fact-first 相同，只调换了两条知识库句子的顺序。",
    },
}
DATA = DATASETS["fact"]["data"]
OUT = DATASETS["fact"]["out"]
KB_ORDER = DATASETS["fact"]["kb_order"]
REPORT_TITLE = DATASETS["fact"]["title"]
REPORT_BLURB = DATASETS["fact"]["blurb"]
LLAMA_SERVER = Path("/root/autodl-tmp/llama.cpp/build/bin/llama-server")
LLAMA_MODEL = Path("/root/autodl-tmp/models/Qwen/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf")
LLAMA_URL = "http://127.0.0.1:8081"
MODELS = {
    "qwen35-4b": Path("/root/autodl-tmp/models/Qwen/Qwen3.5-4B"),
    "qwen35-9b": Path("/root/autodl-tmp/models/Qwen/Qwen3.5-9B"),
}

import sys

sys.path.insert(0, str(ROOT / "mechanistic_pilot_v1_1" / "src"))
from prompt_builder import render_user  # noqa: E402


def read_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def harmonic(n: int) -> float:
    return sum(1.0 / k for k in range(1, n + 1))


def causal_uniform(position: int, length: int) -> float:
    """Mean attention a key would receive if every query were uniform over its past."""
    if length <= position:
        return 0.0
    total = harmonic(length) - (harmonic(position) if position else 0.0)
    return total / (length - position)


def locate(chat: str, offsets: list[tuple[int, int]], ids: list[int], strings: list[str]) -> dict[str, Any]:
    def at(char_index: int) -> int | None:
        for index, (left, right) in enumerate(offsets):
            if right > left and left <= char_index < right:
                return index
        return None

    negations = []
    for index, (left, right) in enumerate(offsets):
        if right > left and "¬" in chat[left:right]:
            negations.append(index)
    query_header = chat.find("\nQuery:\n")
    query_at = at(query_header + len("\nQuery:\n")) if query_header >= 0 else None
    line1 = chat.find("\n1. ")
    im_start = [index for index, token in enumerate(strings) if token == "<|im_start|>" or "im_start" in token]
    return {
        "prompt_tokens": len(ids),
        "first_index": 0,
        "first_token_id": ids[0],
        "first_token": strings[0],
        "bos_index": None,
        "im_start_indexes": im_start,
        "domain_index": at(chat.find("Domain:")),
        "case_start": at(line1) if line1 >= 0 else None,
        "negation_indexes": negations,
        "query_index": query_at,
        "negation_relative": [index - at(line1) for index in negations] if line1 >= 0 and at(line1) is not None else [],
    }


def audit_hf() -> None:
    from transformers import AutoTokenizer

    rows = read_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    encoded: dict[str, dict[str, list[int]]] = {}
    records = []
    for model_id, path in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        bos = tokenizer.bos_token_id
        encoded[model_id] = {}
        for row in rows:
            user = render_user(row)
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            batch = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(batch["input_ids"])
            offsets = [tuple(pair) for pair in batch["offset_mapping"]]
            strings = tokenizer.convert_ids_to_tokens(ids)
            found = locate(chat, offsets, ids, strings)
            found.update(
                {
                    "sample_id": row["sample_id"],
                    "family_id": row["family_id"],
                    "case_type": row["case_type"],
                    "model_id": model_id,
                    "bos_token_id": bos,
                    "surface": "formal",
                    "kb_order": KB_ORDER,
                }
            )
            records.append(found)
            encoded[model_id][row["sample_id"]] = ids
        print(f"positions {model_id} {len(rows)}", flush=True)
    (OUT / "positions_hf.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    mismatch = []
    for sample_id, ids in encoded["qwen35-4b"].items():
        other = encoded["qwen35-9b"][sample_id]
        if ids != other:
            mismatch.append(sample_id)
    summary = {
        "rows": len(rows),
        "full_id_mismatches_4b_9b": mismatch,
        "bos_token_id": records[0]["bos_token_id"],
    }
    (OUT / "positions_hf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def piece_bytes(piece: Any) -> bytes:
    if isinstance(piece, str):
        return piece.encode("utf-8")
    if isinstance(piece, list):
        return bytes(int(value) for value in piece)
    return str(piece).encode("utf-8")


def piece_text(piece: Any) -> str:
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list):
        return bytes(int(value) for value in piece).decode("utf-8", errors="replace")
    return str(piece)


def audit_27b() -> None:
    import subprocess

    rows = read_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "llama-server.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            str(LLAMA_SERVER),
            "-m",
            str(LLAMA_MODEL),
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
    try:
        deadline = time.time() + 300
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited {process.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(LLAMA_URL + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2)
        else:
            raise TimeoutError("llama-server did not become ready")
        hf = {
            json.loads(line)["sample_id"]: json.loads(line)
            for line in (OUT / "positions_hf.jsonl").read_text(encoding="utf-8").splitlines()
            if json.loads(line)["model_id"] == "qwen35-4b"
        }
        sink_path = OUT / "positions_27b.jsonl"
        done = set()
        if sink_path.exists():
            done = {json.loads(line)["sample_id"] for line in sink_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        with sink_path.open("a", encoding="utf-8") as handle_out:
            for index, row in enumerate(rows, start=1):
                if row["sample_id"] in done:
                    continue
                user = render_user(row)
                templated = post_json(
                    LLAMA_URL + "/apply-template",
                    {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": False}},
                )
                chat = templated["prompt"]
                tokenized = post_json(
                    LLAMA_URL + "/tokenize",
                    {"content": chat, "add_special": False, "parse_special": True, "with_pieces": True},
                )
                tokens = tokenized["tokens"]
                chat_bytes = chat.encode("utf-8")
                byte_to_char: list[int] = []
                for char_index, char in enumerate(chat):
                    byte_to_char.extend([char_index] * len(char.encode("utf-8")))
                cursor = 0
                offsets = []
                ids = []
                strings = []
                for token in tokens:
                    raw = piece_bytes(token["piece"])
                    ids.append(int(token["id"]))
                    strings.append(piece_text(token["piece"]))
                    at = chat_bytes.find(raw, cursor) if raw else -1
                    if at < 0 or at + len(raw) > len(byte_to_char):
                        offsets.append((-1, -1))
                        continue
                    offsets.append((byte_to_char[at], byte_to_char[at + len(raw) - 1] + 1))
                    cursor = at + len(raw)
                found = locate(chat, offsets, ids, strings)
                reference = hf[row["sample_id"]]
                found.update(
                    {
                        "sample_id": row["sample_id"],
                        "family_id": row["family_id"],
                        "case_type": row["case_type"],
                        "model_id": "qwen38-27b",
                        "bos_token_id": None,
                        "surface": "formal",
                        "kb_order": KB_ORDER,
                        "matches_4b": (
                            found["prompt_tokens"] == reference["prompt_tokens"]
                            and found["case_start"] == reference["case_start"]
                            and found["negation_indexes"] == reference["negation_indexes"]
                            and found["query_index"] == reference["query_index"]
                            and found["first_token_id"] == reference["first_token_id"]
                        ),
                    }
                )
                handle_out.write(json.dumps(found, ensure_ascii=False) + "\n")
                handle_out.flush()
                if index == 1 or index % 100 == 0 or index == len(rows):
                    print(f"27b {index}/{len(rows)} match={found['matches_4b']}", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["sample_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def run_sink(model_id: str) -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    positions = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in (OUT / "positions_hf.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["model_id"] == model_id
    }
    rows = read_rows()
    out_path = OUT / f"sink_{model_id}.jsonl"
    done = load_done(out_path)
    tokenizer = AutoTokenizer.from_pretrained(MODELS[model_id], trust_remote_code=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODELS[model_id],
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for config in (model.config, getattr(model.config, "text_config", None), model.model.language_model.config):
        if config is not None and hasattr(config, "_attn_implementation"):
            config._attn_implementation = "eager"
    captured: list[tuple[int, torch.Tensor]] = []

    def hook(module, _args, output):
        weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if weights is None:
            captured.append((int(module.layer_idx), None))
            return
        captured.append((int(module.layer_idx), weights.detach()))

    for layer in model.model.language_model.layers:
        if getattr(layer, "block_type", "") == "full_attention":
            layer.self_attn.register_forward_hook(hook)
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            if row["sample_id"] in done:
                continue
            user = render_user(row)
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            encoded = {key: value.to("cuda") if hasattr(value, "to") else value for key, value in encoded.items()}
            captured.clear()
            with torch.inference_mode():
                model(**encoded, use_cache=False)
            length = int(encoded["input_ids"].shape[-1])
            place = positions[row["sample_id"]]
            keys = {
                "first": 0,
                "case_start": place["case_start"],
                "query": place["query_index"],
            }
            for offset, neg_at in enumerate(place["negation_indexes"]):
                keys[f"negation_{offset}"] = neg_at
            layers = []
            missing = False
            for layer_idx, weights in captured:
                if weights is None:
                    missing = True
                    continue
                sheet = weights[0].float()
                layer_row = {"layer": layer_idx, "heads": int(sheet.shape[0])}
                for name, position in keys.items():
                    if position is None:
                        continue
                    column = sheet[:, position:, position]
                    received = column.mean(dim=-1)
                    last = sheet[:, -1, position]
                    layer_row[name] = {
                        "index": position,
                        "received_mean": float(received.mean()),
                        "received_max_head": float(received.max()),
                        "last_mean": float(last.mean()),
                        "last_max_head": float(last.max()),
                        "baseline": causal_uniform(position, length),
                    }
                layers.append(layer_row)
                del sheet
            record = {
                "sample_id": row["sample_id"],
                "family_id": row["family_id"],
                "case_type": row["case_type"],
                "model_id": model_id,
                "prompt_tokens": length,
                "attention_missing": missing,
                "layers": layers,
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if index == 1 or index % 50 == 0 or index == len(rows):
                elapsed = time.perf_counter() - started
                print(f"{model_id} {index}/{len(rows)} {elapsed:.1f}s", flush=True)
    del model
    torch.cuda.empty_cache()


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def negation_roles_by_case(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Map negation_0, negation_1, ... to fact or rule side, in prompt order."""
    seen: dict[str, dict[str, str]] = {}
    for row in rows:
        case = row["case_type"]
        if case in seen:
            continue
        labels = []
        for statement in row["knowledge_base_ast"]:
            if statement["op"] == "not":
                labels.append("事实 ¬")
            elif statement["op"] == "or":
                if statement["left"]["op"] == "not":
                    labels.append("规则左支 ¬")
                if statement["right"]["op"] == "not":
                    labels.append("规则右支 ¬")
        seen[case] = {f"negation_{index}": label for index, label in enumerate(labels)}
    return seen


def use_dataset(name: str) -> None:
    global DATA, OUT, KB_ORDER, REPORT_TITLE, REPORT_BLURB
    spec = DATASETS[name]
    DATA = spec["data"]
    OUT = spec["out"]
    KB_ORDER = spec["kb_order"]
    REPORT_TITLE = spec["title"]
    REPORT_BLURB = spec["blurb"]


def write_report() -> None:
    hf_rows = [json.loads(line) for line in (OUT / "positions_hf.jsonl").read_text(encoding="utf-8").splitlines()]
    rows_27 = []
    path_27 = OUT / "positions_27b.jsonl"
    if path_27.exists():
        rows_27 = [json.loads(line) for line in path_27.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in hf_rows:
        if row["model_id"] == "qwen35-4b":
            by_case[("qwen35-4b", row["case_type"])].append(row)
    lines = [
        f"# {REPORT_TITLE}",
        "",
        REPORT_BLURB,
        "Case 起点是知识库第一条 `1.` 所在行的换行 token。`¬` 的相对位置是该 token 下标减去 Case 起点。",
        "4B 与 9B 使用各自的 tokenizer。27B 使用 llama-server 的模板和词表。",
        "",
        "## 位置",
        "",
    ]
    summary = json.loads((OUT / "positions_hf_summary.json").read_text(encoding="utf-8"))
    lines.append(f"4B 与 9B 整段 token id 不一致的样本：{len(summary['full_id_mismatches_4b_9b'])}。")
    lines.append(f"两个 HF 词表的 bos_token_id：{summary['bos_token_id']}。序列第 0 位是 `<|im_start|>`。")
    if rows_27:
        matched = sum(1 for row in rows_27 if row.get("matches_4b"))
        lines.append(f"27B 与 4B 在 prompt 长度、第 0 位 token id、Case 起点、`¬` 下标、Query 下标上一致：{matched}/{len(rows_27)}。")
    lines.append("")
    lines.append("| Case | 样本 | token 数 | 第 0 位 | Case 起点 | ¬ 下标 | ¬ 相对位置 | Query |")
    lines.append("|---|---:|---:|---|---:|---|---|---:|")
    for case in ("A", "B", "C", "D"):
        group = by_case[("qwen35-4b", case)]
        def uniq(field: str) -> str:
            values = Counter(json.dumps(row[field], ensure_ascii=False) for row in group)
            def show(raw: str) -> str:
                value = json.loads(raw)
                if isinstance(value, list):
                    return ", ".join(str(item) for item in value)
                return str(value).replace("<|im_start|>", "im_start")
            if len(values) == 1:
                return show(next(iter(values)))
            return "；".join(f"{show(key)}×{count}" for key, count in values.most_common(6))
        lines.append(
            f"| {case} | {len(group)} | {uniq('prompt_tokens')} | {uniq('first_token')} | {uniq('case_start')} | {uniq('negation_indexes')} | {uniq('negation_relative')} | {uniq('query_index')} |"
        )
    lines.extend(
        [
            "",
            "## Attention sink",
            "",
            "只在 8 个 full attention 层上有权重，层号 3、7、11、15、19、23、27、31。其余层是 linear attention，没有这项质量。",
            "每个 key 的 received 是所有能看见它的 query 行在该列上的平均值，再对头取平均。baseline 是因果均匀注意力下同一列的期望。last 是 prompt 最后一个 token 分到该 key 的质量。",
            "27B 的 GGUF 服务不返回 attention，所以 sink 只有 4B 和 9B。",
            "",
        ]
    )
    for model_id in ("qwen35-4b", "qwen35-9b"):
        path = OUT / f"sink_{model_id}.jsonl"
        if not path.exists():
            lines.append(f"{model_id} 还没有 sink 记录。")
            continue
        sink_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        lines.append(f"### {model_id}（{len(sink_rows)} 条）")
        lines.append("")
        lines.append("| Case | 位置 | 下标 | received | baseline | received/baseline | last | 单头最大 received |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        role_names = negation_roles_by_case(read_rows())
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sink_rows:
            grouped[row["case_type"]].append(row)
        for case in ("A", "B", "C", "D"):
            group = grouped.get(case, [])
            if not group:
                continue
            names = [key for key in group[0]["layers"][0] if key not in ("layer", "heads")]
            for name in names:
                received, baseline, last, max_head = [], [], [], []
                indexes = []
                for row in group:
                    for layer in row["layers"]:
                        item = layer[name]
                        received.append(item["received_mean"])
                        baseline.append(item["baseline"])
                        last.append(item["last_mean"])
                        max_head.append(item["received_max_head"])
                        indexes.append(item["index"])
                base = _mean(baseline)
                rec = _mean(received)
                label = {"first": "第 0 位", "case_start": "Case 起点", "query": "Query"}.get(name, role_names[case].get(name, name))
                lines.append(
                    f"| {case} | {label} | {indexes[0]} | {rec:.4f} | {base:.4f} | {rec / base if base else float('nan'):.2f} | {_mean(last):.4f} | {max(max_head):.4f} |"
                )
        lines.append("")
        lines.append("第 0 位 received 的层均值：")
        lines.append("")
        for case in ("A",):
            group = grouped.get(case, [])
            if not group:
                continue
            per_layer: dict[int, list[float]] = defaultdict(list)
            for row in group:
                for layer in row["layers"]:
                    per_layer[layer["layer"]].append(layer["first"]["received_mean"])
            bits = [f"L{layer} {_mean(values):.3f}" for layer, values in sorted(per_layer.items())]
            lines.append(f"- Case A：{'，'.join(bits)}")
        lines.append("")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "report.md", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("positions", "positions-27b", "sink", "report"))
    parser.add_argument("--model", default="qwen35-4b")
    parser.add_argument("--dataset", choices=("fact", "rule"), default="fact")
    args = parser.parse_args()
    use_dataset(args.dataset)
    if args.mode == "positions":
        audit_hf()
    elif args.mode == "positions-27b":
        audit_27b()
    elif args.mode == "sink":
        run_sink(args.model)
    else:
        write_report()

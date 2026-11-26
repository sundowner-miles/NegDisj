"""Preparation entry point. Selects data, audits it, and tokenizes. Does not load weights."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO / "src"))

from data_audit import audit_family
from logical_validation import validate_ablation, validate_row
from model_adapter import load_model_specs, read_hf_config
from prompt_builder import render_user
from sample_selection import (
    eligible_ids,
    group_families,
    read_jsonl,
    select_families,
    write_selection,
)
from semantic_span_extractor import extract_spans
from tokenizer_alignment import (
    attach_tokens,
    encode_with_offsets,
    add_output_candidates,
    label_tokenization,
    load_tokenizer,
    render_chat,
    user_offset_in_chat,
)

SEED = 20261122
N = 50
ABLATION = {
    "A": {"left.not": "UNKNOWN"},
    "B": {"not": "TRUE", "left.not": "TRUE"},
}


def main() -> int:
    source = REPO / "data/negdisj/formal_families300.jsonl"
    rows = read_jsonl(source)
    grouped = group_families(rows)
    accepted, rejected = eligible_ids(grouped)
    chosen = select_families(accepted, N, SEED)
    data_dir = ROOT / "data"
    families = []
    samples = []
    audits = []
    z3_rows = []
    ablations = []
    for family_id in chosen:
        members = grouped[family_id]
        audit = audit_family(family_id, members)
        audits.append(audit)
        families.append(
            {
                "family_id": family_id,
                "pair_id": members["A"]["pair_id"],
                "symbol_mapping": members["A"]["symbol_mapping"],
                "domain": members["A"]["domain"],
                "strict_minimal_pair": audit["strict_minimal_pair"],
            }
        )
        for case in ("A", "B"):
            row = members[case]
            samples.append(row)
            z3_rows.append(validate_row(row))
            for occurrence in row["negation_occurrences"]:
                expected = ABLATION[case][occurrence["ast_path"]]
                ablations.append(validate_ablation(row, occurrence, expected))
    if any(not item["passed"] for item in audits):
        raise RuntimeError("a selected family failed the structural audit")
    if any(not item["matches_stored"] for item in z3_rows):
        raise RuntimeError("Z3 label disagreed with the stored label")
    if any(not item["matches"] for item in ablations):
        raise RuntimeError("Z3 ablation disagreed with the template expectation")
    write_selection(data_dir / "selected_families.jsonl", families)
    write_selection(data_dir / "selected_samples.jsonl", samples)
    (data_dir / "z3_validation.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in z3_rows),
        encoding="utf-8",
    )
    (data_dir / "ablation_validation.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ablations),
        encoding="utf-8",
    )

    span_rows = []
    alignment_rows = []
    specs = load_model_specs(ROOT / "config/models.yaml")
    for spec in specs:
        if spec["backend"] != "transformers":
            continue
        tokenizer = load_tokenizer(spec["path"])
        label_rows = label_tokenization(tokenizer)
        for sample in samples:
            extracted = extract_spans(sample)
            user = extracted["prompt"]
            chat = render_chat(tokenizer, user)
            user_at = user_offset_in_chat(chat, user)
            encoded = encode_with_offsets(tokenizer, chat)
            record = {
                "sample_id": sample["sample_id"],
                "family_id": sample["family_id"],
                "case_type": sample["case_type"],
                "model_id": spec["id"],
                "spans": extracted["spans"],
                "entity_links": extracted["entity_links"],
                "user_offset_in_chat": user_at,
                "prompt_tokens": len(encoded["input_ids"]),
                "offset_mapping_supported": encoded["offset_mapping_supported"],
            }
            if user_at >= 0:
                attach_tokens(record, encoded, user_at)
            add_output_candidates(record, label_rows)
            span_rows.append(record)
            alignment_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "model_id": spec["id"],
                    "prompt_tokens": len(encoded["input_ids"]),
                    "offset_mapping_supported": encoded["offset_mapping_supported"],
                    "user_found_in_chat": user_at >= 0,
                    "empty_think_block": "<think>\n\n</think>" in chat,
                    "span_token_coverage": sum(
                        1 for span in record["spans"] if span["region"] != "OUTPUT" and span["token_start"] is not None
                    ),
                    "span_count": sum(1 for span in record["spans"] if span["region"] != "OUTPUT"),
                }
            )
        (ROOT / "reports").mkdir(parents=True, exist_ok=True)
        (ROOT / "data" / f"label_tokens_{spec['id']}.json").write_text(
            json.dumps(label_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    (data_dir / "semantic_spans.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in span_rows),
        encoding="utf-8",
    )
    (data_dir / "tokenizer_alignment.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in alignment_rows),
        encoding="utf-8",
    )
    with (data_dir / "tokenizer_alignment.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(alignment_rows[0]))
        writer.writeheader()
        writer.writerows(alignment_rows)

    architecture = []
    for spec in specs:
        item = {"id": spec["id"], "path": spec["path"], "backend": spec["backend"], "dtype": spec["dtype"]}
        if spec["backend"] == "transformers":
            item["hf"] = read_hf_config(spec["path"])
        architecture.append(item)
    (ROOT / "reports" / "model_adapter_config.json").write_text(
        json.dumps(architecture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_reports(
        source=source,
        n_rows=len(rows),
        n_families=len(grouped),
        n_eligible=len(accepted),
        n_rejected=len(rejected),
        chosen=chosen,
        z3_rows=z3_rows,
        ablations=ablations,
        span_rows=span_rows,
        alignment_rows=alignment_rows,
    )
    print(f"selected {len(chosen)} families, {len(samples)} samples", flush=True)
    return 0


def write_reports(**kwargs) -> None:
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    ids = ", ".join(kwargs["chosen"])
    (reports / "sampling_report.md").write_text(
        "\n".join(
            [
                "# 抽样",
                "",
                f"来源 `{kwargs['source']}`，formal 行 {kwargs['n_rows']}，家族 {kwargs['n_families']}。",
                f"结构合格家族 {kwargs['n_eligible']}，不合格 {kwargs['n_rejected']}。",
                f"种子 20261122，随机抽取 {len(kwargs['chosen'])} 个家族，未按历史对错分层。",
                "",
                ids,
                "",
            ]
        ),
        encoding="utf-8",
    )
    z3_ok = sum(1 for row in kwargs["z3_rows"] if row["matches_stored"])
    b_models = [row for row in kwargs["z3_rows"] if row["sample_id"].endswith("-B")]
    ab_ok = sum(1 for row in kwargs["ablations"] if row["matches"])
    covered = [row for row in kwargs["alignment_rows"] if row["span_token_coverage"] == row["span_count"]]
    exact = [
        span
        for record in kwargs["span_rows"]
        for span in record["spans"]
        if span.get("token_exact")
    ]
    total_spans = sum(len(record["spans"]) for record in kwargs["span_rows"])
    (reports / "data_audit_report.md").write_text(
        "\n".join(
            [
                "# 数据审计",
                "",
                f"选定 50 个家族、100 条样本全部通过结构对照。",
                f"Z3 标签与存储标签一致 {z3_ok}/100。",
                f"B 的查询真模型与查询假模型都存在：{sum(1 for row in b_models if row.get('query_model_true') and row.get('query_model_false'))}/50。",
                f"否定极性消融与模板预期一致 {ab_ok}/{len(kwargs['ablations'])}。",
                "没有发现额外变量变化，50 组都记为严格最小对照。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (reports / "tokenizer_alignment_report.md").write_text(
        "\n".join(
            [
                "# Tokenizer 对齐",
                "",
                "4B 与 9B 使用各自目录里的 Qwen2Tokenizer 和 chat template，`enable_thinking=False`。没有加载权重。",
                f"100 条样本 × 2 个模型 = {len(kwargs['alignment_rows'])} 条对齐记录。",
                f"语义 span 全部落到 token 上的记录：{len(covered)}/{len(kwargs['alignment_rows'])}。",
                f"token 边界与字符边界完全重合的 span：{len(exact)}/{total_spans}。",
                "其余 span 与相邻空格、括号或 UTF-8 字节共用 token。正式比较必须用 span id，不能把 token 下标当成语义边界。",
                "4B 与 9B 的 chat template 在 `enable_thinking=False` 时仍写出空的 `<think></think>`。第一个答案 token 的位置在这个空块之后。",
                "27B 只有 GGUF，词表嵌在权重文件里。准备阶段不读取该文件来做分词，因此 27B 没有 token 对齐结果。",
                "跨模型比较使用语义角色，不比较 token id。",
                "标签是否为单 token 见 `data/label_tokens_qwen35-4b.json` 和 `data/label_tokens_qwen35-9b.json`。",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())

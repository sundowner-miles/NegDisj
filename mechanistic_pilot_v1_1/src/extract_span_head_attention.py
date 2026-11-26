"""Extract per-span head x layer attention rows for span-level diff heatmaps.

For each sample, runs one eager forward pass and records, per full-attention
layer and head:
  out_mass[layer, head, span, bucket] : attention row of the target span's
      position(s), aggregated into semantic key buckets (11 prompt roles +
      final + context). Rows sum to ~1 over buckets.
  in_final[layer, head, span]         : attention the final position pays to
      the target span's token(s).

Requires GPU and MECHANISTIC_FORMAL_RUN=1 (same guard as formal_run.py).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from formal_run import (
    ROLES,
    ROOT,
    encode_prompt,
    indexes_for,
    load_samples,
    read_jsonl,
    render_user,
    require_formal_run,
    set_attention,
)

SPECS = {
    "qwen35-4b": {"id": "qwen35-4b", "path": "/root/autodl-tmp/models/Qwen/Qwen3.5-4B"},
    "qwen35-9b": {"id": "qwen35-9b", "path": "/root/autodl-tmp/models/Qwen/Qwen3.5-9B"},
}
TARGET_SPANS = ("rule_left_negation", "rule_left_individual", "fact_predicate", "final")
BUCKETS = tuple(ROLES) + ("context",)


class SpanCapture:
    def __init__(self, n_layers: int, n_heads: int) -> None:
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.spans: dict[str, dict[str, Any]] = {}
        self.final_index = 0
        self.seq_len = 0
        self.out_mass = np.zeros((n_layers, n_heads, len(TARGET_SPANS), len(BUCKETS)), dtype=np.float32)
        self.in_final = np.zeros((n_layers, n_heads, len(TARGET_SPANS)), dtype=np.float32)
        self.seen: set[int] = set()
        self._key_pos: dict[str, list[int]] = {}
        self._query_pos: dict[str, list[int]] = {}

    def bind(self, spans: dict[str, dict[str, Any]], final_index: int, seq_len: int) -> None:
        self.spans = spans
        self.final_index = final_index
        self.seq_len = seq_len
        self.out_mass[:] = 0
        self.in_final[:] = 0
        self.seen.clear()
        self._key_pos = {role: indexes_for(spans, (role,), final_index) for role in ROLES}
        covered = sorted({p for positions in self._key_pos.values() for p in positions})
        self._key_pos["context"] = [p for p in range(seq_len) if p not in set(covered)]
        self._query_pos = {name: indexes_for(spans, (name,), final_index) for name in TARGET_SPANS}

    def hook(self, layer_slot: int):
        def capture(_module, _args, output):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                return
            matrix = weights[0].detach().float()  # [heads, q, k]
            for head in range(matrix.shape[0]):
                sheet = matrix[head]
                for si, name in enumerate(TARGET_SPANS):
                    q_at = self._query_pos[name]
                    if not q_at:
                        continue
                    rows = sheet[q_at]  # [nq, k]
                    for bi, bucket in enumerate(BUCKETS):
                        k_at = self._key_pos[bucket]
                        if k_at:
                            self.out_mass[layer_slot, head, si, bi] = float(rows[:, k_at].sum(dim=-1).mean())
                    k_at = self._key_pos.get(name) if name != "final" else [self.final_index]
                    if k_at:
                        self.in_final[layer_slot, head, si] = float(sheet[self.final_index, k_at].sum())
            self.seen.add(layer_slot)
            del matrix

        return capture


def run_model(spec: dict[str, Any], samples: list[dict[str, Any]], span_rows: list[dict[str, Any]]) -> None:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    out_dir = ROOT / "outputs" / "span_head" / spec["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], trust_remote_code=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        spec["path"],
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    model.eval()
    set_attention(model, "eager")
    text = model.model.language_model
    full_slots = [i for i, layer in enumerate(text.layers) if getattr(layer, "block_type", "") == "full_attention"]
    n_heads = int(model.config.text_config.num_attention_heads) if hasattr(model.config, "text_config") else int(model.config.num_attention_heads)
    capture = SpanCapture(len(full_slots), n_heads)
    for slot, index in enumerate(full_slots):
        text.layers[index].self_attn.register_forward_hook(capture.hook(slot))
    by_sample = {row["sample_id"]: row for row in span_rows if row["model_id"] == spec["id"]}
    started = time.perf_counter()
    for index, row in enumerate(samples, start=1):
        target = out_dir / f"{row['sample_id']}.npz"
        if target.is_file():
            continue
        user = render_user(row)
        encoded = encode_prompt(tokenizer, user, model.device)
        seq_len = int(encoded["input_ids"].shape[-1])
        spans = span_index_local(by_sample[row["sample_id"]]["spans"])
        capture.bind(spans, seq_len - 1, seq_len)
        with torch.no_grad():
            model(**encoded)
        if len(capture.seen) != len(full_slots):
            raise RuntimeError(f"{row['sample_id']}: captured {len(capture.seen)}/{len(full_slots)} layers")
        np.savez_compressed(
            target,
            out_mass=capture.out_mass,
            in_final=capture.in_final,
            layers=np.array(full_slots),
            target_spans=np.array(TARGET_SPANS),
            buckets=np.array(BUCKETS),
        )
        if index == 1 or index % 10 == 0 or index == len(samples):
            rate = (time.perf_counter() - started) / index
            print(f"{spec['id']} {index}/{len(samples)} {row['sample_id']} ({rate:.1f}s/sample)", flush=True)
    manifest = {
        "model_id": spec["id"],
        "full_attention_layers": full_slots,
        "n_heads": n_heads,
        "target_spans": list(TARGET_SPANS),
        "buckets": list(BUCKETS),
        "attention": "eager",
        "note": "out_mass rows are distributions over key buckets; in_final is mass from the final position",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def span_index_local(spans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {span["span_id"]: span for span in spans}


def main() -> int:
    require_formal_run()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=("all", "qwen35-4b", "qwen35-9b"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    samples = load_samples(args.limit)
    span_rows = read_jsonl(ROOT / "data" / "semantic_spans.jsonl")
    chosen = list(SPECS) if args.model == "all" else [args.model]
    for model_id in chosen:
        print(f"start {model_id}", flush=True)
        run_model(SPECS[model_id], samples, span_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

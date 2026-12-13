"""Prompt-end sensitivity for every v3.3 propositional model that can run a forward.

Sensitivity is the same US_U as the underdetermination experiment: a family counts
as sensitive at a layer when both polarity-flip distances exceed the
atom-substitution distances (UNKNOWN–TRUE and UNKNOWN–FALSE). The table uses
decoder-block outputs only. Qwen3.5-4B/9B are read from the existing
layerwise metrics. Qwen3.8-27B is GGUF and Llama-3.1-8B has no local weights,
so their sensitivity cells stay empty.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/underdet_sensitivity/prompt_end_table"
PROMPT = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt"
DATASETS = {
    "disjunction": ROOT / "data/negdisj/fact_first_8case_prop/formal_families300.jsonl",
    "conditional": ROOT / "data/negdisj/fact_first_8case_prop_cond/formal_families300.jsonl",
}
PAIRS = ROOT / "reports/underdet_sensitivity/pairs.jsonl"
LAYERWISE = ROOT / "reports/underdet_sensitivity/layerwise_metrics.csv"
CASES = ("A", "B", "C", "D", "E", "F", "G", "H")
EVAL = {
    "disjunction": ROOT / "pilot_runs/negdisj-fact-first-8case-prop-v33",
    "conditional": ROOT / "pilot_runs/negdisj-fact-first-8case-prop-cond-v33",
}
MODELS = (
    {
        "slug": "qwen35-4b",
        "display": "Qwen3.5-4B",
        "source": "existing",
    },
    {
        "slug": "qwen35-9b",
        "display": "Qwen3.5-9B",
        "source": "existing",
    },
    {
        "slug": "qwen38-27b",
        "display": "Qwen3.8-27B",
        "source": "unavailable",
        "reason": "只有 GGUF，不能读取逐层隐藏状态",
    },
    {
        "slug": "gemma3-4b",
        "display": "Gemma3-4B",
        "source": "extract",
        "path": "/root/autodl-tmp/models/Gemma/gemma-3-4b-it",
        "layers": 34,
        "hidden": 2560,
    },
    {
        "slug": "gemma3-12b",
        "display": "Gemma3-12B",
        "source": "extract",
        "path": "/root/autodl-tmp/models/Gemma/gemma-3-12b-it",
        "layers": 48,
        "hidden": 3840,
    },
    {
        "slug": "mistral7b",
        "display": "Mistral-7B",
        "source": "extract",
        "path": "/root/autodl-tmp/models/Mistral/Mistral-7B-Instruct-v0.3",
        "layers": 32,
        "hidden": 4096,
    },
    {
        "slug": "llama31-8b",
        "display": "Llama-3.1-8B",
        "source": "unavailable",
        "reason": "本地没有权重",
    },
)


def load_families(path: Path) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped.setdefault(row["family_id"], {})[row["case_type"]] = row
    return grouped


def encode_chat(tokenizer, user_text: str):
    messages = [{"role": "user", "content": user_text}]
    kwargs = {"add_generation_prompt": True, "tokenize": True}
    try:
        template_ids = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        template_ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(template_ids, "input_ids"):
        template_ids = template_ids["input_ids"]
    template_ids = list(template_ids)
    if template_ids and isinstance(template_ids[0], (list, tuple)):
        template_ids = list(template_ids[0])
    text_kwargs = {"add_generation_prompt": True, "tokenize": False}
    try:
        text = tokenizer.apply_chat_template(messages, enable_thinking=False, **text_kwargs)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, **text_kwargs)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    if ids != list(template_ids):
        raise RuntimeError("chat-template string and token ids diverged")
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    prompt_index = None
    for index, (start, end) in enumerate(offsets):
        if end > start:
            prompt_index = index
    if prompt_index is None:
        raise RuntimeError("prompt has no non-padding token")
    return ids, prompt_index, tokenizer.decode([ids[prompt_index]])


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    left /= np.clip(np.linalg.norm(left, axis=-1, keepdims=True), 1e-8, None)
    right /= np.clip(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8, None)
    return 1.0 - np.sum(left * right, axis=-1)


def us_curves(states: np.ndarray, lookup: dict[tuple[str, str], int], form: str) -> dict[str, np.ndarray]:
    pairs = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = [row for row in pairs if row["form"] == form and row["included"]]
    distances = {}
    for pair in pairs:
        right_family = pair["partner_family_id"] or pair["family_id"]
        left = states[lookup[(pair["family_id"], pair["case_left"])]]
        right = states[lookup[(right_family, pair["case_right"])]]
        distances[(pair["role"], pair["comparison"], pair["rule_pair"], pair["family_id"])] = cosine_distance(left, right)
    family_ids = sorted({row["family_id"] for row in pairs if row["role"] == "contrast"})
    layers = states.shape[1]
    family_index = {family_id: index for index, family_id in enumerate(family_ids)}
    ut = np.zeros((len(family_ids), 2, layers))
    uf = np.zeros_like(ut)
    tt = np.zeros_like(ut)
    ff = np.zeros_like(ut)
    for pair_index, rule_pair in enumerate(("AB", "EF")):
        true_case = "A" if rule_pair == "AB" else "F"
        unknown_case = "B" if rule_pair == "AB" else "E"
        for family_id, index in family_index.items():
            ut[index, pair_index] = distances[("contrast", "UT", rule_pair, family_id)]
            tt[index, pair_index] = distances[("reference", "TT", true_case, family_id)]
    for pair_index, rule_pair in enumerate(("CD", "GH")):
        false_case = "D" if rule_pair == "CD" else "G"
        for family_id, index in family_index.items():
            uf[index, pair_index] = distances[("contrast", "UF", rule_pair, family_id)]
            ff[index, pair_index] = distances[("reference", "FF", false_case, family_id)]
    us_ut = (ut > tt).mean(axis=1)
    us_uf = (uf > ff).mean(axis=1)
    us_u = ((ut.mean(axis=1) > tt.mean(axis=1)) & (uf.mean(axis=1) > ff.mean(axis=1))).astype(np.float64)
    return {"US_UT": us_ut.mean(axis=0), "US_UF": us_uf.mean(axis=0), "US_U": us_u.mean(axis=0)}


def existing_us(slug: str, form: str) -> dict[str, np.ndarray]:
    rows = [
        row for row in csv.DictReader(LAYERWISE.open(encoding="utf-8"))
        if row["model"] == slug and row["form"] == form and row["site"] == "prompt_end"
        and row["metric"] in {"US_UT", "US_UF", "US_U"} and row["layer_role"] not in {"embed", "final_norm"}
    ]
    curves = {}
    for metric in ("US_UT", "US_UF", "US_U"):
        chosen = sorted((row for row in rows if row["metric"] == metric), key=lambda row: int(row["layer"]))
        curves[metric] = np.array([float(row["mean"]) for row in chosen])
    return curves


def summarize(curves: dict[str, np.ndarray]) -> dict[str, float | int]:
    values = curves["US_U"]
    peak = int(np.argmax(values))
    return {
        "n_layers": int(values.shape[0]),
        "mean_us_u": float(values.mean()),
        "peak_us_u": float(values[peak]),
        "peak_layer": peak,
        "last_us_u": float(values[-1]),
        "mean_us_ut": float(curves["US_UT"].mean()),
        "mean_us_uf": float(curves["US_UF"].mean()),
    }


def accuracy(form: str, slug: str) -> dict[str, float]:
    metrics = json.loads((EVAL[form] / f"{slug}-formal" / "metrics.json").read_text(encoding="utf-8"))
    per = metrics["per_class"]
    determined_n = per["TRUE"]["support"] + per["FALSE"]["support"]
    determined_correct = per["TRUE"]["tp"] + per["FALSE"]["tp"]
    return {
        "determined_accuracy": determined_correct / determined_n,
        "unknown_accuracy": per["UNKNOWN"]["tp"] / per["UNKNOWN"]["support"],
        "n_determined": determined_n,
        "n_unknown": per["UNKNOWN"]["support"],
    }


def extract(spec: dict) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from negpilot.probe.render import render_user_text

    slug = spec["slug"]
    tokenizer = AutoTokenizer.from_pretrained(spec["path"])
    pending = []
    for form in DATASETS:
        path = OUT / "hidden" / slug / f"{form}.npy"
        if path.exists():
            existing = np.load(path, mmap_mode="r")
            if existing.shape == (2400, spec["layers"], spec["hidden"]) and existing.dtype == np.float32:
                continue
        pending.append(form)
    if not pending:
        print(json.dumps({"extract": slug, "skip": "float32 already stored"}), flush=True)
        return
    print(json.dumps({"loading": slug, "forms": pending}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(spec["path"], dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True)
    model.eval()
    try:
        for form, data_path in DATASETS.items():
            families = load_families(data_path)
            family_ids = sorted(families)
            if len(family_ids) != 300:
                raise RuntimeError(f"{form} has {len(family_ids)} families")
            order = [(family_id, case) for family_id in family_ids for case in CASES]
            path = OUT / "hidden" / slug / f"{form}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                existing = np.load(path, mmap_mode="r")
                if existing.shape == (2400, spec["layers"], spec["hidden"]) and existing.dtype == np.float32:
                    print(json.dumps({"extract": slug, "form": form, "skip": True}), flush=True)
                    continue
            store = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(2400, spec["layers"], spec["hidden"]))
            prompt_tokens = set()
            for index, (family_id, case) in enumerate(order):
                sample = families[family_id][case]
                user = render_user_text(PROMPT, sample["knowledge_base"], sample["query"], sample["sample_id"])
                token_ids, prompt_index, prompt_token = encode_chat(tokenizer, user)
                prompt_tokens.add(prompt_token)
                device = next(model.parameters()).device
                input_ids = torch.tensor([token_ids], device=device)
                with torch.inference_mode():
                    output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, output_hidden_states=True)
                hidden_states = output.hidden_states
                if hidden_states is None or len(hidden_states) != spec["layers"] + 1:
                    raise RuntimeError(f"{slug} hidden states {None if hidden_states is None else len(hidden_states)}")
                picked = np.stack([
                    hidden_states[layer + 1][0, prompt_index].float().cpu().numpy()
                    for layer in range(spec["layers"])
                ])
                if picked.shape != (spec["layers"], spec["hidden"]) or not np.isfinite(picked).all():
                    raise RuntimeError(f"{sample['sample_id']} bad hidden state {picked.shape}")
                store[index] = picked.astype(np.float32)
                if index == 0 or index % 200 == 0 or index == 2399:
                    print(json.dumps({"extract": slug, "form": form, "done": index + 1, "prompt_end": sorted(prompt_tokens)}), flush=True)
            store.flush()
            if len(prompt_tokens) != 1:
                raise RuntimeError(f"{slug} {form} prompt-end tokens differ: {sorted(prompt_tokens)}")
    finally:
        del model
        torch.cuda.empty_cache()


def curves_from_store(spec: dict, form: str) -> dict[str, np.ndarray]:
    families = load_families(DATASETS[form])
    family_ids = sorted(families)
    order = [(family_id, case) for family_id in family_ids for case in CASES]
    lookup = {key: index for index, key in enumerate(order)}
    states = np.load(OUT / "hidden" / spec["slug"] / f"{form}.npy", mmap_mode="r")
    return us_curves(np.array(states, dtype=np.float32), lookup, form)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in MODELS:
        if spec["source"] == "extract":
            try:
                extract(spec)
            except Exception as exc:
                spec["source"] = "unavailable"
                spec["reason"] = f"前向失败：{type(exc).__name__}: {exc}"
                print(json.dumps({"failed": spec["slug"], "error": spec["reason"]}, ensure_ascii=False), flush=True)
        for form in DATASETS:
            stats = accuracy(form, spec["slug"])
            row = {
                "model": spec["display"],
                "slug": spec["slug"],
                "form": form,
                "determined_accuracy": f"{stats['determined_accuracy']:.6f}",
                "unknown_accuracy": f"{stats['unknown_accuracy']:.6f}",
                "mean_sensitivity": "",
                "peak_sensitivity": "",
                "peak_layer": "",
                "last_sensitivity": "",
                "n_layers": "",
                "note": spec.get("reason", ""),
            }
            if spec["source"] == "existing":
                summary = summarize(existing_us(spec["slug"], form))
            elif spec["source"] == "extract":
                summary = summarize(curves_from_store(spec, form))
            else:
                summary = None
            if summary is not None:
                row.update({
                    "mean_sensitivity": f"{summary['mean_us_u']:.6f}",
                    "peak_sensitivity": f"{summary['peak_us_u']:.6f}",
                    "peak_layer": str(summary["peak_layer"]),
                    "last_sensitivity": f"{summary['last_us_u']:.6f}",
                    "n_layers": str(summary["n_layers"]),
                    "mean_us_ut": f"{summary['mean_us_ut']:.6f}",
                    "mean_us_uf": f"{summary['mean_us_uf']:.6f}",
                })
            rows.append(row)
            print(json.dumps({"table": row}, ensure_ascii=False), flush=True)
    path = OUT / "prompt_end_sensitivity.csv"
    fieldnames = [
        "model", "slug", "form", "determined_accuracy", "unknown_accuracy",
        "mean_sensitivity", "peak_sensitivity", "peak_layer", "last_sensitivity",
        "n_layers", "mean_us_ut", "mean_us_uf", "note",
    ]
    for row in rows:
        row.setdefault("mean_us_ut", "")
        row.setdefault("mean_us_uf", "")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"wrote": str(path)}), flush=True)


if __name__ == "__main__":
    main()

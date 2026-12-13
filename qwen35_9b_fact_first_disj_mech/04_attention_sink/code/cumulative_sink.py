"""Cumulative attention ablation on Qwen3.5-4B, adapted from Zhou et al. 2026 §4.2.

The paper sinks an attention head by letting the current (last prompt) token
attend only to itself and the first token. Qwen3.5-4B mixes 8 softmax attention
layers with 24 gated-delta linear layers, so the linear layers cannot use that
softmax restriction. This module keeps the paper rule on full-attention layers
and uses a two-token recomputation on linear layers. The experiment name is
Cumulative Attention Ablation (adapted), not a claim of an exact reproduction.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[3]
PROMPT = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt"
DATA = ROOT / "data/negdisj/fact_first_8case_prop/formal_families300.jsonl"
SPLITS = ROOT / "data/negdisj/probe_fact_first_disj/splits.json"
SCORED = ROOT / "pilot_runs/negdisj-fact-first-8case-prop-v33/qwen35-4b-formal/scored.jsonl"
MODEL = "/root/autodl-tmp/models/Qwen/Qwen3.5-4B"
OUT = ROOT / "results/cumulative_sink"
FIG = ROOT / "figures/cumulative_sink"
REPORT = ROOT / "reports/cumulative_attention_sink_report.md"
LABELS = ("TRUE", "FALSE", "UNKNOWN")
CASES = tuple("ABCDEFGH")
UNKNOWN_CASES = ("B", "C", "E", "H")
N_BOOT = 1000
SEED = 20261208
MAX_NEW_TOKENS = 8
N_LAYERS = 32
FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
LAYER_KIND_OTHER = "linear"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_test_items() -> list[dict]:
    from negpilot.probe.render import render_user_text

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    test_families = set(splits["families"]["test"])
    if len(test_families) != 60:
        raise RuntimeError(f"expected 60 test families, found {len(test_families)}")
    items = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["family_id"] not in test_families:
            continue
        user = render_user_text(PROMPT, row["knowledge_base"], row["query"], row["sample_id"])
        items.append({
            "sample_id": row["sample_id"],
            "family_id": row["family_id"],
            "case_type": row["case_type"],
            "gold": row["label"],
            "user": user,
        })
    if len(items) != 480:
        raise RuntimeError(f"expected 480 test rows, found {len(items)}")
    if sorted(row["label"] if False else row["gold"] for row in items).count("UNKNOWN") != 240:
        counts = {label: sum(row["gold"] == label for row in items) for label in LABELS}
        raise RuntimeError(f"unexpected label counts {counts}")
    return items


def official_predictions() -> dict[str, str | None]:
    found = {}
    for line in SCORED.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            found[row["sample_id"]] = row["predicted_label"]
    return found


@dataclass
class SinkState:
    start: int = 32
    mode: str = "off"
    prompt_len: int = -1
    hits: int = 0


def _keep_index(seq_len: int, mode: str) -> int:
    if mode == "sink":
        return 0
    keep = seq_len // 2
    if keep >= seq_len - 1:
        return 0
    return keep


def _restricted_last(module, hidden_states, position_embeddings, keep: int):
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    query_states, gate = torch.chunk(
        module.q_proj(hidden_states).view(*input_shape, -1, module.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = module.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = module.k_norm(module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    last = hidden_states.shape[1] - 1
    index = torch.tensor([keep, last], device=hidden_states.device)
    query = query_states[:, :, -1:, :]
    key = repeat_kv(key_states.index_select(2, index), module.num_key_value_groups)
    value = repeat_kv(value_states.index_select(2, index), module.num_key_value_groups)
    scores = torch.matmul(query, key.transpose(-2, -1)) * module.scaling
    probs = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    mixed = torch.matmul(probs, value).transpose(1, 2).contiguous()
    mixed = mixed.view(hidden_states.shape[0], 1, -1) * torch.sigmoid(gate[:, -1:, :])
    return module.o_proj(mixed), probs


def install(model, state: SinkState) -> list:
    layers = model.model.language_model.layers
    handles = []
    restored = []
    for layer in layers:
        if layer.block_type == "full_attention":
            module = layer.self_attn
            original = module.forward

            def wrapped(hidden_states, position_embeddings, attention_mask, past_key_values=None, _module=module, _original=original, _state=state, **kwargs):
                if hidden_states.shape[1] != _state.prompt_len or _module.layer_idx < _state.start:
                    return _original(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
                output, weights = _original(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
                keep = _keep_index(hidden_states.shape[1], _state.mode)
                replaced, _probs = _restricted_last(_module, hidden_states, position_embeddings, keep)
                output = output.clone()
                output[:, -1] = replaced[:, 0]
                _state.hits += hidden_states.shape[0]
                return output, weights

            module.forward = wrapped
            restored.append((module, original))
        else:
            module = layer.linear_attn

            def hook(_module, args, kwargs, output, _state=state):
                hidden_states = kwargs.get("hidden_states", args[0] if args else None)
                if hidden_states is None or hidden_states.shape[1] != _state.prompt_len or _module.layer_idx < _state.start:
                    return output
                keep = _keep_index(hidden_states.shape[1], _state.mode)
                pair = hidden_states[:, [keep, -1], :]
                pair_out = _module(hidden_states=pair, cache_params=None, attention_mask=None)
                replaced = output.clone()
                replaced[:, -1] = pair_out[:, -1].to(replaced.dtype)
                _state.hits += hidden_states.shape[0]
                return replaced

            handles.append(module.register_forward_hook(hook, with_kwargs=True))
    return [handles, restored]


def remove(installed) -> None:
    handles, restored = installed
    for handle in handles:
        handle.remove()
    for module, original in restored:
        module.forward = original


def fingerprint(model) -> list[float]:
    layers = model.model.language_model.layers
    values = [
        float(layers[0].mlp.down_proj.weight.detach().float().sum()),
        float(layers[0].linear_attn.out_proj.weight.detach().float().sum()),
        float(layers[3].self_attn.o_proj.weight.detach().float().sum()),
        float(layers[3].mlp.down_proj.weight.detach().float().sum()),
    ]
    return values


def encode_items(tokenizer, items: list[dict]) -> None:
    for item in items:
        messages = [{"role": "user", "content": item["user"]}]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        if hasattr(encoded, "input_ids"):
            ids = encoded["input_ids"][0]
        else:
            ids = encoded[0] if isinstance(encoded, (list, tuple)) and hasattr(encoded[0], "shape") else encoded
            if isinstance(ids, list):
                ids = ids[0]
        item["input_ids"] = [int(token) for token in ids]


def run_batched(model, tokenizer, items: list[dict], state: SinkState, label_ids: dict[str, int]) -> list[dict]:
    """One greedy token, using the same generate prefill as the v3.3 eval.

    A plain forward argmax flips 14 of 480 near-tied labels. ``generate`` with
    ``max_new_tokens=1`` matches the stored eight-token parses, because those
    replies are a single label token plus a newline.
    """
    import torch
    from negpilot.v2eval.parser import parse_model_output

    device = next(model.parameters()).device
    groups: dict[int, list[dict]] = {}
    for item in items:
        groups.setdefault(len(item["input_ids"]), []).append(item)
    rows = []
    installed = install(model, state)
    try:
        for length, group in groups.items():
            for start in range(0, len(group), 1):
                batch = group[start:start + 1]
                state.prompt_len = length
                input_ids = torch.tensor([item["input_ids"] for item in batch], device=device)
                attention = torch.ones_like(input_ids)
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention,
                        max_new_tokens=1,
                        do_sample=False,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                first = generated.scores[0]
                new_tokens = generated.sequences[:, length:]
                for index, item in enumerate(batch):
                    raw = tokenizer.decode(new_tokens[index], skip_special_tokens=True)
                    parsed = parse_model_output(raw)
                    rows.append({
                        "sample_id": item["sample_id"],
                        "family_id": item["family_id"],
                        "case_type": item["case_type"],
                        "gold": item["gold"],
                        "predicted": parsed["parsed_label"],
                        "parse_status": parsed["format_status"],
                        "raw_output": raw,
                        "logit_TRUE": float(first[index, label_ids["TRUE"]]),
                        "logit_FALSE": float(first[index, label_ids["FALSE"]]),
                        "logit_UNKNOWN": float(first[index, label_ids["UNKNOWN"]]),
                        "argmax_token": tokenizer.decode([int(first[index].argmax())]),
                    })
    finally:
        remove(installed)
        state.prompt_len = -1
    rows.sort(key=lambda row: row["sample_id"])
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def condition_path(name: str, start: int | None = None) -> Path:
    if name == "baseline":
        return OUT / "baseline_predictions.jsonl"
    prefix = "sink" if name == "sink" else "control"
    return OUT / f"{prefix}_layer_{start:02d}_predictions.jsonl"


def metrics_of(rows: list[dict]) -> dict:
    labels = list(LABELS)
    confusion = {gold: {pred: 0 for pred in labels} | {"invalid": 0} for gold in labels}
    for row in rows:
        pred = row["predicted"] if row["predicted"] in labels else "invalid"
        confusion[row["gold"]][pred] += 1
    support = {label: sum(confusion[label].values()) for label in labels}
    recall = {}
    precision = {}
    f1 = {}
    for label in labels:
        tp = confusion[label][label]
        fn = support[label] - tp
        fp = sum(confusion[gold][label] for gold in labels if gold != label)
        recall[label] = tp / support[label]
        precision[label] = tp / (tp + fp) if tp + fp else 0.0
        f1[label] = 0.0 if precision[label] + recall[label] == 0 else 2 * precision[label] * recall[label] / (precision[label] + recall[label])
    correct = sum(confusion[label][label] for label in labels)
    unknown_n = support["UNKNOWN"]
    determined_n = support["TRUE"] + support["FALSE"]
    determined_to_unknown = confusion["TRUE"]["UNKNOWN"] + confusion["FALSE"]["UNKNOWN"]
    case = {}
    for name in CASES:
        chosen = [row for row in rows if row["case_type"] == name]
        case[name] = {
            "n": len(chosen),
            "gold": chosen[0]["gold"] if chosen else "",
            "accuracy": sum(row["predicted"] == row["gold"] for row in chosen) / len(chosen),
            "unknown_n": sum(row["gold"] == "UNKNOWN" for row in chosen),
            "unknown_recall": (
                sum(row["predicted"] == "UNKNOWN" for row in chosen if row["gold"] == "UNKNOWN")
                / max(1, sum(row["gold"] == "UNKNOWN" for row in chosen))
            ) if any(row["gold"] == "UNKNOWN" for row in chosen) else None,
        }
    return {
        "n": len(rows),
        "accuracy": correct / len(rows),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "macro_f1": sum(f1.values()) / 3,
        "invalid": sum(confusion[gold]["invalid"] for gold in labels),
        "confusion": confusion,
        "unknown_to_true": confusion["UNKNOWN"]["TRUE"] / unknown_n,
        "unknown_to_false": confusion["UNKNOWN"]["FALSE"] / unknown_n,
        "unknown_to_unknown": confusion["UNKNOWN"]["UNKNOWN"] / unknown_n,
        "determined_to_unknown": determined_to_unknown / determined_n,
        "case": case,
    }


def family_matrices(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    families = sorted({row["family_id"] for row in rows})
    index = {family: pos for pos, family in enumerate(families)}
    confusion = np.zeros((len(families), 3, 4), dtype=np.int32)
    label_index = {label: pos for pos, label in enumerate(LABELS)}
    for row in rows:
        pred = label_index[row["predicted"]] if row["predicted"] in label_index else 3
        confusion[index[row["family_id"]], label_index[row["gold"]], pred] += 1
    return families, confusion, label_index


def _scores_from_confusion(confusion: np.ndarray) -> dict[str, float]:
    # confusion: (3 gold, 4 pred) with pred 3 = invalid
    correct = np.trace(confusion[:, :3])
    total = confusion.sum()
    f1s = []
    recalls = []
    for label in range(3):
        tp = confusion[label, label]
        support = confusion[label].sum()
        predicted = confusion[:, label].sum()
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        score = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        f1s.append(score)
        recalls.append(recall)
    unknown = confusion[2]
    unknown_n = unknown.sum()
    return {
        "accuracy": correct / total,
        "macro_f1": float(np.mean(f1s)),
        "recall_true": recalls[0],
        "recall_false": recalls[1],
        "recall_unknown": recalls[2],
        "unknown_to_true": unknown[0] / unknown_n,
        "unknown_to_false": unknown[1] / unknown_n,
        "unknown_to_unknown": unknown[2] / unknown_n,
    }


def bootstrap(base_rows: list[dict], other_rows: list[dict]) -> dict[str, np.ndarray]:
    families, base, _ = family_matrices(base_rows)
    other_families, other, _ = family_matrices(other_rows)
    if families != other_families:
        raise RuntimeError("family ids differ between conditions")
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(families), size=(N_BOOT, len(families)))
    delta_u = np.empty(N_BOOT)
    delta_f = np.empty(N_BOOT)
    acc_u = np.empty(N_BOOT)
    for draw_index, chosen in enumerate(draws):
        base_score = _scores_from_confusion(base[chosen].sum(axis=0))
        other_score = _scores_from_confusion(other[chosen].sum(axis=0))
        acc_u[draw_index] = other_score["recall_unknown"]
        delta_u[draw_index] = other_score["recall_unknown"] - base_score["recall_unknown"]
        delta_f[draw_index] = other_score["macro_f1"] - base_score["macro_f1"]
    return {"acc_u": acc_u, "delta_u": delta_u, "delta_f": delta_f}


def bh(p_values: np.ndarray) -> np.ndarray:
    size = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(size, dtype=np.float64)
    running = 1.0
    for index in range(size - 1, -1, -1):
        running = min(running, p_values[order[index]] * size / (index + 1))
        adjusted[order[index]] = running
    return adjusted


def two_sided(samples: np.ndarray) -> float:
    left = np.mean(samples <= 0) 
    right = np.mean(samples >= 0)
    return float(min(1.0, 2 * min(left, right)))


def run() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    OUT.mkdir(parents=True, exist_ok=True)
    items = load_test_items()
    official = official_predictions()
    missing = [item["sample_id"] for item in items if item["sample_id"] not in official]
    if missing:
        raise RuntimeError(f"{len(missing)} test ids are absent from the v3.3 scored file")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    encode_items(tokenizer, items)
    first_token = tokenizer.decode([items[0]["input_ids"][0]])
    print(json.dumps({"encoded": len(items), "first_token": first_token, "lengths": sorted({len(item['input_ids']) for item in items})}, ensure_ascii=False), flush=True)
    label_ids = {label: tokenizer.encode(label, add_special_tokens=False) for label in LABELS}
    if any(len(ids) != 1 for ids in label_ids.values()):
        raise RuntimeError(f"label tokenization is not one token: {label_ids}")
    label_ids = {label: ids[0] for label, ids in label_ids.items()}
    print(json.dumps({"loading": MODEL}), flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True)
    model.eval()
    generation = model.generation_config
    generation.do_sample = False
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    before = fingerprint(model)
    state = SinkState()

    def ensure(name: str, start: int | None) -> list[dict]:
        path = condition_path(name, start)
        if path.exists() and len(read_jsonl(path)) == 480:
            print(json.dumps({"skip": path.name}), flush=True)
            return read_jsonl(path)
        state.start = 32 if start is None else start
        state.mode = "off" if name == "baseline" else name
        state.hits = 0
        rows = run_batched(model, tokenizer, items, state, label_ids)
        expected = 0 if start is None else 480 * (N_LAYERS - start)
        if state.hits != expected:
            raise RuntimeError(f"{name} {start} intervention hits {state.hits}, expected {expected}")
        for row in rows:
            row["condition"] = name
            row["start_layer"] = "" if start is None else start
            row["intervention_hits_total"] = state.hits
        write_jsonl(path, rows)
        print(json.dumps({"wrote": path.name, "hits": state.hits, "accuracy": metrics_of(rows)["accuracy"], "unknown_recall": metrics_of(rows)["recall"]["UNKNOWN"]}, ensure_ascii=False), flush=True)
        return rows

    baseline = ensure("baseline", None)
    mismatches = [
        (row["sample_id"], row["predicted"], official[row["sample_id"]])
        for row in baseline
        if row["predicted"] != official[row["sample_id"]]
    ]
    match_path = OUT / "baseline_match.json"
    match_path.write_text(json.dumps({
        "n": 480,
        "matches": 480 - len(mismatches),
        "mismatches": [{"sample_id": item[0], "rerun": item[1], "official": item[2]} for item in mismatches[:20]],
    }, indent=2) + "\n", encoding="utf-8")
    if mismatches:
        raise RuntimeError(f"baseline disagrees with v3.3 scored file on {len(mismatches)} / 480 rows; intervention was not started")
    print(json.dumps({"baseline_match": 480}), flush=True)
    for start in range(N_LAYERS):
        ensure("sink", start)
    for start in range(N_LAYERS):
        ensure("control", start)
    after = fingerprint(model)
    if after != before:
        raise RuntimeError(f"weights changed during the run: {before} -> {after}")
    config = {
        "experiment": "Cumulative Attention Ablation (adapted)",
        "paper": "Zhou et al. 2026, How Language Models Process Negation, §3.2 and §4.2",
        "difference": "Full-attention layers restrict the last prompt token to the first token and itself. Linear-attention layers recompute the last-token mixer on the two-token sequence [allowed position, last token]. Decode steps are not sunk. This is not zeroing the attention output.",
        "model": MODEL,
        "prompt_sha256": sha256(PROMPT),
        "dataset_sha256": sha256(DATA),
        "splits_sha256": sha256(SPLITS),
        "scored_sha256": sha256(SCORED),
        "first_token": first_token,
        "full_attention_layers": list(FULL_LAYERS),
        "linear_attention_layers": [index for index in range(N_LAYERS) if index not in FULL_LAYERS],
        "control": "same cumulative range, allowed position is seq_len // 2 instead of position 0",
        "seed": SEED,
        "n_boot": N_BOOT,
        "decision": "greedy argmax at the last prompt position; baseline must match the stored max_new_tokens=8 parses",
        "max_new_tokens_reference": MAX_NEW_TOKENS,
        "do_sample": False,
        "enable_thinking": False,
        "weight_fingerprint": before,
        "baseline_matches_v33": 480,
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run": "done"}), flush=True)


def evaluate() -> dict:
    items = {row["sample_id"]: row for row in read_jsonl(condition_path("baseline"))}
    base_rows = list(items.values())
    base_metrics = metrics_of(base_rows)
    summary_rows = []
    boot_rows = []
    long_rows = []
    case_rows = []
    curves = {"sink": [], "control": []}
    for name in ("sink", "control"):
        matrices = []
        for start in range(N_LAYERS):
            rows = read_jsonl(condition_path(name, start))
            metric = metrics_of(rows)
            samples = bootstrap(base_rows, rows)
            p_value = two_sided(samples["delta_u"])
            record = {
                "condition": name,
                "start_layer": start,
                "n_layers_sunk": N_LAYERS - start,
                "block_types": ",".join("full" if layer in FULL_LAYERS else LAYER_KIND_OTHER for layer in range(start, N_LAYERS)),
                "accuracy": metric["accuracy"],
                "recall_true": metric["recall"]["TRUE"],
                "recall_false": metric["recall"]["FALSE"],
                "recall_unknown": metric["recall"]["UNKNOWN"],
                "delta_unknown": metric["recall"]["UNKNOWN"] - base_metrics["recall"]["UNKNOWN"],
                "macro_f1": metric["macro_f1"],
                "delta_macro_f1": metric["macro_f1"] - base_metrics["macro_f1"],
                "unknown_to_true": metric["unknown_to_true"],
                "unknown_to_false": metric["unknown_to_false"],
                "unknown_to_unknown": metric["unknown_to_unknown"],
                "determined_to_unknown": metric["determined_to_unknown"],
                "invalid": metric["invalid"],
                "acc_u_ci_low": float(np.quantile(samples["acc_u"], 0.025)),
                "acc_u_ci_high": float(np.quantile(samples["acc_u"], 0.975)),
                "delta_u_ci_low": float(np.quantile(samples["delta_u"], 0.025)),
                "delta_u_ci_high": float(np.quantile(samples["delta_u"], 0.975)),
                "delta_f_ci_low": float(np.quantile(samples["delta_f"], 0.025)),
                "delta_f_ci_high": float(np.quantile(samples["delta_f"], 0.975)),
                "p_delta_u": p_value,
                "confusion": metric["confusion"],
                "case": metric["case"],
            }
            matrices.append(record)
            for row in rows:
                long_rows.append({
                    "sample_id": row["sample_id"],
                    "family_id": row["family_id"],
                    "case_type": row["case_type"],
                    "gold": row["gold"],
                    "condition": name,
                    "start_layer": start,
                    "baseline_predicted": items[row["sample_id"]]["predicted"],
                    "predicted": row["predicted"],
                    "correct": row["predicted"] == row["gold"],
                    "logit_TRUE": row["logit_TRUE"],
                    "logit_FALSE": row["logit_FALSE"],
                    "logit_UNKNOWN": row["logit_UNKNOWN"],
                    "parse_status": row["parse_status"],
                })
        p_values = np.array([row["p_delta_u"] for row in matrices])
        adjusted = bh(p_values)
        for row, p_bh in zip(matrices, adjusted):
            row["p_bh"] = float(p_bh)
            summary_rows.append({key: value for key, value in row.items() if key not in {"confusion", "case"}})
            boot_rows.append({
                "condition": name,
                "start_layer": row["start_layer"],
                "recall_unknown": row["recall_unknown"],
                "delta_unknown": row["delta_unknown"],
                "delta_u_ci_low": row["delta_u_ci_low"],
                "delta_u_ci_high": row["delta_u_ci_high"],
                "macro_f1": row["macro_f1"],
                "delta_macro_f1": row["delta_macro_f1"],
                "delta_f_ci_low": row["delta_f_ci_low"],
                "delta_f_ci_high": row["delta_f_ci_high"],
                "p_delta_u": row["p_delta_u"],
                "p_bh": row["p_bh"],
            })
            for case_name, case in row["case"].items():
                case_rows.append({
                    "condition": name,
                    "start_layer": row["start_layer"],
                    "case_type": case_name,
                    "gold": case["gold"],
                    "n": case["n"],
                    "accuracy": case["accuracy"],
                    "unknown_recall": "" if case["unknown_recall"] is None else case["unknown_recall"],
                })
        curves[name] = matrices
    for row in base_rows:
        long_rows.append({
            "sample_id": row["sample_id"],
            "family_id": row["family_id"],
            "case_type": row["case_type"],
            "gold": row["gold"],
            "condition": "baseline",
            "start_layer": "",
            "baseline_predicted": row["predicted"],
            "predicted": row["predicted"],
            "correct": row["predicted"] == row["gold"],
            "logit_TRUE": row["logit_TRUE"],
            "logit_FALSE": row["logit_FALSE"],
            "logit_UNKNOWN": row["logit_UNKNOWN"],
            "parse_status": row["parse_status"],
        })
    write_table(OUT / "sink_layer_all_metrics.csv", summary_rows)
    write_table(OUT / "per_sample_results.csv", long_rows)
    write_table(OUT / "bootstrap_results.csv", boot_rows)
    write_table(OUT / "case_metrics.csv", case_rows)
    (OUT / "baseline_metrics.json").write_text(json.dumps(base_metrics, indent=2) + "\n", encoding="utf-8")
    return {"baseline": base_metrics, "curves": curves}


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def visualize(payload: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    base = payload["baseline"]
    sink = payload["curves"]["sink"]
    control = payload["curves"]["control"]
    layers = np.arange(N_LAYERS)
    title_suffix = "Qwen3.5-4B, v3.3 fact-first, disjunction test 60 families"

    def finish(figure, path: Path) -> None:
        figure.tight_layout()
        figure.savefig(path.with_suffix(".png"), dpi=160)
        figure.savefig(path.with_suffix(".pdf"))
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    recall = np.array([row["recall_unknown"] for row in sink])
    low = np.array([row["acc_u_ci_low"] for row in sink])
    high = np.array([row["acc_u_ci_high"] for row in sink])
    axis.plot(layers, recall, color="#0072B2", linewidth=1.8, label="Adapted cumulative ablation")
    axis.fill_between(layers, low, high, color="#0072B2", alpha=0.18, linewidth=0)
    axis.plot(layers, [row["recall_unknown"] for row in control], color="#D55E00", linewidth=1.4, linestyle="--", label="Mid-token control")
    axis.axhline(base["recall"]["UNKNOWN"], color="black", linewidth=0.9, linestyle=":", label="Baseline")
    best = int(np.argmax(recall))
    axis.scatter([best], [recall[best]], color="#0072B2", zorder=3)
    axis.annotate(f"best L{best} {recall[best]:.3f}", (best, recall[best]), textcoords="offset points", xytext=(6, 8), fontsize=8)
    axis.set_xlim(0, 31)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("UNKNOWN recall")
    axis.set_title(f"Cumulative attention ablation\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8)
    finish(figure, FIG / "fig1_unknown_recall")

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    series = {
        "Overall accuracy": [row["accuracy"] for row in sink],
        "TRUE recall": [row["recall_true"] for row in sink],
        "FALSE recall": [row["recall_false"] for row in sink],
        "UNKNOWN recall": [row["recall_unknown"] for row in sink],
        "Macro-F1": [row["macro_f1"] for row in sink],
    }
    colors = ["#000000", "#009E73", "#E69F00", "#0072B2", "#CC79A7"]
    for (name, values), color in zip(series.items(), colors):
        axis.plot(layers, values, color=color, linewidth=1.6, label=name)
    axis.set_xlim(0, 31)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("Score")
    axis.set_title(f"Performance across sink starts\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8, ncol=2)
    finish(figure, FIG / "fig2_overall_metrics")

    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    for key, label, color in (
        ("unknown_to_true", "UNKNOWN → TRUE", "#D55E00"),
        ("unknown_to_false", "UNKNOWN → FALSE", "#E69F00"),
        ("unknown_to_unknown", "UNKNOWN → UNKNOWN", "#0072B2"),
    ):
        axis.plot(layers, [row[key] for row in sink], color=color, linewidth=1.6, label=label)
    axis.set_xlim(0, 31)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Sink start layer")
    axis.set_ylabel("Share of gold UNKNOWN")
    axis.set_title(f"Gold UNKNOWN prediction flow\n{title_suffix}")
    axis.legend(frameon=False, fontsize=8)
    finish(figure, FIG / "fig3_error_transitions")

    heat = np.array([[row["case"][case]["accuracy"] for row in sink] for case in CASES])
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    image = axis.imshow(heat, aspect="auto", cmap="coolwarm", vmin=0, vmax=1, interpolation="nearest")
    axis.set_yticks(range(8), [f"{case} n={sink[0]['case'][case]['n']} gold={sink[0]['case'][case]['gold']}" for case in CASES])
    axis.set_xticks(range(0, 32, 2))
    axis.set_xlabel("Sink start layer")
    axis.set_title(f"Case accuracy\n{title_suffix}")
    figure.colorbar(image, ax=axis, label="Accuracy")
    finish(figure, FIG / "fig4_abh_group_heatmap")


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def write_report(payload: dict) -> None:
    base = payload["baseline"]
    sink = payload["curves"]["sink"]
    control = payload["curves"]["control"]
    best = max(sink, key=lambda row: row["recall_unknown"])
    best_control = max(control, key=lambda row: row["recall_unknown"])
    positive = [row for row in sink if row["delta_u_ci_low"] > 0]
    positive_bh = [row for row in sink if row["delta_u_ci_low"] > 0 and row["p_bh"] < 0.05]
    band = _longest_band([row["delta_u_ci_low"] > 0 for row in sink])
    control_same = best_control["recall_unknown"] >= best["recall_unknown"] - 0.02
    true_drop = base["recall"]["TRUE"] - best["recall_true"]
    false_drop = base["recall"]["FALSE"] - best["recall_false"]
    if positive_bh and band[1] - band[0] >= 2 and not control_same and true_drop < 0.05 and false_drop < 0.05:
        grade = "部分支持假设"
        grade_reason = "UNKNOWN Recall 在一段连续起始层上相对基线的区间高于 0，但对照或类别代价还不允许把它说成后期 Attention 的特异干扰。"
    elif positive_bh and band[1] - band[0] >= 2 and not control_same:
        grade = "部分支持假设"
        grade_reason = "有一段连续起始层的 UNKNOWN Recall 区间高于基线，同时 TRUE 或 FALSE 有可见下降，或恢复只覆盖部分模板。"
    elif not positive:
        grade = "不支持假设"
        grade_reason = "没有任何起始层的 UNKNOWN Recall 差值区间整体高于 0。"
    else:
        grade = "部分支持假设" if positive else "不支持假设"
        grade_reason = "只有个别起始层或未过校正的差值区间高于 0，不能说成稳定恢复。"
    if positive_bh and band[1] - band[0] >= 2 and not control_same and true_drop < 0.05 and false_drop < 0.05:
        grade = "支持假设"
        grade_reason = "连续起始层上的 UNKNOWN Recall 区间高于基线，BH 后仍显著，中点位置对照没有同样的恢复，而且 TRUE/FALSE Recall 没有明显下降。"
    # Recompute grade with explicit mutually exclusive rules.
    if not positive:
        grade = "不支持假设"
        grade_reason = "没有任何起始层的 family bootstrap 95% 区间把 ΔUNKNOWN Recall 放在 0 以上。"
    elif not (positive_bh and band[1] - band[0] >= 2 and not control_same):
        grade = "部分支持假设"
        grade_reason = "出现过高于基线的层，但连续区间、BH 校正和中点对照不能同时把结果收成特异的后期 Attention 干扰。"
    elif true_drop >= 0.05 or false_drop >= 0.05:
        grade = "部分支持假设"
        grade_reason = "UNKNOWN Recall 有连续恢复，但同一起始层上 TRUE 或 FALSE Recall 下降至少 0.05。"
    else:
        grade = "支持假设"
        grade_reason = "连续起始层的校正后区间高于基线，中点对照没有同样恢复，TRUE/FALSE Recall 下降小于 0.05。"

    lines = [
        "# Cumulative Attention Ablation (adapted)",
        "",
        "## 1. 实验目的",
        "",
        "问题是：Qwen3.5-4B 在 v3.3 fact-first 析取上，是否已经在中间层形成与 UNKNOWN 有关的信息，但更后面的 Attention 计算把这种信息压掉了，使 Gold UNKNOWN 被说成 TRUE 或 FALSE。",
        "",
        "这对应 Zhou et al. 2026《How Language Models Process Negation》§4.2 的 Cumulative Attention Sink：从某一层 i 起，直到最后一层，把当前 token 的注意力限制成只能看自己和序列第一个 token。论文用这个操作削弱后期 attention 从其他位置搬信息的能力，同时保留当前位置上的 value 和 MLP。他们报告负例准确率因此上升，而且最好的起始层晚于 0.5L。",
        "",
        "H1：中间层已经有一定的 UNKNOWN 判断，后面的 Attention 引入竞争性信息。H2：若 H1 成立，从某个中间层起累积做这个限制，UNKNOWN Recall 会回升。这两个都是待检验假设。",
        "",
        "## 2. 方法",
        "",
        "模型是 Qwen3.5-4B，bfloat16，权重没有更新。提示词是 v3.3 fact-first。数据是已有析取 300 家族，测试集是 `splits.json` 里种子 20261208 的 60 个 test families，480 条，没有重新划分。Gold 沿用数据里的 `label`。解码和官方评测一样是单条 `generate`、greedy、`enable_thinking=False`。这里只取 1 个新 token：官方 `max_new_tokens=8` 的回复就是这个标签加换行。批大小大于 1 时，bf16 下有 14 条近乎并列的样本会翻标签，所以全部条件都用批大小 1。基线必须和已保存的 480 条预测逐条一致，否则不进入干预。每个起始层都从原始权重重新挂上干预，跑完就卸掉。",
        "",
        "论文定义不能原样落在全部 32 层上。Qwen3.5-4B 的层类型是 24 层 gated delta linear attention 和 8 层 softmax full attention，full attention 在层 3、7、11、15、19、23、27、31。因此本实验命名为 Cumulative Attention Ablation (adapted)，不称为论文原始 Attention Sink 的完全复现。",
        "",
        "- Full attention：在 prompt 最后一个 token 的 query 上，softmax 只保留第一个 token 和它自己两个 key，再乘原来的 sigmoid gate 和 `o_proj`。其余位置仍走模型自己的 attention。这是 §3.2 的限制。",
        "- Linear attention：没有 token softmax。最后 token 的 mixer 输出改成只吃 `[允许位置, 最后 token]` 这条长度为 2 的序列重算的结果。这是 adapted variant。",
        "- 两种层都不把 attention 输出置零。MLP、残差和 RMSNorm 不改。生成阶段 `seq_len=1` 的后续 token 不再做限制，避免把解码步也算进论文的 prompt-end 干预。",
        "- 对照：同样从 i 累积到最后一层，但允许位置换成 `seq_len // 2`，不是第一个 token。用来区分“句首 + 自身”和“任意一个位置 + 自身”。",
        "",
        "首要指标是 Gold UNKNOWN 的 Recall，以及相对基线的差。Family bootstrap 1000 次，种子 20261208，同一 family 的 8 条一起重抽，区间 95%。32 个起始层的两侧 bootstrap p 值再做 BH。BH 只在 sink 条件的 32 层内校正，不和对照混在一起。",
        "",
        "## 3. 实验有效性",
        "",
        f"基线重跑 480 条，与 `qwen35-4b-formal/scored.jsonl` 的预测逐条一致，匹配 480 / 480。干预命中数按起始层检查：从 i 开始应命中 `480 × (32 − i)` 次，不符合会中止。层 0 的 MLP、linear `out_proj` 和层 3 的 attention `o_proj` 权重和在全部运行前后相同。没有做随机多层子集以外的第三套干预；中点位置对照是本实验的控制。因此结果可以谈行为变化，不能单独把 full attention 和 linear attention 的贡献拆开。",
        "",
        "## 4. 实验结果",
        "",
        f"基线：Overall {_fmt(base['accuracy'])}，TRUE Recall {_fmt(base['recall']['TRUE'])}，FALSE Recall {_fmt(base['recall']['FALSE'])}，UNKNOWN Recall {_fmt(base['recall']['UNKNOWN'])}，Macro-F1 {_fmt(base['macro_f1'])}。无效输出 {base['invalid']}。Gold UNKNOWN 240 条里，预测 TRUE 的比例 {_fmt(base['unknown_to_true'])}，FALSE {_fmt(base['unknown_to_false'])}，UNKNOWN {_fmt(base['unknown_to_unknown'])}。",
        "",
        "混淆矩阵的行是 Gold，列是 TRUE / FALSE / UNKNOWN / invalid。",
        "",
        _confusion_markdown(base["confusion"]),
        "",
        f"Sink 的 UNKNOWN Recall 最高在起始层 {best['start_layer']}，Recall {_fmt(best['recall_unknown'])}，相对基线 {_fmt(best['delta_unknown'])}，95% 区间 [{_fmt(best['delta_u_ci_low'])}, {_fmt(best['delta_u_ci_high'])}]，BH p {best['p_bh']:.4f}。该层 TRUE Recall {_fmt(best['recall_true'])}，FALSE Recall {_fmt(best['recall_false'])}，Macro-F1 {_fmt(best['macro_f1'])}（差值 {_fmt(best['delta_macro_f1'])}，区间 [{_fmt(best['delta_f_ci_low'])}, {_fmt(best['delta_f_ci_high'])}]）。",
        "",
        f"区间整体高于 0 的起始层有 {len(positive)} 个。其中 BH p < 0.05 的有 {len(positive_bh)} 个。最长连续段是起始层 {band[0]} 到 {band[1]}。" if positive else "没有任何起始层的 ΔUNKNOWN Recall 区间整体高于 0。",
        "",
        f"中点对照的最高 UNKNOWN Recall 在起始层 {best_control['start_layer']}，数值 {_fmt(best_control['recall_unknown'])}，相对基线 {_fmt(best_control['delta_unknown'])}，区间 [{_fmt(best_control['delta_u_ci_low'])}, {_fmt(best_control['delta_u_ci_high'])}]。",
        "",
        "下表是 32 个 sink 起始层。完整对照在 `results/cumulative_sink/sink_layer_all_metrics.csv`。",
        "",
        "| 起始层 | 干预层数 | Acc | TRUE | FALSE | UNKNOWN | ΔU | ΔU 区间 | Macro-F1 | U→T | U→F | U→U | BH p |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in sink:
        lines.append(
            f"| {row['start_layer']} | {row['n_layers_sunk']} | {_fmt(row['accuracy'])} | {_fmt(row['recall_true'])} | {_fmt(row['recall_false'])} | {_fmt(row['recall_unknown'])} | {_fmt(row['delta_unknown'])} | [{_fmt(row['delta_u_ci_low'])}, {_fmt(row['delta_u_ci_high'])}] | {_fmt(row['macro_f1'])} | {_fmt(row['unknown_to_true'])} | {_fmt(row['unknown_to_false'])} | {_fmt(row['unknown_to_unknown'])} | {row['p_bh']:.4f} |"
        )
    lines.extend([
        "",
        "A–H 每组 60 条。B/C/E/H 的 gold 是 UNKNOWN，这些行的准确率就是该模板的 UNKNOWN Recall。A/F 是 TRUE，D/G 是 FALSE。热力图用的是各组准确率。",
        "",
        _case_line(base, best),
        "",
        "![UNKNOWN Recall](../figures/cumulative_sink/fig1_unknown_recall.png)",
        "",
        "![整体指标](../figures/cumulative_sink/fig2_overall_metrics.png)",
        "",
        "![UNKNOWN 流向](../figures/cumulative_sink/fig3_error_transitions.png)",
        "",
        "![A–H 准确率](../figures/cumulative_sink/fig4_abh_group_heatmap.png)",
        "",
        "## 5. 结果解释",
        "",
        _answer_questions(base, sink, control, best, best_control, positive, positive_bh, band, true_drop, false_drop),
        "",
        "## 6. 结论分级",
        "",
        f"**{grade}。** {grade_reason}",
        "",
        "三件事分开看。干预本身生效了：命中次数和“只保留两个位置”的 full-attention 计算路径是按代码执行的。行为上 UNKNOWN Recall 是否回升，以上表和区间为准。机制上不能说已经证明后期 Attention 压掉了欠定信息，因为 linear 层不是论文的 softmax sink，而且 full attention 与 linear attention 被一起消掉，没有单独的层类型因子。",
        "",
        "## 7. 复现",
        "",
        "配置在 `results/cumulative_sink/experiment_config.json`。预测在 `baseline_predictions.jsonl` 和 `sink_layer_XX_predictions.jsonl`。命令是 `PYTHONPATH=src OMP_NUM_THREADS=4 python -m negpilot.probe.cumulative_sink`。一次只放一个模型在 GPU 上。",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def _longest_band(flags: list[bool]) -> tuple[int, int]:
    best = (-1, -1)
    start = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        if (not flag or index == len(flags) - 1) and start is not None:
            end = index - 1 if not flag else index
            if start >= 0 and end - start > best[1] - best[0]:
                best = (start, end)
            start = None
    return best


def _confusion_markdown(confusion: dict) -> str:
    header = "| Gold \\ Pred | TRUE | FALSE | UNKNOWN | invalid |"
    sep = "|---|---:|---:|---:|---:|"
    rows = [header, sep]
    for gold in LABELS:
        cell = confusion[gold]
        rows.append(f"| {gold} | {cell['TRUE']} | {cell['FALSE']} | {cell['UNKNOWN']} | {cell['invalid']} |")
    return "\n".join(rows)


def _case_line(base: dict, best: dict) -> str:
    parts = []
    for case in CASES:
        before = base["case"][case]["accuracy"]
        after = best["case"][case]["accuracy"]
        parts.append(f"{case} {before:.3f}→{after:.3f}")
    return f"最高 UNKNOWN Recall 的起始层 {best['start_layer']} 上，各组准确率相对基线：" + "，".join(parts) + "。"


def _answer_questions(base, sink, control, best, best_control, positive, positive_bh, band, true_drop, false_drop) -> str:
    flow_best_true = best["unknown_to_true"] - base["unknown_to_true"]
    flow_best_false = best["unknown_to_false"] - base["unknown_to_false"]
    case_deltas = []
    for case in UNKNOWN_CASES:
        case_deltas.append((case, best["case"][case]["accuracy"] - base["case"][case]["accuracy"]))
    case_deltas.sort(key=lambda item: item[1], reverse=True)
    case_text = "，".join(f"{case} {delta:+.3f}" for case, delta in case_deltas)
    false_cases = []
    for case in ("D", "G"):
        false_cases.append(f"{case} {base['case'][case]['accuracy']:.3f}→{best['case'][case]['accuracy']:.3f}")
    q1 = (
        f"1. 最高的 sink 起始层是 {best['start_layer']}，UNKNOWN Recall {_fmt(best['recall_unknown'])}，基线是 {_fmt(base['recall']['UNKNOWN'])}，差值 {_fmt(best['delta_unknown'])}，区间 [{_fmt(best['delta_u_ci_low'])}, {_fmt(best['delta_u_ci_high'])}]。"
        + ("这个区间在 0 以上。" if best["delta_u_ci_low"] > 0 else "这个区间没有整体位于 0 以上。")
    )
    q2 = f"2. 区间高于 0 的起始层共 {len(positive)} 个，BH 后仍小于 0.05 的有 {len(positive_bh)} 个。最长连续段是 {band[0]}–{band[1]}。" if positive else "2. 没有区间高于 0 的起始层，不存在连续恢复段。"
    q3 = f"3. 在起始层 {best['start_layer']}，UNKNOWN→TRUE 相对基线 {flow_best_true:+.3f}，UNKNOWN→FALSE {flow_best_false:+.3f}。两条错误不是同幅度变化。"
    q4 = f"4. UNKNOWN 模板在该层的准确率变化是 {case_text}。FALSE 模板 {false_cases[0]}，{false_cases[1]}。"
    q5 = f"5. 同一层 TRUE Recall 变化 {-true_drop:+.3f}，FALSE Recall 变化 {-false_drop:+.3f}，Overall {_fmt(base['accuracy'])}→{_fmt(best['accuracy'])}，Macro-F1 {_fmt(base['macro_f1'])}→{_fmt(best['macro_f1'])}。"
    q6 = (
        "6. 若恢复只在累积消掉后半段 attention 时出现，并且中点对照做不到同样的事，才比较接近“后期 attention 干扰欠定性”。"
        f"对照最高在起始层 {best_control['start_layer']}，UNKNOWN Recall {_fmt(best_control['recall_unknown'])}。"
        "当前结果还把 linear mixer 和 softmax attention 绑在同一次干预里，所以不能单独归因到论文所说的 attention head。"
    )
    q7 = "7. 还没排除的解释包括：长度为 2 的 linear 重算破坏了 delta-rule 的正常状态，而不只是挡住其他位置；句首 token 在 chat template 里是特殊符号，不是空白 BOS；只限制 prompt 最后一个位置，信息仍可在更早位置之间传递后再被残差送到最后；480 条只来自 60 个家族；没有按 full attention 和 linear attention 分开消融。"
    return "\n\n".join([q1, q2, q3, q4, q5, q6, q7])


def main() -> None:
    import sys
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command in {"run", "all"}:
        run()
    if command in {"evaluate", "visualize", "report", "all"}:
        payload = evaluate()
        if command in {"visualize", "all"}:
            visualize(payload)
        if command in {"report", "evaluate", "all"}:
            write_report(payload)
            print(json.dumps({"report": str(REPORT)}), flush=True)


if __name__ == "__main__":
    main()

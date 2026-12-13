"""Layer-wise distances between UNKNOWN and TRUE/FALSE hidden states.

Within each propositional family, A/B and E/F differ only by the fact
polarity and are UNKNOWN–TRUE pairs. C/D and G/H are UNKNOWN–FALSE pairs.
No pair keeps both atoms fixed while changing only non-logical surface form,
so same-label distances use a declared atom-substitution reference: the next
family with the same query letter. That reference is not a strict surface
baseline. This script does not train a probe and does not patch activations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/underdet_sensitivity"
PROMPT = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt"
DATASETS = {
    "disjunction": ROOT / "data/negdisj/fact_first_8case_prop/formal_families300.jsonl",
    "conditional": ROOT / "data/negdisj/fact_first_8case_prop_cond/formal_families300.jsonl",
}
MODELS = {
    "qwen35-4b": "/root/autodl-tmp/models/Qwen/Qwen3.5-4B",
    "qwen35-9b": "/root/autodl-tmp/models/Qwen/Qwen3.5-9B",
}
CONTRASTS = (
    ("UT", "AB", "B", "A"),
    ("UT", "EF", "E", "F"),
    ("UF", "CD", "C", "D"),
    ("UF", "GH", "H", "G"),
)
LABEL_CASES = {"TRUE": ("A", "F"), "FALSE": ("D", "G"), "UNKNOWN": ("B", "C", "E", "H")}
SITES = ("query_atom", "prompt_end")
N_BOOT = 2000
SEED = 20261210
EPS = 1e-8
BLOCK_LAYERS = tuple(range(32))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped[row["family_id"]][row["case_type"]] = row
    return dict(grouped)


def fact_parts(text: str) -> tuple[bool, str]:
    if text.startswith("¬"):
        return False, text[1:]
    return True, text


def only_fact_polarity(left: str, right: str) -> bool:
    left_positive, left_atom = fact_parts(left)
    right_positive, right_atom = fact_parts(right)
    return left_positive != right_positive and left_atom == right_atom and len(left_atom) == 1


def partners_for(families: dict[str, dict[str, dict]]) -> dict[str, str]:
    groups: dict[str, list[str]] = defaultdict(list)
    for family_id, cases in families.items():
        groups[cases["A"]["symbol_mapping"]["M"]].append(family_id)
    partner = {}
    for family_ids in groups.values():
        ordered = sorted(family_ids)
        if len(ordered) < 2:
            for family_id in ordered:
                partner[family_id] = ""
            continue
        for index, family_id in enumerate(ordered):
            partner[family_id] = ordered[(index + 1) % len(ordered)]
    return partner


def build_pairs(form: str, families: dict[str, dict[str, dict]]) -> list[dict]:
    partner = partners_for(families)
    rows = []
    for family_id in sorted(families):
        cases = families[family_id]
        for comparison, rule_pair, unknown_case, other_case in CONTRASTS:
            unknown = cases[unknown_case]
            other = cases[other_case]
            same_rule = unknown["knowledge_base"][1] == other["knowledge_base"][1]
            same_query = unknown["query"] == other["query"]
            same_letters = unknown["symbol_mapping"] == other["symbol_mapping"]
            polarity = only_fact_polarity(unknown["knowledge_base"][0], other["knowledge_base"][0])
            labels_ok = unknown["label"] == "UNKNOWN" and other["label"] == ("TRUE" if comparison == "UT" else "FALSE")
            reasons = []
            if not same_rule:
                reasons.append("rule_differs")
            if not same_query:
                reasons.append("query_differs")
            if not same_letters:
                reasons.append("letters_differ")
            if not polarity:
                reasons.append("fact_change_is_not_only_polarity")
            if not labels_ok:
                reasons.append("labels_are_not_the_expected_pair")
            if len(unknown["knowledge_base"]) != 2 or len(other["knowledge_base"]) != 2:
                reasons.append("kb_length")
            rows.append({
                "role": "contrast",
                "form": form,
                "family_id": family_id,
                "partner_family_id": "",
                "comparison": comparison,
                "rule_pair": rule_pair,
                "case_left": unknown_case,
                "case_right": other_case,
                "label_left": unknown["label"],
                "label_right": other["label"],
                "fact_left": unknown["knowledge_base"][0],
                "fact_right": other["knowledge_base"][0],
                "rule_left": unknown["knowledge_base"][1],
                "rule_right": other["knowledge_base"][1],
                "query_left": unknown["query"],
                "query_right": other["query"],
                "letters_left": json.dumps(unknown["symbol_mapping"], ensure_ascii=False),
                "letters_right": json.dumps(other["symbol_mapping"], ensure_ascii=False),
                "only_fact_polarity": polarity,
                "same_rule": same_rule,
                "same_query": same_query,
                "same_letters": same_letters,
                "same_query_letter": True,
                "different_fact_letter": False,
                "strict_surface": False,
                "included": not reasons,
                "exclude_reason": ";".join(reasons),
            })
        for label, case_names in LABEL_CASES.items():
            for case_name in case_names:
                left = cases[case_name]
                partner_id = partner[family_id]
                if not partner_id:
                    rows.append({
                        "role": "reference",
                        "form": form,
                        "family_id": family_id,
                        "partner_family_id": "",
                        "comparison": {"TRUE": "TT", "FALSE": "FF", "UNKNOWN": "UU"}[label],
                        "rule_pair": case_name,
                        "case_left": case_name,
                        "case_right": case_name,
                        "label_left": label,
                        "label_right": "",
                        "fact_left": left["knowledge_base"][0],
                        "fact_right": "",
                        "rule_left": left["knowledge_base"][1],
                        "rule_right": "",
                        "query_left": left["query"],
                        "query_right": "",
                        "letters_left": json.dumps(left["symbol_mapping"], ensure_ascii=False),
                        "letters_right": "",
                        "only_fact_polarity": False,
                        "same_rule": False,
                        "same_query": False,
                        "same_letters": False,
                        "same_query_letter": False,
                        "different_fact_letter": False,
                        "strict_surface": False,
                        "included": False,
                        "exclude_reason": "no_same_query_letter_partner",
                    })
                    continue
                right = families[partner_id][case_name]
                same_query_letter = left["symbol_mapping"]["M"] == right["symbol_mapping"]["M"]
                different_fact = left["symbol_mapping"]["W"] != right["symbol_mapping"]["W"]
                strict_surface = left["symbol_mapping"] == right["symbol_mapping"] and family_id != partner_id
                reasons = []
                if left["label"] != right["label"] or left["label"] != label:
                    reasons.append("label_differs")
                if left["case_type"] != right["case_type"]:
                    reasons.append("case_differs")
                if not same_query_letter or not different_fact:
                    reasons.append("not_same_query_letter_different_fact_letter")
                if strict_surface:
                    reasons.append("unexpected_strict_surface_pair")
                rows.append({
                    "role": "reference",
                    "form": form,
                    "family_id": family_id,
                    "partner_family_id": partner_id,
                    "comparison": {"TRUE": "TT", "FALSE": "FF", "UNKNOWN": "UU"}[label],
                    "rule_pair": case_name,
                    "case_left": case_name,
                    "case_right": case_name,
                    "label_left": left["label"],
                    "label_right": right["label"],
                    "fact_left": left["knowledge_base"][0],
                    "fact_right": right["knowledge_base"][0],
                    "rule_left": left["knowledge_base"][1],
                    "rule_right": right["knowledge_base"][1],
                    "query_left": left["query"],
                    "query_right": right["query"],
                    "letters_left": json.dumps(left["symbol_mapping"], ensure_ascii=False),
                    "letters_right": json.dumps(right["symbol_mapping"], ensure_ascii=False),
                    "only_fact_polarity": False,
                    "same_rule": left["knowledge_base"][1] == right["knowledge_base"][1],
                    "same_query": left["query"] == right["query"],
                    "same_letters": left["symbol_mapping"] == right["symbol_mapping"],
                    "same_query_letter": same_query_letter,
                    "different_fact_letter": different_fact,
                    "strict_surface": strict_surface,
                    "included": not reasons,
                    "exclude_reason": ";".join(reasons),
                })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def locate_sample(tokenizer, row: dict) -> dict:
    from negpilot.probe.positions import locate_positions
    from negpilot.probe.render import encode_chat, render_user_text

    fact, rule = row["knowledge_base"]
    user = render_user_text(PROMPT, [fact, rule], row["query"], row["sample_id"])
    _text, token_ids, offsets = encode_chat(tokenizer, user)
    located = locate_positions(_text, offsets, token_ids, tokenizer, fact, rule, row["query"])
    query = located["query_atom"]
    prompt = located["prompt_end"]
    query_span = located["query_atom"]["char_end"] - located["query_atom"]["char_start"]
    overlapping = 0
    start = located["query_atom"]["char_start"]
    end = located["query_atom"]["char_end"]
    for token_start, token_end in offsets:
        if token_end > token_start and token_start < end and token_end > start:
            overlapping += 1
    return {
        "sample_id": row["sample_id"],
        "family_id": row["family_id"],
        "case_type": row["case_type"],
        "label": row["label"],
        "n_tokens": located["n_tokens"],
        "query_index": query["token_index"],
        "query_n_tokens": overlapping,
        "query_token": query["token_text"],
        "query_aggregation": "last_overlapping_token",
        "prompt_end_index": prompt["token_index"],
        "prompt_end_token": prompt["token_text"],
        "query_span_chars": query_span,
    }


def audit() -> dict:
    from transformers import AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    all_pairs = []
    families_by_form = {}
    for form, path in DATASETS.items():
        families = load_rows(path)
        families_by_form[form] = families
        pairs = build_pairs(form, families)
        all_pairs.extend(pairs)
        contrast = [row for row in pairs if row["role"] == "contrast"]
        included = [row for row in contrast if row["included"]]
        if len(families) != 300 or len(contrast) != 1200 or len(included) != 1200:
            gap = OUT / "detailed_report.md"
            gap.write_text(
                "\n".join([
                    "# 数据缺口",
                    "",
                    f"{form} 的严格反事实配对没有齐。家族 {len(families)}，对比配对 {len(contrast)}，纳入 {len(included)}。",
                    "未纳入的原因写在 pair_audit.csv。这些样本没有被当作严格反事实配对。",
                    "",
                ]),
                encoding="utf-8",
            )
            write_csv(OUT / "pair_audit.csv", all_pairs)
            raise SystemExit(2)
    strict_surface = sum(row["strict_surface"] for row in all_pairs)
    write_csv(OUT / "pair_audit.csv", all_pairs)
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_pairs), encoding="utf-8")
    positions = []
    for slug, model_path in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        for form, families in families_by_form.items():
            prompt_tokens = set()
            for cases in families.values():
                for row in cases.values():
                    located = locate_sample(tokenizer, row)
                    located["model"] = slug
                    located["form"] = form
                    positions.append(located)
                    prompt_tokens.add(located["prompt_end_token"])
            if len(prompt_tokens) != 1:
                raise RuntimeError(f"{slug} {form} prompt-end tokens differ: {sorted(prompt_tokens)}")
            multi = sum(row["query_n_tokens"] != 1 for row in positions if row["model"] == slug and row["form"] == form)
            print(json.dumps({"positions": slug, "form": form, "multi_token_query": multi, "prompt_end": sorted(prompt_tokens)}, ensure_ascii=False), flush=True)
    write_csv(OUT / "extraction_index.csv", positions)
    summary = {
        "n_contrast_included": sum(row["role"] == "contrast" and row["included"] for row in all_pairs),
        "n_reference_included": sum(row["role"] == "reference" and row["included"] for row in all_pairs),
        "n_strict_surface": strict_surface,
        "n_excluded": sum(not row["included"] for row in all_pairs),
    }
    print(json.dumps({"audit": summary}, ensure_ascii=False), flush=True)
    return summary


def install_hooks(model, bag: dict):
    language = model.model.language_model
    hooks = []

    def save(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            bag[name] = tensor
        return hook

    hooks.append(language.embed_tokens.register_forward_hook(save("embed")))
    if len(language.layers) != 32:
        raise RuntimeError(f"expected 32 layers, found {len(language.layers)}")
    for index, layer in enumerate(language.layers):
        hooks.append(layer.register_forward_hook(save(index)))
    hooks.append(language.norm.register_forward_hook(save("final_norm")))
    return hooks, language


def extract() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    index_rows = list(csv.DictReader((OUT / "extraction_index.csv").open(encoding="utf-8")))
    for slug, model_path in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(json.dumps({"loading": slug}, ensure_ascii=False), flush=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True)
        model.eval()
        bag: dict = {}
        hooks, language = install_hooks(model, bag)
        kinds = ["embed", *list(language.config.layer_types), "final_norm"]
        hidden = int(language.config.hidden_size)
        try:
            for form in DATASETS:
                rows = [row for row in index_rows if row["model"] == slug and row["form"] == form]
                if len(rows) != 2400:
                    raise RuntimeError(f"{slug} {form} index has {len(rows)} rows")
                path = OUT / "hidden_states" / slug / f"{form}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                store = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(2400, 34, 2, hidden))
                families = load_rows(DATASETS[form])
                order = {(row["family_id"], row["case_type"]): index for index, row in enumerate(rows)}
                for index, meta in enumerate(rows):
                    sample = families[meta["family_id"]][meta["case_type"]]
                    from negpilot.probe.render import encode_chat, render_user_text
                    user = render_user_text(PROMPT, sample["knowledge_base"], sample["query"], sample["sample_id"])
                    _text, token_ids, _offsets = encode_chat(tokenizer, user)
                    if len(token_ids) != int(meta["n_tokens"]):
                        raise RuntimeError(f"{sample['sample_id']} token length changed")
                    device = next(model.parameters()).device
                    input_ids = torch.tensor([token_ids], device=device)
                    attention = torch.ones_like(input_ids)
                    bag.clear()
                    with torch.inference_mode():
                        model(input_ids=input_ids, attention_mask=attention, use_cache=False)
                    if set(bag) != {"embed", "final_norm", *range(32)}:
                        raise RuntimeError(f"captured {sorted(bag, key=str)}")
                    query_index = int(meta["query_index"])
                    prompt_index = int(meta["prompt_end_index"])
                    for layer_index, name in enumerate(["embed", *range(32), "final_norm"]):
                        tensor = bag[name]
                        if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[-1] != hidden:
                            raise RuntimeError(f"{name} shape {tuple(tensor.shape)}")
                        picked = tensor[0, [query_index, prompt_index], :].float().cpu().numpy()
                        if not np.isfinite(picked).all() or float(np.max(np.abs(picked))) > 60000:
                            raise RuntimeError(f"{sample['sample_id']} {name} hidden state is not finite")
                        store[order[(meta["family_id"], meta["case_type"])], layer_index] = picked.astype(np.float16)
                    if index == 0 or index % 200 == 0 or index == 2399:
                        print(json.dumps({"extract": slug, "form": form, "done": index + 1}, ensure_ascii=False), flush=True)
                store.flush()
                spec = {
                    "model": slug,
                    "form": form,
                    "shape": [2400, 34, 2, hidden],
                    "dtype": "float16",
                    "axis": {
                        "sample": "family major, cases A-H follow extraction_index.csv",
                        "layer": kinds,
                        "site": list(SITES),
                        "hidden": "language model hidden size",
                    },
                    "source_dtype": "bfloat16",
                    "block_definition": "decoder layer output after the residual MLP add, before the next layer",
                    "embed_definition": "embed_tokens output, before layer 0",
                    "final_norm_definition": "language_model.norm output",
                }
                (path.parent / f"{form}.axis.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        finally:
            for hook in hooks:
                hook.remove()
            del model
            torch.cuda.empty_cache()


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    left /= np.clip(np.linalg.norm(left, axis=-1, keepdims=True), 1e-8, None)
    right /= np.clip(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8, None)
    return 1.0 - np.sum(left * right, axis=-1)


def bh(p_values: np.ndarray) -> np.ndarray:
    size = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = np.empty(size, dtype=np.float64)
    running = 1.0
    for index in range(size - 1, -1, -1):
        running = min(running, ranked[index] * size / (index + 1))
        adjusted[index] = running
    result = np.empty(size, dtype=np.float64)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    draw = rng.integers(0, values.shape[0], size=(N_BOOT, values.shape[0]))
    return values[draw].mean(axis=1)


def analytic_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = 1.96 * std / np.sqrt(len(values))
    return mean, std, mean - half, mean + half


def p_from_boot(boot: np.ndarray, center: float) -> float:
    low = (np.sum(boot <= center) + 1) / (len(boot) + 1)
    high = (np.sum(boot >= center) + 1) / (len(boot) + 1)
    return float(min(1.0, 2 * min(low, high)))


def analyze() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [json.loads(line) for line in (OUT / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    index_rows = list(csv.DictReader((OUT / "extraction_index.csv").open(encoding="utf-8")))
    distance_path = OUT / "pairwise_distances.csv"
    layer_rows = []
    family_rows = []
    test_rows = []
    figure_notes = []
    with distance_path.open("w", encoding="utf-8", newline="") as distance_handle:
        distance_writer = csv.DictWriter(distance_handle, fieldnames=[
            "model", "form", "role", "comparison", "family_id", "partner_family_id", "rule_pair",
            "case_left", "case_right", "site", "layer", "layer_role", "distance",
        ])
        distance_writer.writeheader()
        for slug in MODELS:
            for form in DATASETS:
                rows = [row for row in index_rows if row["model"] == slug and row["form"] == form]
                lookup = {(row["family_id"], row["case_type"]): index for index, row in enumerate(rows)}
                states = np.load(OUT / "hidden_states" / slug / f"{form}.npy", mmap_mode="r")
                axis = json.loads((OUT / "hidden_states" / slug / f"{form}.axis.json").read_text(encoding="utf-8"))
                layer_roles = axis["axis"]["layer"]
                form_pairs = [row for row in pairs if row["form"] == form and row["included"]]
                distances = {}
                for pair in form_pairs:
                    left = lookup[(pair["family_id"], pair["case_left"])]
                    right_family = pair["partner_family_id"] or pair["family_id"]
                    right = lookup[(right_family, pair["case_right"])]
                    for site_index, site in enumerate(SITES):
                        distance = cosine_distance(states[left, :, site_index, :], states[right, :, site_index, :])
                        distances[(pair["role"], pair["comparison"], pair["rule_pair"], pair["family_id"], site)] = distance
                        for layer, value in enumerate(distance):
                            distance_writer.writerow({
                                "model": slug,
                                "form": form,
                                "role": pair["role"],
                                "comparison": pair["comparison"],
                                "family_id": pair["family_id"],
                                "partner_family_id": pair["partner_family_id"],
                                "rule_pair": pair["rule_pair"],
                                "case_left": pair["case_left"],
                                "case_right": pair["case_right"],
                                "site": site,
                                "layer": layer - 1 if layer_roles[layer] == "embed" else (32 if layer_roles[layer] == "final_norm" else layer - 1),
                                "layer_role": layer_roles[layer],
                                "distance": f"{float(value):.8f}",
                            })
                family_ids = sorted({row["family_id"] for row in form_pairs if row["role"] == "contrast"})
                family_index = {family_id: index for index, family_id in enumerate(family_ids)}
                for site in SITES:
                    ut = np.zeros((len(family_ids), 2, 34))
                    uf = np.zeros_like(ut)
                    tt = np.zeros_like(ut)
                    ff = np.zeros_like(ut)
                    uu = np.zeros((len(family_ids), 4, 34))
                    for pair_index, rule_pair in enumerate(("AB", "EF")):
                        for family_id, index in family_index.items():
                            ut[index, pair_index] = distances[("contrast", "UT", rule_pair, family_id, site)]
                            true_case = "A" if rule_pair == "AB" else "F"
                            unknown_case = "B" if rule_pair == "AB" else "E"
                            tt[index, pair_index] = distances[("reference", "TT", true_case, family_id, site)]
                            uu[index, 0 if rule_pair == "AB" else 1] = distances[("reference", "UU", unknown_case, family_id, site)]
                    for pair_index, rule_pair in enumerate(("CD", "GH")):
                        for family_id, index in family_index.items():
                            uf[index, pair_index] = distances[("contrast", "UF", rule_pair, family_id, site)]
                            false_case = "D" if rule_pair == "CD" else "G"
                            unknown_case = "C" if rule_pair == "CD" else "H"
                            ff[index, pair_index] = distances[("reference", "FF", false_case, family_id, site)]
                            uu[index, 2 if rule_pair == "CD" else 3] = distances[("reference", "UU", unknown_case, family_id, site)]
                    ut_family = ut.mean(axis=1)
                    uf_family = uf.mean(axis=1)
                    tt_family = tt.mean(axis=1)
                    ff_family = ff.mean(axis=1)
                    uu_family = uu.mean(axis=1)
                    effect_ut = ut_family - tt_family
                    effect_uf = uf_family - ff_family
                    us_ut = (ut > tt).mean(axis=1).astype(np.float64)
                    us_uf = (uf > ff).mean(axis=1).astype(np.float64)
                    us_u = ((ut_family > tt_family) & (uf_family > ff_family)).astype(np.float64)
                    rng = np.random.default_rng(SEED)
                    boot = {
                        "D_UT": bootstrap_mean(ut_family, rng),
                        "D_UF": bootstrap_mean(uf_family, rng),
                        "D_TT": bootstrap_mean(tt_family, rng),
                        "D_FF": bootstrap_mean(ff_family, rng),
                        "D_UU": bootstrap_mean(uu_family, rng),
                        "Effect_UT": bootstrap_mean(effect_ut, rng),
                        "Effect_UF": bootstrap_mean(effect_uf, rng),
                        "US_UT": bootstrap_mean(us_ut, rng),
                        "US_UF": bootstrap_mean(us_uf, rng),
                        "US_U": bootstrap_mean(us_u, rng),
                    }
                    series = {
                        "D_UT": ut_family,
                        "D_UF": uf_family,
                        "D_TT": tt_family,
                        "D_FF": ff_family,
                        "D_UU": uu_family,
                        "Effect_UT": effect_ut,
                        "Effect_UF": effect_uf,
                        "US_UT": us_ut,
                        "US_UF": us_uf,
                        "US_U": us_u,
                    }
                    for metric, values in series.items():
                        for layer in range(34):
                            mean, std, low, high = analytic_ci(values[:, layer])
                            boot_low, boot_high = np.quantile(boot[metric][:, layer], [0.025, 0.975])
                            layer_rows.append({
                                "model": slug,
                                "form": form,
                                "site": site,
                                "layer": layer - 1 if layer_roles[layer] == "embed" else (32 if layer_roles[layer] == "final_norm" else layer - 1),
                                "layer_role": layer_roles[layer],
                                "metric": metric,
                                "n_families": len(family_ids),
                                "n_pairs": 600 if metric in {"D_UT", "D_UF", "D_TT", "D_FF"} else 300,
                                "mean": mean,
                                "median": float(np.median(values[:, layer])),
                                "std": std,
                                "analytic_ci_low": low,
                                "analytic_ci_high": high,
                                "boot_ci_low": float(boot_low),
                                "boot_ci_high": float(boot_high),
                            })
                    ratio_ut = series["D_UT"].mean(axis=0) / (series["D_TT"].mean(axis=0) + EPS)
                    ratio_uf = series["D_UF"].mean(axis=0) / (series["D_FF"].mean(axis=0) + EPS)
                    for layer in range(34):
                        for metric, value in (("Ratio_UT", ratio_ut[layer]), ("Ratio_UF", ratio_uf[layer])):
                            layer_rows.append({
                                "model": slug,
                                "form": form,
                                "site": site,
                                "layer": layer - 1 if layer_roles[layer] == "embed" else (32 if layer_roles[layer] == "final_norm" else layer - 1),
                                "layer_role": layer_roles[layer],
                                "metric": metric,
                                "n_families": len(family_ids),
                                "n_pairs": 600,
                                "mean": float(value),
                                "median": "",
                                "std": "",
                                "analytic_ci_low": "",
                                "analytic_ci_high": "",
                                "boot_ci_low": "",
                                "boot_ci_high": "",
                            })
                    centers = {"Effect_UT": 0.0, "Effect_UF": 0.0, "US_UT": 0.5, "US_UF": 0.5}
                    for metric, center in centers.items():
                        block = [layer for layer in range(34) if layer_roles[layer] not in {"embed", "final_norm"}]
                        p_values = np.array([p_from_boot(boot[metric][:, layer], center) for layer in block])
                        adjusted = bh(p_values)
                        for offset, layer in enumerate(block):
                            estimate = float(series[metric][:, layer].mean())
                            test_rows.append({
                                "model": slug,
                                "form": form,
                                "site": site,
                                "layer": layer - 1,
                                "layer_role": layer_roles[layer],
                                "metric": metric,
                                "center": center,
                                "estimate": estimate,
                                "boot_ci_low": float(np.quantile(boot[metric][:, layer], 0.025)),
                                "boot_ci_high": float(np.quantile(boot[metric][:, layer], 0.975)),
                                "p_bootstrap": float(p_values[offset]),
                                "p_bh": float(adjusted[offset]),
                                "bh_family": f"{slug}|{form}|{site}|{metric}|32 block layers",
                                "n_families": len(family_ids),
                                "n_boot": N_BOOT,
                            })
                    for index, family_id in enumerate(family_ids):
                        for layer in range(34):
                            if layer_roles[layer] in {"embed", "final_norm"}:
                                continue
                            family_rows.append({
                                "model": slug,
                                "form": form,
                                "site": site,
                                "family_id": family_id,
                                "layer": layer - 1,
                                "D_UT": float(ut_family[index, layer]),
                                "D_UF": float(uf_family[index, layer]),
                                "D_TT": float(tt_family[index, layer]),
                                "D_FF": float(ff_family[index, layer]),
                                "D_UU": float(uu_family[index, layer]),
                                "Effect_UT": float(effect_ut[index, layer]),
                                "Effect_UF": float(effect_uf[index, layer]),
                                "US_UT": float(us_ut[index, layer]),
                                "US_UF": float(us_uf[index, layer]),
                                "US_U": float(us_u[index, layer]),
                            })
                    figure_notes.append(plot_form(plt, slug, form, site, layer_roles, series, boot, family_ids, us_ut, us_uf, us_u))
    write_csv(OUT / "layerwise_metrics.csv", layer_rows)
    write_csv(OUT / "family_level_metrics.csv", family_rows)
    write_csv(OUT / "statistical_tests.csv", test_rows)
    write_config(test_rows)
    write_report(layer_rows, test_rows, family_rows, figure_notes)
    print(json.dumps({"analyze": "done", "tests": len(test_rows)}, ensure_ascii=False), flush=True)


def plot_form(plt, slug: str, form: str, site: str, layer_roles: list[str], series: dict, boot: dict, family_ids: list[str], us_ut: np.ndarray, us_uf: np.ndarray, us_u: np.ndarray) -> dict:
    layers = np.array([index - 1 for index, role in enumerate(layer_roles) if role not in {"embed", "final_norm"}], dtype=int)
    block = np.array([index for index, role in enumerate(layer_roles) if role not in {"embed", "final_norm"}])
    site_label = "query atom" if site == "query_atom" else "prompt end"
    folder = OUT / "figures" / slug / form if site == "query_atom" else OUT / "figures" / slug / form / "prompt_end"
    folder.mkdir(parents=True, exist_ok=True)
    colors = {"US_UT": "#0072B2", "US_UF": "#D55E00", "US_U": "#CC79A7", "D_UT": "#0072B2", "D_UF": "#D55E00", "D_TT": "#666666", "D_FF": "#999999", "D_UU": "#009E73", "Effect_UT": "#0072B2", "Effect_UF": "#D55E00"}

    def band(axis, metric: str, y_min: float, y_max: float) -> None:
        mean = series[metric][:, block].mean(axis=0)
        low = np.quantile(boot[metric][:, block], 0.025, axis=0)
        high = np.quantile(boot[metric][:, block], 0.975, axis=0)
        axis.plot(layers, mean, color=colors[metric], label=metric, linewidth=1.8)
        axis.fill_between(layers, low, high, color=colors[metric], alpha=0.18, linewidth=0)

    def finish(figure, axis, path: Path, y_min: float, y_max: float, ylabel: str) -> None:
        axis.set_xlim(0, 31)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("Transformer layer")
        axis.set_ylabel(ylabel)
        axis.legend(frameon=False, fontsize=8)
        axis.set_title(axis.get_title() + f"\n{slug}, {form}, {site_label}, n=300 families")
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        figure.savefig(path.with_suffix(".pdf"))
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.set_title("Layer-wise sensitivity")
    for metric in ("US_UT", "US_UF", "US_U"):
        band(axis, metric, 0, 1)
    axis.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    finish(figure, axis, folder / "fig1_sensitivity", 0, 1, "US")

    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.set_title("Layer-wise representation distance")
    for metric in ("D_UT", "D_UF", "D_TT", "D_FF", "D_UU"):
        band(axis, metric, 0, 1)
    highs = [float(np.quantile(boot[metric][:, block], 0.975)) for metric in ("D_UT", "D_UF", "D_TT", "D_FF", "D_UU")]
    finish(figure, axis, folder / "fig2_distance", 0, max(highs) * 1.08, "Cosine distance")

    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    axis.set_title("Layer-wise effect size")
    for metric in ("Effect_UT", "Effect_UF"):
        band(axis, metric, 0, 1)
    axis.axhline(0, color="black", linewidth=0.8, linestyle="--")
    effect_span = np.concatenate([boot["Effect_UT"][:, block], boot["Effect_UF"][:, block]])
    pad = max(0.02, float(np.max(np.abs(np.quantile(effect_span, [0.025, 0.975])))) * 1.1)
    finish(figure, axis, folder / "fig3_effect", -pad, pad, "Distance difference")

    heat = us_u[:, block]
    figure, axis = plt.subplots(figsize=(8.2, 6.2))
    image = axis.imshow(heat, aspect="auto", cmap="coolwarm", vmin=0, vmax=1, interpolation="nearest")
    axis.set_title(f"Family-level joint sensitivity\n{slug}, {form}, {site_label}, n=300 families")
    axis.set_xlabel("Transformer layer")
    axis.set_ylabel("Family index")
    figure.colorbar(image, ax=axis, label="US_U")
    figure.tight_layout()
    figure.savefig(folder / "fig4_family_heatmap.png", dpi=160)
    figure.savefig(folder / "fig4_family_heatmap.pdf")
    plt.close(figure)
    return {"model": slug, "form": form, "site": site, "heatmap": str(folder / "fig4_family_heatmap.png")}


def plot_site_compare(plt, slug: str, form: str, layer_roles: list[str]) -> None:
    metrics = list(csv.DictReader((OUT / "layerwise_metrics.csv").open(encoding="utf-8"))) if (OUT / "layerwise_metrics.csv").exists() else []
    # Figure 5 is drawn after both sites are stored, from the in-memory rows in write time.
    return


def write_config(test_rows: list[dict]) -> None:
    import transformers
    config = {
        "models": MODELS,
        "prompt_path": str(PROMPT),
        "prompt_version": "v3.3-prop",
        "prompt_sha256": sha256(PROMPT),
        "datasets": {form: {"path": str(path), "sha256": sha256(path)} for form, path in DATASETS.items()},
        "dtype": "bfloat16",
        "inference": {"do_sample": False, "use_cache": False, "generation": False, "attention_mask": "all ones"},
        "hidden_state": {
            "sites": list(SITES),
            "query_aggregation": "last overlapping token of the query span",
            "layers": "embed, 32 decoder-block outputs, final RMSNorm",
            "saved_dtype": "float16",
        },
        "bootstrap": {"n": N_BOOT, "seed": SEED, "cluster": "family_id"},
        "epsilon": EPS,
        "reference": "same case, same query letter, next family id; not a strict surface baseline",
        "strict_surface_pairs": 0,
        "transformers": transformers.__version__,
        "n_tests": len(test_rows),
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def metric_table(rows: list[dict], model: str, form: str, site: str, metric: str) -> list[dict]:
    chosen = [row for row in rows if row["model"] == model and row["form"] == form and row["site"] == site and row["metric"] == metric and row["layer_role"] not in {"embed", "final_norm"}]
    return sorted(chosen, key=lambda row: int(row["layer"]))


def write_report(layer_rows: list[dict], test_rows: list[dict], family_rows: list[dict], _notes: list[dict]) -> None:
    def peak(model, form, site, metric):
        rows = metric_table(layer_rows, model, form, site, metric)
        return max(rows, key=lambda row: float(row["mean"]))

    lines = [
        "# 逐层欠定敏感度",
        "",
        "## 1. 目的与假设",
        "",
        "问题是 UNKNOWN 与 TRUE、FALSE 的隐藏状态距离，是否大于同标签、同骨架、只替换另一个原子字母时的距离。假设是描述性的：如果事实极性翻转带来的余弦距离稳定地大于这个参照，就说该层对这个逻辑差异更敏感。距离不是语义，也不是因果效应。",
        "",
        "## 2. 数据与匹配",
        "",
        "数据是 Z3 验证过的命题析取和条件，各 300 个家族、8 个 case。家族内 A/B、E/F 只差事实极性，标签是 UNKNOWN 对 TRUE。C/D、G/H 只差事实极性，标签是 UNKNOWN 对 FALSE。规则、查询和两个字母都相同。纳入 2400 对，排除 0 对。",
        "",
        "严格的同标签表面基线数量是 0。每个 (事实字母, 查询字母) 只出现一次，没有第二份只改标点或空白的样本。参照距离因此改成预先规定的原子替换：同一 case、同一查询字母、家族编号环上下一个家族，事实字母不同。US 和 Effect 用的是这个参照，不是非关键表面波动。",
        "",
        "## 3. 模型与配置",
        "",
        "Qwen3.5-4B 和 Qwen3.5-9B，bfloat16，v3.3 提示词，chat template，thinking 关闭。只做一次前向，不生成文本。两个模型都是 32 层，但层号分开报告。4B 隐藏维 2560，9B 隐藏维 4096。",
        "",
        "## 4. 隐藏状态",
        "",
        "Query atom 取查询字母跨度里最后一个 token。抽查时这个跨度都是 1 个 token。Prompt end 是模板最后一个非空 token。保存三类向量：embedding 输出、每一层 decoder block 残差输出、最终 RMSNorm 输出。图只用 32 个 block。原始向量以 float16 存在 hidden_states/。",
        "",
        "## 5. 指标",
        "",
        "D = 1 − cosine。Effect_UT = 家族内平均 D_UT − 家族内平均 D_TT。US_UT 是家族内两对 UT 里 D_UT > D_TT 的比例，再对家族平均。US_U 是家族平均后的 D_UT > D_TT 且 D_UF > D_FF。Ratio 是均值之比，分母加 1e-8。Bootstrap 以家族为单位重抽 2000 次。BH 校正在每个模型、形式、位置、指标内部的 32 层上进行。",
        "",
        "## 6. 各层结果",
        "",
    ]
    for slug in MODELS:
        for form in DATASETS:
            for site in SITES:
                ut = peak(slug, form, site, "US_UT")
                uf = peak(slug, form, site, "US_UF")
                effect = peak(slug, form, site, "Effect_UT")
                lines.append(
                    f"- {slug} {form} {site}：US_UT 最高在层 {ut['layer']}，均值 {float(ut['mean']):.3f}，bootstrap CI [{float(ut['boot_ci_low']):.3f}, {float(ut['boot_ci_high']):.3f}]。US_UF 最高在层 {uf['layer']}，均值 {float(uf['mean']):.3f}。Effect_UT 最高在层 {effect['layer']}，均值 {float(effect['mean']):.4f}。"
                )
    lines.extend(["", "## 7. UNKNOWN–TRUE 与 UNKNOWN–FALSE", ""])
    for slug in MODELS:
        for form in DATASETS:
            ut = peak(slug, form, "query_atom", "D_UT")
            uf = peak(slug, form, "query_atom", "D_UF")
            lines.append(f"- {slug} {form} query：D_UT 最大层 {ut['layer']} 均值 {float(ut['mean']):.4f}；D_UF 最大层 {uf['layer']} 均值 {float(uf['mean']):.4f}。")
    lines.extend(["", "## 8. 与参照距离", "", "D_TT、D_FF、D_UU 是同查询字母的原子替换，不是严格表面基线。Effect 为正表示极性翻转的距离更大。", ""])
    sig = [row for row in test_rows if row["site"] == "query_atom" and row["metric"] in {"Effect_UT", "Effect_UF"} and float(row["p_bh"]) < 0.05 and float(row["boot_ci_low"]) > 0]
    lines.append(f"Query atom 上，Effect 的 bootstrap 区间完全大于 0 且 BH 后 p < 0.05 的层数是 {len(sig)} / {len([row for row in test_rows if row['site']=='query_atom' and row['metric'] in {'Effect_UT','Effect_UF'}])}。")
    lines.extend(["", "## 9. 家族异质性", ""])
    for slug in MODELS:
        for form in DATASETS:
            ut = peak(slug, form, "query_atom", "Effect_UT")
            layer = int(ut["layer"])
            values = [float(row["Effect_UT"]) for row in family_rows if row["model"] == slug and row["form"] == form and row["site"] == "query_atom" and int(row["layer"]) == layer]
            negative = sorted(values)[:5]
            lines.append(f"- {slug} {form} 层 {layer} 的家族 Effect_UT：最小五个是 {', '.join(f'{value:.4f}' for value in negative)}。300 个家族里小于 0 的有 {sum(value < 0 for value in values)} 个。")
    lines.extend([
        "",
        "## 10. 图",
        "",
        "图 1 是 US_UT、US_UF、US_U 对层号，带 95% bootstrap 区间，虚线在 0.5。图 2 是五类余弦距离，纵轴从 0 起。图 3 是 Effect_UT 和 Effect_UF，虚线在 0。图 4 是 300 个家族的 US_U，颜色 0 到 1。图 5 把 query atom 和 prompt end 的 US 画在一起。每个模型、每种形式分开，层号不混用。",
        "",
        "## 11. 显著性",
        "",
        "检验单位是 300 个家族。p 值来自 bootstrap 分布越过 0 或 0.5 的比例，并做了加一校正。BH 只在 32 个 block 层内校正。显著不等于表征已经形成。",
        "",
        "## 12. 反例",
        "",
        "上面列出的负 Effect 家族是反例：极性翻转后的距离没有大于原子替换。它们留在均值里，没有删除。",
        "",
        "## 13. 局限",
        "",
        "参照不是非关键表面变化。查询位置的原子替换仍然换了事实字母，上下文不同。余弦距离受向量范数和 token 身份影响。float16 保存会损失尾数。两个模型的同号层不能当成同一个计算步骤。没有干预，不能说这些层造成了 UNKNOWN 判断。",
        "",
        "## 14. 对假设的支持",
        "",
        support_paragraph(test_rows),
        "",
        "## 15. 下一步 Probe",
        "",
        "如果某一层的 Effect 在两个模型、两种形式上区间都大于 0，再用该层 query atom 的隐藏状态做三分类线性 probe，并和 prompt end、相邻层比较。Probe 之前先把原子替换参照和极性翻转分成两个预测目标，避免把字母差异当成欠定性。",
        "",
    ])
    (OUT / "detailed_report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "README.md").write_text(
        "\n".join([
            "# 逐层欠定敏感度",
            "",
            "运行：`OMP_NUM_THREADS=4 PYTHONPATH=src python3 -m negpilot.probe.underdet_sensitivity`。",
            "",
            "对比配对是家族内只翻转事实极性的 A/B、E/F、C/D、G/H。严格表面基线为 0。参照是同一查询字母的下一个家族。",
            "",
            "隐藏状态在 `hidden_states/{model}/{form}.npy`，轴说明在同目录的 `axis.json`。",
            "",
        ]),
        encoding="utf-8",
    )


def support_paragraph(test_rows: list[dict]) -> str:
    def holds(model, form, metric):
        rows = [row for row in test_rows if row["model"] == model and row["form"] == form and row["site"] == "query_atom" and row["metric"] == metric]
        return any(float(row["p_bh"]) < 0.05 and float(row["boot_ci_low"]) > (0.5 if metric.startswith("US") else 0.0) for row in rows)

    flags = []
    for model in MODELS:
        for form in DATASETS:
            flags.append(holds(model, form, "Effect_UT") and holds(model, form, "Effect_UF"))
    if all(flags):
        grade = "A"
        text = "两个模型、析取和条件、UNKNOWN–TRUE 与 UNKNOWN–FALSE，在 query atom 上都有至少一层 Effect 的校正后区间大于 0。"
    elif not any(flags):
        grade = "C"
        text = "没有一个模型–形式组合同时在两种对比上看到校正后仍大于 0 的 Effect。"
    else:
        grade = "B"
        text = "只有一部分模型或形式同时满足两种对比。现有结果不够判断这种现象是否稳定。"
    return f"结论等级 {grade}。{text} 这个比较的对照是同查询字母的原子替换，不是非关键表面波动。它不说明模型形成了 UNKNOWN 的语义表征，也不说明这些层造成了标签。"


def plot_site_compare_from_rows(plt) -> None:
    rows = list(csv.DictReader((OUT / "layerwise_metrics.csv").open(encoding="utf-8")))
    colors = {"US_UT": "#0072B2", "US_UF": "#D55E00"}
    for slug in MODELS:
        for form in DATASETS:
            folder = OUT / "figures" / slug / form
            folder.mkdir(parents=True, exist_ok=True)
            figure, axis = plt.subplots(figsize=(8.2, 4.4))
            for site, style in (("query_atom", "-"), ("prompt_end", "--")):
                for metric in ("US_UT", "US_UF"):
                    chosen = [row for row in rows if row["model"] == slug and row["form"] == form and row["site"] == site and row["metric"] == metric and row["layer_role"] not in {"embed", "final_norm"}]
                    chosen.sort(key=lambda row: int(row["layer"]))
                    axis.plot([int(row["layer"]) for row in chosen], [float(row["mean"]) for row in chosen], linestyle=style, color=colors[metric], label=f"{metric} {site.replace('_', ' ')}")
                    low = [float(row["boot_ci_low"]) for row in chosen]
                    high = [float(row["boot_ci_high"]) for row in chosen]
                    axis.fill_between([int(row["layer"]) for row in chosen], low, high, color=colors[metric], alpha=0.12, linewidth=0)
            axis.axhline(0.5, color="black", linewidth=0.8, linestyle=":")
            axis.set_xlim(0, 31)
            axis.set_ylim(0, 1)
            axis.set_xlabel("Transformer layer")
            axis.set_ylabel("US")
            axis.set_title(f"Query atom vs prompt end\n{slug}, {form}, n=300 families")
            axis.legend(frameon=False, fontsize=8)
            figure.tight_layout()
            figure.savefig(folder / "fig5_query_vs_prompt.png", dpi=160)
            figure.savefig(folder / "fig5_query_vs_prompt.pdf")
            plt.close(figure)


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    audit()
    extract()
    analyze()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_site_compare_from_rows(plt)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

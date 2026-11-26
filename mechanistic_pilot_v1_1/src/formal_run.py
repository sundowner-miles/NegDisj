"""Formal mechanistic run. Loads weights only when MECHANISTIC_FORMAL_RUN=1."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

from logit_lens import three_way
from model_adapter import PreparationOnlyError
from prompt_builder import render_user
from tokenizer_alignment import tokens_for_char_span, user_offset_in_chat

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
LLAMA_SERVER = Path("/root/autodl-tmp/llama.cpp/build/bin/llama-server")
LLAMA_URL = "http://127.0.0.1:8081"
ROLES = (
    "fact_negation",
    "fact_predicate",
    "fact_individual",
    "rule_left_negation",
    "rule_left_predicate",
    "rule_left_individual",
    "rule_operator",
    "rule_right_predicate",
    "rule_right_individual",
    "query_predicate",
    "query_individual",
    "final",
)
FACT_ROLES = ("fact_negation", "fact_predicate", "fact_individual")
RULE_ROLES = (
    "rule_left_negation",
    "rule_left_predicate",
    "rule_left_individual",
    "rule_operator",
    "rule_right_predicate",
    "rule_right_individual",
)
QUERY_ROLES = ("query_predicate", "query_individual")
DIRECTIONS = (
    ("fact_to_rule", FACT_ROLES, RULE_ROLES),
    ("rule_to_query", RULE_ROLES, QUERY_ROLES),
    ("query_to_rule", QUERY_ROLES, RULE_ROLES),
    ("query_to_fact", QUERY_ROLES, FACT_ROLES),
    ("final_to_fact", ("final",), FACT_ROLES),
    ("final_to_rule", ("final",), RULE_ROLES),
    ("final_to_query", ("final",), QUERY_ROLES),
    ("final_to_fact_negation", ("final",), ("fact_negation",)),
    ("final_to_rule_left_negation", ("final",), ("rule_left_negation",)),
    ("final_to_rule_right_predicate", ("final",), ("rule_right_predicate",)),
    ("final_to_fact_individual", ("final",), ("fact_individual",)),
    ("final_to_query_individual", ("final",), ("query_individual",)),
)


def require_formal_run() -> None:
    if os.environ.get("MECHANISTIC_FORMAL_RUN") != "1":
        raise PreparationOnlyError("Set MECHANISTIC_FORMAL_RUN=1 after an explicit instruction to start.")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_label(raw: str | None) -> dict[str, str | None]:
    from negpilot.evalkit.parse import parse_model_output

    parsed = parse_model_output(raw)
    label = parsed["predicted_label"]
    if label not in {"TRUE", "FALSE", "UNKNOWN"}:
        label = "invalid"
    return {"predicted_label": label, "parse_status": parsed["parse_status"]}


def sample_dir(model_id: str, sample_id: str) -> Path:
    return ROOT / "outputs" / "runs" / model_id / sample_id


def load_samples(limit: int | None) -> list[dict[str, Any]]:
    rows = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    if limit is not None:
        return rows[:limit]
    return rows


def span_index(spans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {span["span_id"]: span for span in spans}


def indexes_for(spans: dict[str, dict[str, Any]], names: tuple[str, ...], final_index: int) -> list[int]:
    chosen: list[int] = []
    for name in names:
        if name == "final":
            chosen.append(final_index)
            continue
        span = spans.get(name)
        if not span or span.get("token_start") is None:
            continue
        chosen.extend(range(int(span["token_start"]), int(span["token_end"])))
    return sorted(set(chosen))


def label_ids(spans: list[dict[str, Any]]) -> dict[str, dict[str, list[int]]]:
    found = {}
    for span in spans:
        if span.get("region") != "OUTPUT":
            continue
        found[span["text"]] = {
            "bare": list(span["token_ids"]),
            "space": list(span["leading_space_token_ids"]),
        }
    return found


class Probe:
    def __init__(self) -> None:
        self.spans: dict[str, dict[str, Any]] = {}
        self.final_index = 0
        self.active = False
        self.want_attention = False
        self.residual: dict[int, torch.Tensor] = {}
        self.present: dict[int, list[bool]] = {}
        self.attention: list[dict[str, Any]] = []
        self.attention_missing = False

    def clear(self) -> None:
        self.residual.clear()
        self.present.clear()
        self.attention.clear()
        self.attention_missing = False


def install_hooks(model, probe: Probe) -> None:
    text = model.model.language_model

    def residual_hook(layer_idx: int):
        def hook(_module, _args, output):
            if not probe.active:
                return
            hidden = output if torch.is_tensor(output) else output[0]
            row = hidden[0].detach()
            pooled = []
            mask = []
            width = row.shape[-1]
            for role in ROLES:
                if role == "final":
                    pooled.append(row[-1].float().cpu())
                    mask.append(True)
                    continue
                span = probe.spans.get(role)
                if not span or span.get("token_start") is None:
                    pooled.append(torch.zeros(width))
                    mask.append(False)
                    continue
                start = int(span["token_start"])
                end = int(span["token_end"])
                pooled.append(row[start:end].float().mean(dim=0).cpu())
                mask.append(True)
            probe.residual[layer_idx] = torch.stack(pooled)
            probe.present[layer_idx] = mask

        return hook

    def attention_hook(module, _args, output):
        if not probe.active or not probe.want_attention:
            return
        weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if weights is None:
            probe.attention_missing = True
            return
        matrix = weights[0].detach().float()
        layer_idx = int(module.layer_idx)
        for head in range(matrix.shape[0]):
            sheet = matrix[head]
            for name, query_roles, key_roles in DIRECTIONS:
                query_at = indexes_for(probe.spans, query_roles, probe.final_index)
                key_at = indexes_for(probe.spans, key_roles, probe.final_index)
                mass = None
                if query_at and key_at:
                    taken = sheet[query_at][:, key_at].sum(dim=-1).mean()
                    mass = float(taken)
                probe.attention.append(
                    {"layer": layer_idx, "head": head, "direction": name, "mass": mass}
                )
        del matrix

    for index, layer in enumerate(text.layers):
        layer.register_forward_hook(residual_hook(index))
        if getattr(layer, "block_type", "") == "full_attention":
            layer.self_attn.register_forward_hook(attention_hook)


def set_attention(model, name: str) -> str:
    configs = [model.config, model.model.language_model.config]
    text = getattr(model.config, "text_config", None)
    if text is not None:
        configs.append(text)
    previous = getattr(model.model.language_model.config, "_attn_implementation", None)
    for config in configs:
        if hasattr(config, "_attn_implementation"):
            config._attn_implementation = name
    return str(previous)


def current_attention(model) -> str:
    return str(getattr(model.model.language_model.config, "_attn_implementation", None))


def encode_prompt(tokenizer, user_text: str, device) -> dict[str, Any]:
    messages = [{"role": "user", "content": user_text}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    encoded = {key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()}
    return encoded


def generate_text(model, tokenizer, user_text: str) -> dict[str, Any]:
    device = next(model.parameters()).device
    encoded = encode_prompt(tokenizer, user_text, device)
    input_len = int(encoded["input_ids"].shape[-1])
    started = time.perf_counter()
    with torch.inference_mode():
        sequences = model.generate(**encoded, max_new_tokens=8, do_sample=False)
    new_ids = sequences[0, input_len:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True)
    parsed = parse_label(raw)
    return {
        "raw_output": raw,
        "input_tokens": input_len,
        "output_tokens": int(new_ids.shape[-1]),
        "first_token_id": int(new_ids[0]) if len(new_ids) else None,
        "latency_seconds": time.perf_counter() - started,
        **parsed,
    }


def lens_from_vector(vector: torch.Tensor, norm, lm_head, ids: dict[str, list[int]]) -> dict[str, float]:
    device = next(lm_head.parameters()).device
    dtype = next(lm_head.parameters()).dtype
    hidden = vector.to(device=device, dtype=dtype).view(1, 1, -1)
    with torch.inference_mode():
        logits = lm_head(norm(hidden))[0, 0]

    def one(kind: str) -> dict[str, float]:
        true_id, false_id, unknown_id = (ids[label][kind][0] for label in ("TRUE", "FALSE", "UNKNOWN"))
        return three_way(float(logits[true_id]), float(logits[false_id]), float(logits[unknown_id]))

    bare = one("bare")
    spaced = one("space")
    return {
        **bare,
        "logit_true_space": spaced["logit_true"],
        "logit_false_space": spaced["logit_false"],
        "logit_unknown_space": spaced["logit_unknown"],
        "margin_true_unknown_space": spaced["margin_true_unknown"],
    }


def forward_probe(model, tokenizer, user_text: str, spans: dict[str, dict[str, Any]], probe: Probe, want_attention: bool) -> None:
    device = next(model.parameters()).device
    encoded = encode_prompt(tokenizer, user_text, device)
    probe.clear()
    probe.active = True
    probe.spans = spans
    probe.final_index = int(encoded["input_ids"].shape[-1]) - 1
    probe.want_attention = want_attention
    with torch.inference_mode():
        model(**encoded, use_cache=False)
    probe.active = False


def write_sample(model_id: str, payload: dict[str, Any], vectors: torch.Tensor, present: torch.Tensor) -> None:
    import numpy as np

    folder = sample_dir(model_id, payload["sample_id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prediction.json").write_text(json.dumps(payload["prediction"], ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "lens.json").write_text(json.dumps(payload["lens"], ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "attention.json").write_text(json.dumps(payload["attention"], ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        folder / "residual.npz",
        vectors=vectors.numpy().astype("float16"),
        present=present.numpy(),
        roles=np.array(ROLES),
    )


def hf_model(spec: dict[str, Any], samples: list[dict[str, Any]], span_rows: list[dict[str, Any]]) -> None:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.manual_seed(20261116)
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], trust_remote_code=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        spec["path"],
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    model.eval()
    default_impl = current_attention(model)
    probe = Probe()
    install_hooks(model, probe)
    by_sample = {row["sample_id"]: row for row in span_rows if row["model_id"] == spec["id"]}
    ids = label_ids(next(iter(by_sample.values()))["spans"])
    for label, item in ids.items():
        if len(item["bare"]) != 1 or len(item["space"]) != 1:
            raise RuntimeError(f"{spec['id']} label {label} is not a single token: {item}")
    norm = model.model.language_model.norm
    head = model.lm_head
    probe_rows = [row for row in samples if row["case_type"] == "A"][:2] + [row for row in samples if row["case_type"] == "B"][:2]
    consistency = []
    for row in probe_rows:
        user = render_user(row)
        set_attention(model, default_impl)
        default_text = generate_text(model, tokenizer, user)["raw_output"]
        set_attention(model, "eager")
        eager_text = generate_text(model, tokenizer, user)["raw_output"]
        consistency.append(
            {
                "sample_id": row["sample_id"],
                "default_output": default_text,
                "eager_output": eager_text,
                "same": default_text.strip() == eager_text.strip(),
            }
        )
    set_attention(model, default_impl)
    manifest = {
        "model_id": spec["id"],
        "path": spec["path"],
        "default_attention": default_impl,
        "generation_attention": default_impl,
        "residual_attention": default_impl,
        "eager_consistency": consistency,
        "eager_matches": sum(1 for item in consistency if item["same"]),
        "eager_checked": len(consistency),
        "label_token_ids": ids,
        "normalization": "block output, then the final Qwen3_5RMSNorm (x * rsqrt * (1 + weight)), then lm_head",
        "primary_label_variant": "bare token after the newline that ends the chat prompt",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps({"event": "consistency", "model": spec["id"], **{k: manifest[k] for k in ("default_attention", "eager_matches", "eager_checked")}}), flush=True)
    for index, row in enumerate(samples, start=1):
        folder = sample_dir(spec["id"], row["sample_id"])
        if (folder / "prediction.json").is_file() and (folder / "residual.npz").is_file():
            continue
        user = render_user(row)
        spans = span_index(by_sample[row["sample_id"]]["spans"])
        set_attention(model, default_impl)
        generated = generate_text(model, tokenizer, user)
        forward_probe(model, tokenizer, user, spans, probe, want_attention=True)
        layers = sorted(probe.residual)
        if layers != list(range(len(layers))):
            raise RuntimeError(f"missing decoder layers: {layers}")
        stacked = torch.stack([probe.residual[layer] for layer in layers]).clone()
        present = torch.tensor([probe.present[layer] for layer in layers], dtype=torch.bool)
        attention_rows = list(probe.attention)
        attention_source = default_impl
        if probe.attention_missing or not attention_rows:
            set_attention(model, "eager")
            forward_probe(model, tokenizer, user, spans, probe, want_attention=True)
            attention_rows = list(probe.attention)
            attention_source = "eager" if attention_rows and not probe.attention_missing else "unavailable"
            set_attention(model, default_impl)
        lens_rows = []
        for layer in layers:
            scores = lens_from_vector(stacked[layer, ROLES.index("final")], norm, head, ids)
            lens_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "family_id": row["family_id"],
                    "case_type": row["case_type"],
                    "gold_label": row["label"],
                    "layer": layer,
                    "normalization": "final_rmsnorm_then_lm_head",
                    **scores,
                }
            )
        prediction = {
            "sample_id": row["sample_id"],
            "family_id": row["family_id"],
            "case_type": row["case_type"],
            "gold_label": row["label"],
            "model_id": spec["id"],
            "attention_source": attention_source,
            "generation_attention": default_impl,
            **generated,
        }
        write_sample(
            spec["id"],
            {"sample_id": row["sample_id"], "prediction": prediction, "lens": lens_rows, "attention": attention_rows},
            stacked,
            present,
        )
        if index == 1 or index % 10 == 0 or index == len(samples):
            print(
                f"{spec['id']} {index}/{len(samples)} {row['sample_id']} {prediction['predicted_label']} attn={attention_source}",
                flush=True,
            )
    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["attention_source_counts"] = {}
    out = ROOT / "outputs" / "runs" / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class LlamaServer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.process = None
        self.log_path = ROOT / "outputs" / "runs" / "qwen38-27b" / "llama-server.log"

    def start(self) -> None:
        import subprocess

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        handle = self.log_path.open("w", encoding="utf-8")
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
                raise RuntimeError(f"llama-server exited {self.process.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(LLAMA_URL + "/health", timeout=2) as response:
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


def piece_text(piece: Any) -> str:
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list):
        return bytes(int(value) for value in piece).decode("utf-8", errors="replace")
    return str(piece)


def piece_bytes(piece: Any) -> bytes:
    if isinstance(piece, str):
        return piece.encode("utf-8")
    if isinstance(piece, list):
        return bytes(int(value) for value in piece)
    return str(piece).encode("utf-8")


def align_27b(
    user_text: str,
    chat: str,
    tokens: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    label_tokens: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    chat_bytes = chat.encode("utf-8")
    byte_to_char: list[int] = []
    for index, char in enumerate(chat):
        byte_to_char.extend([index] * len(char.encode("utf-8")))
    cursor = 0
    offsets = []
    for token in tokens:
        raw = piece_bytes(token["piece"])
        at = chat_bytes.find(raw, cursor) if raw else -1
        if at < 0 or at + len(raw) > len(byte_to_char):
            offsets.append((-1, -1))
            continue
        offsets.append((byte_to_char[at], byte_to_char[at + len(raw) - 1] + 1))
        cursor = at + len(raw)
    user_at = user_offset_in_chat(chat, user_text)
    copied = []
    for span in spans:
        item = dict(span)
        if item.get("region") == "OUTPUT":
            info = label_tokens[item["text"]]
            item["token_ids"] = info["bare"]
            item["token_strings"] = info["bare_strings"]
            item["leading_space_token_ids"] = info["space"]
            item["leading_space_token_strings"] = info["space_strings"]
            item["token_start"] = None
            item["token_end"] = None
            item["token_exact"] = len(info["bare"]) == 1
            copied.append(item)
            continue
        if item.get("char_start") is None or user_at < 0:
            copied.append(item)
            continue
        start, end = tokens_for_char_span(offsets, item["char_start"] + user_at, item["char_end"] + user_at)
        item["token_start"] = start
        item["token_end"] = end
        if start is None:
            item["token_ids"] = []
            item["token_strings"] = []
            item["token_exact"] = False
        else:
            chunk = tokens[start:end]
            item["token_ids"] = [int(token["id"]) for token in chunk]
            item["token_strings"] = [piece_text(token["piece"]) for token in chunk]
            item["token_char_start"] = offsets[start][0]
            item["token_char_end"] = offsets[end - 1][1]
            item["token_exact"] = item["token_char_start"] == item["char_start"] + user_at and item["token_char_end"] == item["char_end"] + user_at
        copied.append(item)
    covered = sum(1 for item in copied if item.get("region") != "OUTPUT" and item.get("token_start") is not None)
    prompt_spans = sum(1 for item in copied if item.get("region") != "OUTPUT")
    return {
        "spans": copied,
        "prompt_tokens": len(tokens),
        "user_offset_in_chat": user_at,
        "span_token_coverage": covered,
        "span_count": prompt_spans,
        "offset_mapping_supported": True,
    }


def run_27b(spec: dict[str, Any], samples: list[dict[str, Any]]) -> None:
    server = LlamaServer(spec["path"])
    server.start()
    try:
        label_tokens = {}
        label_rows = []
        for label in ("TRUE", "FALSE", "UNKNOWN"):
            for prefix in ("", " ", "\n"):
                tokenized = post_json(
                    LLAMA_URL + "/tokenize",
                    {"content": f"{prefix}{label}", "add_special": False, "parse_special": False, "with_pieces": True},
                )
                ids = [int(token["id"]) for token in tokenized["tokens"]]
                strings = [piece_text(token["piece"]) for token in tokenized["tokens"]]
                label_rows.append(
                    {
                        "label": label,
                        "context": repr(prefix),
                        "text": f"{prefix}{label}",
                        "token_ids": ids,
                        "token_strings": strings,
                        "n_tokens": len(ids),
                        "single_token": len(ids) == 1,
                    }
                )
                if prefix == "":
                    label_tokens.setdefault(label, {})["bare"] = ids
                    label_tokens[label]["bare_strings"] = strings
                elif prefix == " ":
                    label_tokens.setdefault(label, {})["space"] = ids
                    label_tokens[label]["space_strings"] = strings
        (ROOT / "data" / "label_tokens_qwen38-27b.json").write_text(
            json.dumps(label_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        base_spans = {row["sample_id"]: row for row in read_jsonl(ROOT / "data" / "semantic_spans.jsonl") if row["model_id"] == "qwen35-4b"}
        aligned_rows = []
        for index, row in enumerate(samples, start=1):
            folder = sample_dir(spec["id"], row["sample_id"])
            folder.mkdir(parents=True, exist_ok=True)
            user = render_user(row)
            if not (folder / "prediction.json").is_file():
                started = time.perf_counter()
                payload = post_json(
                    LLAMA_URL + "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": user}],
                        "max_tokens": 8,
                        "temperature": 0,
                        "top_k": 1,
                        "top_p": 1,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                message = payload["choices"][0]["message"]
                raw = message.get("content") or ""
                parsed = parse_label(raw)
                usage = payload.get("usage") or {}
                prediction = {
                    "sample_id": row["sample_id"],
                    "family_id": row["family_id"],
                    "case_type": row["case_type"],
                    "gold_label": row["label"],
                    "model_id": spec["id"],
                    "raw_output": raw,
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "latency_seconds": time.perf_counter() - started,
                    "attention_source": "unavailable",
                    "generation_attention": "llama-server",
                    **parsed,
                }
                (folder / "prediction.json").write_text(json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8")
            if not (folder / "tokens.json").is_file():
                try:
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
                    source = base_spans[row["sample_id"]]
                    aligned = align_27b(user, chat, tokens, source["spans"], label_tokens)
                    record = {
                        "sample_id": row["sample_id"],
                        "family_id": row["family_id"],
                        "case_type": row["case_type"],
                        "model_id": spec["id"],
                        "spans": aligned["spans"],
                        "entity_links": source["entity_links"],
                        "prompt_tokens": aligned["prompt_tokens"],
                        "user_offset_in_chat": aligned["user_offset_in_chat"],
                        "offset_mapping_supported": aligned["offset_mapping_supported"],
                        "span_token_coverage": aligned["span_token_coverage"],
                        "span_count": aligned["span_count"],
                    }
                except Exception as exc:  # noqa: BLE001 — generation stays even if tokenization fails
                    record = {
                        "sample_id": row["sample_id"],
                        "family_id": row["family_id"],
                        "case_type": row["case_type"],
                        "model_id": spec["id"],
                        "error": f"{type(exc).__name__}: {exc}",
                        "prompt_tokens": None,
                        "user_offset_in_chat": -1,
                        "offset_mapping_supported": False,
                        "span_token_coverage": 0,
                        "span_count": 0,
                    }
                (folder / "tokens.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            if index == 1 or index % 10 == 0 or index == len(samples):
                print(f"{spec['id']} {index}/{len(samples)} {row['sample_id']}", flush=True)
        aligned_rows = [
            json.loads((sample_dir(spec["id"], row["sample_id"]) / "tokens.json").read_text(encoding="utf-8"))
            for row in samples
        ]
        (ROOT / "data" / "semantic_spans_qwen38-27b.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in aligned_rows),
            encoding="utf-8",
        )
        (ROOT / "data" / "tokenizer_alignment_qwen38-27b.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "sample_id": row["sample_id"],
                        "model_id": spec["id"],
                        "prompt_tokens": row["prompt_tokens"],
                        "offset_mapping_supported": row["offset_mapping_supported"],
                        "user_found_in_chat": row["user_offset_in_chat"] >= 0,
                        "span_token_coverage": row["span_token_coverage"],
                        "span_count": row["span_count"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for row in aligned_rows
            ),
            encoding="utf-8",
        )
    finally:
        server.stop()


def main(argv: list[str] | None = None) -> int:
    require_formal_run()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=("all", "qwen35-4b", "qwen35-9b", "qwen38-27b"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if not args.analyze_only:
        samples = load_samples(args.limit)
        spans = read_jsonl(ROOT / "data" / "semantic_spans.jsonl")
        specs = {
            "qwen35-4b": {"id": "qwen35-4b", "path": "/root/autodl-tmp/models/Qwen/Qwen3.5-4B"},
            "qwen35-9b": {"id": "qwen35-9b", "path": "/root/autodl-tmp/models/Qwen/Qwen3.5-9B"},
            "qwen38-27b": {
                "id": "qwen38-27b",
                "path": "/root/autodl-tmp/models/Qwen/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf",
            },
        }
        chosen = list(specs) if args.model == "all" else [args.model]
        for model_id in chosen:
            print(f"start {model_id}", flush=True)
            if model_id == "qwen38-27b":
                run_27b(specs[model_id], samples)
            else:
                hf_model(specs[model_id], samples, spans)
    if args.limit is None and args.model == "all":
        from analyze_run import write_report

        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Static model metadata. Weight loading is refused during preparation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


class PreparationOnlyError(RuntimeError):
    """Formal weight loading and generation are outside the preparation phase."""


def load_model_specs(path: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(payload["models"])


def read_hf_config(model_path: str) -> dict[str, Any]:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return {"config_present": False}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config") or {}
    return {
        "config_present": True,
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "text_model_type": text.get("model_type"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "hidden_size": text.get("hidden_size"),
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "layer_types": text.get("layer_types"),
        "full_attention_interval": text.get("full_attention_interval"),
        "rms_norm_eps": text.get("rms_norm_eps"),
        "hidden_act": text.get("hidden_act"),
        "vocab_size": text.get("vocab_size"),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "dtype": text.get("dtype"),
        "attn_implementation": text.get("attn_implementation"),
    }


def load_weights(*_args, **_kwargs):
    raise PreparationOnlyError(
        "Preparation phase refuses to load model weights. "
        "Start a formal run only after an explicit user instruction."
    )

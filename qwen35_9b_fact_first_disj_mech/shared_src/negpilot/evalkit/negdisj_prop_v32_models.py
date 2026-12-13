"""Shared model registry for propositional v3.2-prop experiments."""

from __future__ import annotations

import time
from typing import Any

from negpilot.evalkit.exp1_surfaces import MODELS as QWEN_MODELS
from negpilot.evalkit.negdisj_fact_first_8case_gemma_eval import LocalGemma
from negpilot.evalkit.negdisj_fact_first_8case_gemma_eval import MODELS as GEMMA_MODELS

MISTRAL_MODELS = (
    {
        "slug": "mistral7b",
        "display": "Mistral-7B",
        "backend": "transformers",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "model_path": "/root/autodl-tmp/models/Mistral/Mistral-7B-Instruct-v0.3",
        "model_revision": "local-mistral-7b-instruct-v0.3",
    },
)

MODELS = tuple(QWEN_MODELS) + tuple(GEMMA_MODELS) + tuple(MISTRAL_MODELS)
MODEL_COLORS = {
    "qwen35-4b": "#9ecae1",
    "qwen35-9b": "#4292c6",
    "qwen38-27b": "#084594",
    "gemma3-4b": "#a1d99b",
    "gemma3-12b": "#006d2c",
    "mistral7b": "#756bb1",
}
REPORT_HEADING = (
    "Qwen3.5-4B、Qwen3.5-9B、Qwen3.8-27B、Gemma3-4B、Gemma3-12B、Mistral-7B"
)
CAUSAL_LM_SLUGS = frozenset({"mistral7b"})


class LocalLlama:
    """Text-only greedy generation from a local instruct causal LM checkpoint."""

    def __init__(self, model_path: str, seed: int, max_new_tokens: int):
        self.model_path = model_path
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        generation = self.model.generation_config
        generation.do_sample = False
        generation.temperature = None
        generation.top_p = None
        generation.top_k = None
        generation.max_length = None

    def generate(self, prompt: str) -> dict[str, Any]:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        messages = [{"role": "user", "content": prompt}]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        encoded = {
            key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()
        }
        input_len = int(encoded["input_ids"].shape[-1])
        started = time.perf_counter()
        with torch.inference_mode():
            sequences = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        latency = time.perf_counter() - started
        new_ids = sequences[0, input_len:]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "raw_response": raw,
            "latency_seconds": latency,
            "input_tokens": input_len,
            "output_tokens": int(new_ids.shape[-1]),
        }

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            return


__all__ = [
    "CAUSAL_LM_SLUGS",
    "GEMMA_MODELS",
    "LocalGemma",
    "LocalLlama",
    "MISTRAL_MODELS",
    "MODELS",
    "MODEL_COLORS",
    "QWEN_MODELS",
    "REPORT_HEADING",
]

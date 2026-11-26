"""Local Transformers adapter for the cached Qwen3.5 checkpoints.

generate() receives do_sample=False and does not receive temperature or top_p.
The config still records temperature 0. One user message carries the only
task instruction. Thinking is disabled.
"""

from __future__ import annotations

from typing import Any

from negpilot.v2eval.prompt_builder import PROMPT_VERSION


class InferenceError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def decoding_record(model_config: dict[str, Any]) -> dict[str, Any]:
    if model_config.get("do_sample") is not False:
        raise ValueError("the main experiment requires do_sample false")
    if model_config.get("temperature") != 0:
        raise ValueError("the main experiment records temperature 0")
    if model_config.get("batch_size") != 1:
        raise ValueError("batch_size other than 1 is not supported and will not be ignored")
    if model_config.get("enable_thinking") is not False:
        raise ValueError("thinking must be disabled for the label-only output")
    return {
        "prompt_version": PROMPT_VERSION,
        "backend": model_config.get("backend", "transformers"),
        "do_sample": False,
        "temperature": 0,
        "temperature_passed_to_generate": False,
        "top_p": model_config.get("top_p"),
        "top_p_passed_to_generate": False,
        "max_new_tokens": int(model_config["max_new_tokens"]),
        "enable_thinking": False,
        "seed": int(model_config["seed"]),
        "dtype": model_config.get("dtype", "bfloat16"),
        "device": model_config.get("device", "cuda"),
        "trust_remote_code": bool(model_config.get("trust_remote_code", False)),
    }


def classify_exception(exc: Exception) -> InferenceError:
    if isinstance(exc, InferenceError):
        return exc
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "outofmemory" in name or "out of memory" in text:
        return InferenceError("out_of_memory", str(exc))
    if "timeout" in name or "timed out" in text:
        return InferenceError("timeout", str(exc))
    return InferenceError("backend", f"{type(exc).__name__}: {exc}")


class LocalQwen:
    """Text-only generation from a local Qwen3.5 directory."""

    def __init__(self, model_config: dict[str, Any]):
        self.config = model_config
        self.decoding = decoding_record(model_config)
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
            raise InferenceError("load_failed", f"Qwen3.5 needs torch>=2.6, found {torch.__version__}")
        try:
            torch.manual_seed(self.decoding["seed"])
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config["model_path"],
                trust_remote_code=self.decoding["trust_remote_code"],
            )
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.config["model_path"],
                dtype=torch.bfloat16,
                device_map=self.decoding["device"],
                trust_remote_code=self.decoding["trust_remote_code"],
                low_cpu_mem_usage=True,
            )
            self.model.eval()
        except Exception as exc:  # noqa: BLE001 — load failures must stay infrastructure errors
            raise classify_exception(exc) from exc

    def generate(self, prompt: str) -> dict[str, Any]:
        import time
        import torch

        if self.model is None or self.tokenizer is None:
            raise InferenceError("load_failed", "model is not loaded")
        messages = [{"role": "user", "content": prompt}]
        try:
            encoded = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            device = next(self.model.parameters()).device
            encoded = {key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()}
            input_len = int(encoded["input_ids"].shape[-1])
            started = time.perf_counter()
            with torch.inference_mode():
                sequences = self.model.generate(
                    **encoded,
                    max_new_tokens=self.decoding["max_new_tokens"],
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
        except Exception as exc:  # noqa: BLE001
            raise classify_exception(exc) from exc

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            return

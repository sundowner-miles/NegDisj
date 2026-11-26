"""Generation interface. The entry point refuses to call a model in this phase."""

from __future__ import annotations

from model_adapter import PreparationOnlyError


def generation_config() -> dict:
    return {
        "do_sample": False,
        "max_new_tokens": 8,
        "temperature_recorded": 0,
        "enable_thinking": False,
        "thinking_switch": "apply_chat_template(..., enable_thinking=False) and llama chat_template_kwargs",
        "prompt_version": "v3.0",
    }


def run_generation(*_args, **_kwargs):
    raise PreparationOnlyError("Formal generation is not part of the preparation phase.")

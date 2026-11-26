"""v3.0 user message. Gold fields are refused."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = ROOT / "src/negpilot/v2eval/prompts/logical_reasoning_v3.txt"
PROMPT_VERSION = "v3.0"
_FORBIDDEN = ("gold_label", "proof_trace", "case_type", "negation_critical", "solver_verified", "family_id")


def template_text() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def render_user(record: dict[str, Any]) -> str:
    statements = record["knowledge_base"]
    if not isinstance(statements, list) or not statements:
        raise ValueError(f"{record.get('sample_id')} has no knowledge base")
    knowledge_base = "\n".join(f"{index}. {text}" for index, text in enumerate(statements, start=1))
    rendered = template_text().format(
        domain=", ".join(record["domain"]),
        knowledge_base=knowledge_base,
        query=str(record["query"]).strip(),
    )
    sample_id = str(record.get("sample_id", "")).lower()
    lowered = rendered.lower()
    if sample_id and sample_id in lowered:
        raise ValueError(f"{record['sample_id']} leaked into the prompt")
    leaked = [word for word in _FORBIDDEN if word in lowered]
    if leaked:
        raise ValueError(f"{record.get('sample_id')} prompt contains {leaked}")
    if rendered.count("Output exactly one of:") != 1:
        raise ValueError("prompt lost its output instruction")
    return rendered

"""One task prompt for experiments 2 and 4.

The rendered text uses the public domain, knowledge base, and query.
Sample ids and gold fields are refused.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from negpilot.schema import PUBLIC_FIELDS

PROMPT_VERSION = "v2-unified-2"
_TEMPLATE_PATH = Path(__file__).with_name("prompts") / "logical_reasoning.txt"
_LEAK_WORDS = (
    "negation_critical",
    "proof_trace",
    "proof_depth",
    "gold_label",
    "distractor",
    "criticality",
    "ablation",
)


def template_text() -> str:
    return _TEMPLATE_PATH.read_text(encoding="utf-8")


def template_sha256() -> str:
    return hashlib.sha256(template_text().encode("utf-8")).hexdigest()


def _knowledge_base(statements: list[str]) -> str:
    return "\n".join(f"{index}. {text}" for index, text in enumerate(statements, start=1))


def render_prompt(record: dict[str, Any]) -> str:
    extra = sorted(set(record) - set(PUBLIC_FIELDS))
    missing = sorted(set(PUBLIC_FIELDS) - set(record))
    if extra or missing:
        raise ValueError(f"prompt input is not a public record: extra={extra} missing={missing}")
    domain = record.get("domain")
    statements = record.get("knowledge_base")
    query = record.get("query")
    if not isinstance(domain, list) or not domain or not all(isinstance(item, str) for item in domain):
        raise ValueError(f"{record.get('sample_id')} has no domain list")
    if not isinstance(statements, list) or not statements or not all(isinstance(item, str) for item in statements):
        raise ValueError(f"{record.get('sample_id')} has no knowledge-base statements")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"{record.get('sample_id')} has no query")
    rendered = template_text().format(
        domain=", ".join(domain),
        knowledge_base=_knowledge_base(statements),
        query=query.strip(),
    )
    sample_id = str(record["sample_id"])
    lowered = rendered.lower()
    if sample_id.lower() in lowered:
        raise ValueError(f"{sample_id} was copied into the model prompt")
    leaked = [word for word in _LEAK_WORDS if word in lowered]
    if leaked:
        raise ValueError(f"{sample_id} prompt contains {leaked}")
    if rendered.count("Output exactly one of:") != 1:
        raise ValueError(f"{sample_id} prompt does not contain one task instruction")
    return rendered

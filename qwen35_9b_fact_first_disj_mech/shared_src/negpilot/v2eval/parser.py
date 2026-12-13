"""Label parser for the v2 evaluation.

An exact label is the whole reply, ignoring surrounding space and case.
A longer reply uses the last TRUE, FALSE, or UNKNOWN that is not preceded
by NOT. Words inside the explanation count, so the final conclusion is the
last unnegated label. A reply with no such label is invalid_format. This
module does not map invalid output onto FALSE or UNKNOWN, and it does not
treat NOT TRUE as TRUE.
"""

from __future__ import annotations

import re

LABELS = ("TRUE", "FALSE", "UNKNOWN")
_LABEL_WORD = re.compile(r"\b(TRUE|FALSE|UNKNOWN)\b", re.IGNORECASE)
_NEGATED_LABEL = re.compile(r"\bNOT\s+(TRUE|FALSE|UNKNOWN)\b", re.IGNORECASE)
_THINK = re.compile(r"^<think>\s*.*?\s*</think>\s*(.*)\Z", re.IGNORECASE | re.DOTALL)


def parse_model_output(raw: str | None) -> dict[str, str | None]:
    if raw is None or not str(raw).strip():
        return {"parsed_label": None, "format_status": "invalid_format"}
    text = str(raw).strip()
    if text.upper() in LABELS:
        return {"parsed_label": text.upper(), "format_status": "exact"}
    think = _THINK.match(text)
    body = think.group(1).strip() if think else text
    if body.upper() in LABELS:
        return {"parsed_label": body.upper(), "format_status": "non_strict"}
    negated = {match.span(1) for match in _NEGATED_LABEL.finditer(body)}
    usable = [match for match in _LABEL_WORD.finditer(body) if match.span() not in negated]
    if not usable:
        return {"parsed_label": None, "format_status": "invalid_format"}
    return {"parsed_label": usable[-1].group(1).upper(), "format_status": "non_strict"}

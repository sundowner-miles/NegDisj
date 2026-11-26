"""Character spans for Fact, Rule, and Query. Repeated individuals stay separate."""

from __future__ import annotations

from typing import Any

from prompt_builder import render_user


def _span(
    span_id: str,
    region: str,
    role: str,
    statement_id: str,
    ast_path: str,
    text: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    return {
        "span_id": span_id,
        "region": region,
        "semantic_role": role,
        "statement_id": statement_id,
        "ast_path": ast_path,
        "text": text,
        "char_start": start,
        "char_end": end,
        "token_ids": [],
        "token_strings": [],
        "token_start": None,
        "token_end": None,
    }


def _literal_parts(statement: str, node: dict[str, Any], path: str) -> list[tuple[str, str, str]]:
    """Return (role, ast_path, surface) pieces in order for one literal."""
    if node["op"] == "atom":
        pred = node["pred"]
        individual = node["args"][0]
        expected = f"{pred}({individual})"
        if statement != expected:
            raise ValueError(f"atom text {statement!r} != {expected!r}")
        pred_path = f"{path}.pred" if path else "pred"
        arg_path = f"{path}.args.0" if path else "args.0"
        return [("predicate", pred_path, pred), ("individual", arg_path, individual)]
    if node["op"] == "not" and node["formula"]["op"] == "atom":
        inner = _literal_parts(statement[1:], node["formula"], f"{path}.formula" if path else "formula")
        if not statement.startswith("¬"):
            raise ValueError(f"negated literal missing cue: {statement!r}")
        return [("negation", path or "not", "¬"), *inner]
    raise ValueError(f"not a literal: {node.get('op')}")


def _place(parts: list[tuple[str, str, str]], statement: str, base: int, prefix: str, statement_id: str, region: str) -> list[dict[str, Any]]:
    cursor = 0
    spans = []
    for role, path, surface in parts:
        at = statement.index(surface, cursor)
        start = base + at
        spans.append(_span(f"{prefix}_{role}" if prefix else role, region, role, statement_id, path, surface, start, start + len(surface)))
        cursor = at + len(surface)
    return spans


def locate_line(prompt: str, line: str) -> int:
    token = f"\n{line}\n"
    at = prompt.find(token)
    if at < 0:
        raise ValueError(f"line not found: {line}")
    return at + 1 + len(line) - len(line.split(". ", 1)[1]) if ". " in line else at + 1


def statement_offset(prompt: str, numbered_line: str) -> int:
    marker = f"\n{numbered_line}"
    at = prompt.find(marker)
    if at < 0:
        raise ValueError(f"statement not found: {numbered_line}")
    return at + 1 + len(numbered_line) - len(numbered_line.split(". ", 1)[1])


def query_offset(prompt: str, query: str) -> int:
    marker = f"\nQuery:\n{query}"
    at = prompt.find(marker)
    if at < 0:
        raise ValueError("query line not found")
    return at + len("\nQuery:\n")


def extract_spans(row: dict[str, Any]) -> dict[str, Any]:
    prompt = render_user(row)
    fact_text, rule_text = row["knowledge_base"]
    fact_node, rule_node = row["knowledge_base_ast"]
    query_text = row["query"]
    fact_at = statement_offset(prompt, f"1. {fact_text}")
    rule_at = statement_offset(prompt, f"2. {rule_text}")
    query_at = query_offset(prompt, query_text)
    fact_path = "not" if fact_node["op"] == "not" else ""
    fact_parts = _literal_parts(fact_text, fact_node, fact_path)
    spans = _place(fact_parts, fact_text, fact_at, "fact", "kb-0", "FACT")
    if rule_node["op"] != "or":
        raise ValueError("rule is not a disjunction")
    left = rule_node["left"]
    right = rule_node["right"]
    left_text = _surface_literal(left)
    right_text = _surface_literal(right)
    if rule_text != f"{left_text} ∨ {right_text}":
        raise ValueError(f"rule surface drifted: {rule_text}")
    spans.extend(_place(_literal_parts(left_text, left, "left.not" if left["op"] == "not" else "left"), left_text, rule_at, "rule_left", "kb-1", "RULE"))
    op_at = rule_text.index(" ∨ ")
    op_abs = rule_at + op_at + 1
    spans.append(_span("rule_operator", "RULE", "operator", "kb-1", "or", "∨", op_abs, op_abs + 1))
    right_at = rule_at + rule_text.index(right_text, op_at)
    right_path = "right.not" if right["op"] == "not" else "right"
    spans.extend(_place(_literal_parts(right_text, right, right_path), right_text, right_at, "rule_right", "kb-1", "RULE"))
    query_path = "not" if row["query_ast"]["op"] == "not" else ""
    spans.extend(
        _place(
            _literal_parts(query_text, row["query_ast"], query_path),
            query_text,
            query_at,
            "query",
            "query",
            "QUERY",
        )
    )
    for item in spans:
        if prompt[item["char_start"]:item["char_end"]] != item["text"]:
            raise ValueError(f"{item['span_id']} offset does not match {item['text']!r}")
    links = _links(spans)
    return {"prompt": prompt, "spans": spans, "entity_links": links}


def _surface_literal(node: dict[str, Any]) -> str:
    if node["op"] == "atom":
        return f"{node['pred']}({node['args'][0]})"
    if node["op"] == "not":
        return "¬" + _surface_literal(node["formula"])
    raise ValueError(node["op"])


def _links(spans: list[dict[str, Any]]) -> list[dict[str, str]]:
    by_id = {item["span_id"]: item for item in spans}
    links = []
    pairs = (
        ("fact_individual", "rule_left_individual"),
        ("rule_right_individual", "query_individual"),
    )
    for source, target in pairs:
        if source not in by_id or target not in by_id:
            continue
        if by_id[source]["text"] != by_id[target]["text"]:
            continue
        links.append({"source": source, "target": target, "entity_id": by_id[source]["text"]})
    return links

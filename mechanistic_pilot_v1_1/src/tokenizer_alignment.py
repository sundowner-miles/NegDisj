"""Per-model tokenization of the v3 chat prompt. Does not load weights."""

from __future__ import annotations

from typing import Any

LABELS = ("TRUE", "FALSE", "UNKNOWN")
LABEL_CONTEXTS = ("", " ", "\n")


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)


def user_offset_in_chat(chat: str, user_text: str) -> int:
    """The Qwen template drops the prompt's final newline before <|im_end|>."""
    exact = chat.find(user_text)
    if exact >= 0:
        return exact
    stripped = user_text.rstrip("\n")
    if stripped and stripped != user_text:
        return chat.find(stripped)
    return -1


def render_chat(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_with_offsets(tokenizer, text: str) -> dict[str, Any]:
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
        supported = True
    except (TypeError, ValueError):
        encoded = tokenizer(text, add_special_tokens=False)
        offsets = None
        supported = False
    ids = list(encoded["input_ids"])
    strings = tokenizer.convert_ids_to_tokens(ids)
    return {"input_ids": ids, "tokens": strings, "offsets": offsets, "offset_mapping_supported": supported}


def tokens_for_char_span(offsets: list[tuple[int, int]] | None, start: int, end: int) -> tuple[int | None, int | None]:
    if offsets is None:
        return None, None
    indexes = [index for index, (left, right) in enumerate(offsets) if right > left and left < end and right > start]
    if not indexes:
        return None, None
    return indexes[0], indexes[-1] + 1


def label_tokenization(tokenizer) -> list[dict[str, Any]]:
    rows = []
    for label in LABELS:
        for prefix in LABEL_CONTEXTS:
            text = f"{prefix}{label}"
            ids = tokenizer.encode(text, add_special_tokens=False)
            rows.append(
                {
                    "label": label,
                    "context": repr(prefix),
                    "text": text,
                    "token_ids": ids,
                    "token_strings": tokenizer.convert_ids_to_tokens(ids),
                    "n_tokens": len(ids),
                    "single_token": len(ids) == 1,
                }
            )
    return rows


def add_output_candidates(span_record: dict[str, Any], label_rows: list[dict[str, Any]]) -> None:
    """Answer labels are candidates at generation time. They are not prompt spans."""
    by_text = {row["text"]: row for row in label_rows}
    for label in LABELS:
        bare = by_text[label]
        spaced = by_text[f" {label}"]
        span_record["spans"].append(
            {
                "span_id": f"label_{label.lower()}",
                "region": "OUTPUT",
                "semantic_role": "answer_label",
                "statement_id": "output",
                "ast_path": "",
                "text": label,
                "char_start": None,
                "char_end": None,
                "token_ids": bare["token_ids"],
                "token_strings": bare["token_strings"],
                "token_start": None,
                "token_end": None,
                "token_exact": bare["single_token"],
                "leading_space_token_ids": spaced["token_ids"],
                "leading_space_token_strings": spaced["token_strings"],
                "newline_prefixed_n_tokens": by_text[f"\n{label}"]["n_tokens"],
            }
        )


def attach_tokens(span_record: dict[str, Any], encoded: dict[str, Any], user_offset: int) -> None:
    offsets = encoded["offsets"]
    ids = encoded["input_ids"]
    strings = encoded["tokens"]
    for span in span_record["spans"]:
        if span["char_start"] is None:
            continue
        start, end = tokens_for_char_span(
            offsets,
            span["char_start"] + user_offset,
            span["char_end"] + user_offset,
        )
        span["token_start"] = start
        span["token_end"] = end
        if start is None or end is None or offsets is None:
            span["token_ids"] = []
            span["token_strings"] = []
            span["token_char_start"] = None
            span["token_char_end"] = None
            span["token_exact"] = False
        else:
            span["token_ids"] = ids[start:end]
            span["token_strings"] = strings[start:end]
            span["token_char_start"] = offsets[start][0]
            span["token_char_end"] = offsets[end - 1][1]
            span["token_exact"] = (
                span["token_char_start"] == span["char_start"] + user_offset
                and span["token_char_end"] == span["char_end"] + user_offset
            )

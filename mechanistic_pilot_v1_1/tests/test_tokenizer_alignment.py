"""Offset helper, plus the alignment file produced without loading weights."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logit_lens import sequence_note
from tokenizer_alignment import tokens_for_char_span


def test_character_overlap_selects_the_covering_tokens():
    offsets = [(0, 1), (1, 2), (2, 5)]
    assert tokens_for_char_span(offsets, 1, 5) == (1, 3)
    assert tokens_for_char_span(None, 0, 1) == (None, None)


def test_saved_alignment_covers_every_span_without_assuming_clean_tokens():
    rows = [
        json.loads(line)
        for line in (ROOT / "data/semantic_spans.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 200
    assert {row["model_id"] for row in rows} == {"qwen35-4b", "qwen35-9b"}
    prompt_spans = [span for row in rows for span in row["spans"] if span["region"] != "OUTPUT"]
    assert prompt_spans
    assert all(span["token_start"] is not None for span in prompt_spans)
    assert any(span["region"] == "OUTPUT" and span["text"] == "UNKNOWN" for row in rows for span in row["spans"])
    negation = next(
        span
        for row in rows
        if row["case_type"] == "B"
        for span in row["spans"]
        if span["span_id"] == "fact_negation"
    )
    assert negation["token_exact"] is False
    labels = json.loads((ROOT / "data/label_tokens_qwen35-4b.json").read_text(encoding="utf-8"))
    newline = next(item for item in labels if item["label"] == "TRUE" and item["text"] == "\nTRUE")
    assert newline["n_tokens"] == 2
    assert "more than one token" in sequence_note([newline["n_tokens"]])

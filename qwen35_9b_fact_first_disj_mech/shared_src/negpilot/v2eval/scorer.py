"""Offline scoring. This module is the first place gold labels are joined."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GOLD_FIELDS = (
    "pair_id",
    "set_id",
    "query_polarity",
    "proof_depth",
    "negation_critical",
    "stratum",
    "template_family",
    "inference_type",
    "relevant_premise_count",
    "irrelevant_premise_count",
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_predictions(predictions: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gold_by_id = {row["sample_id"]: row for row in gold_rows}
    if len(gold_by_id) != len(gold_rows):
        raise ValueError("gold sample_id values are not unique")
    scored = []
    for prediction in predictions:
        if prediction.get("gold_label") not in (None,):
            raise ValueError(f"{prediction.get('sample_id')} raw prediction already contains a gold label")
        gold = gold_by_id.get(prediction["sample_id"])
        if gold is None:
            raise ValueError(f"{prediction.get('sample_id')} is missing from gold")
        row = dict(prediction)
        row["gold_label"] = gold["label"]
        for field in GOLD_FIELDS:
            if field in gold:
                row[field] = gold[field]
        if row.get("run_status") == "SUCCESS" and row.get("format_status") != "invalid_format":
            row["is_correct"] = row.get("parsed_label") == gold["label"]
        elif row.get("run_status") == "SUCCESS":
            row["is_correct"] = False
        else:
            row["is_correct"] = None
        scored.append(row)
    return scored


def score_run(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    predictions = _jsonl(run_dir / "predictions.jsonl")
    gold_rows = _jsonl(Path(manifest["gold_path"]))
    scored = score_predictions(predictions, gold_rows)
    destination = run_dir / "scored.jsonl"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite scored predictions: {destination}")
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored), encoding="utf-8")
    manifest["scoring"] = {
        "gold_sha256": manifest.get("gold_sha256"),
        "scored_rows": len(scored),
        "correct": sum(1 for row in scored if row["is_correct"] is True),
        "failed": sum(1 for row in scored if row["run_status"] == "RUN_FAILED"),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination

"""Run public samples and append raw predictions.

Gold files are not opened here. A prediction that already contains a gold
label is refused. Existing prediction lines are appended to, not rewritten.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from negpilot.v2eval.model_adapter import InferenceError, classify_exception
from negpilot.v2eval.parser import parse_model_output
from negpilot.v2eval.prompt_builder import PROMPT_VERSION, render_prompt, template_sha256

Generator = Callable[[str], dict[str, Any]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def smoke_ids(experiment: str, sample_ids: list[str]) -> list[str]:
    if experiment == "exp2":
        stems = [
            f"v2b-{label}-{polarity}-{depth}-00"
            for label in ("true", "false")
            for polarity in ("positive", "negative")
            for depth in ("d1", "d3")
        ]
        return [sample_id for sample_id in sample_ids if any(sample_id.startswith(stem + "-") for stem in stems)]
    if experiment == "exp4":
        stems = [
            "v2e-true-positive-00",
            "v2e-false-positive-00",
            "v2e-true-negative-00",
            "v2e-false-negative-00",
            "v2e-true-positive-01",
            "v2e-false-negative-01",
        ]
        return [sample_id for sample_id in sample_ids if any(sample_id.startswith(stem + "-d") for stem in stems)]
    raise ValueError(f"unknown experiment {experiment}")


def select_ids(
    experiment: str,
    sample_ids: list[str],
    *,
    mode: str,
    only_ids: list[str] | None = None,
    pair_id: str | None = None,
    set_id: str | None = None,
) -> list[str]:
    chosen = list(sample_ids)
    if mode == "smoke":
        allowed = set(smoke_ids(experiment, chosen))
        chosen = [sample_id for sample_id in chosen if sample_id in allowed]
    elif mode != "full":
        raise ValueError(f"unknown mode {mode}")
    if only_ids:
        allowed = set(only_ids)
        chosen = [sample_id for sample_id in chosen if sample_id in allowed]
    if pair_id:
        chosen = [sample_id for sample_id in chosen if sample_id == pair_id or sample_id.startswith(pair_id + "-")]
    if set_id:
        chosen = [sample_id for sample_id in chosen if sample_id.startswith(set_id + "-")]
    return chosen


def _prediction(
    *,
    run_id: str,
    experiment_id: str,
    sample_id: str,
    model_id: str,
    model_revision: str,
    config_hash: str,
    prompt: str,
    raw_response: str | None,
    parsed_label: str | None,
    format_status: str,
    latency_seconds: float | None,
    input_tokens: int | None,
    output_tokens: int | None,
    retry_count: int,
    retry_history: list[dict[str, str]],
    run_status: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "sample_id": sample_id,
        "pair_id": None,
        "triplet_id": None,
        "model_id": model_id,
        "model_revision": model_revision,
        "prompt_version": PROMPT_VERSION,
        "config_hash": config_hash,
        "input_hash": _sha256_text(prompt),
        "raw_response": raw_response,
        "parsed_label": parsed_label,
        "format_status": format_status,
        "gold_label": None,
        "is_correct": None,
        "latency_seconds": latency_seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "retry_count": retry_count,
        "retry_history": retry_history,
        "run_status": run_status,
        "timestamp": _now(),
    }


def generate_one(
    generator: Generator,
    prompt: str,
    *,
    retry_limit: int,
    timeout_seconds: float | None,
    context: dict[str, Any],
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    attempts = retry_limit + 1
    for attempt in range(attempts):
        try:
            result = generator(prompt)
            latency = result.get("latency_seconds")
            if timeout_seconds is not None and latency is not None and latency > timeout_seconds:
                raise InferenceError("timeout", f"generation took {latency:.3f}s")
            parsed = parse_model_output(result.get("raw_response"))
            return _prediction(
                **context,
                prompt=prompt,
                raw_response=result.get("raw_response"),
                parsed_label=parsed["parsed_label"],
                format_status=parsed["format_status"],
                latency_seconds=latency,
                input_tokens=result.get("input_tokens"),
                output_tokens=result.get("output_tokens"),
                retry_count=attempt,
                retry_history=history,
                run_status="SUCCESS",
            )
        except Exception as exc:  # noqa: BLE001 — infrastructure failures stay out of the accuracy count
            failure = classify_exception(exc)
            history.append({"attempt": str(attempt), "kind": failure.kind, "message": str(failure)})
            if attempt == attempts - 1:
                return _prediction(
                    **context,
                    prompt=prompt,
                    raw_response=None,
                    parsed_label=None,
                    format_status="not_generated",
                    latency_seconds=None,
                    input_tokens=None,
                    output_tokens=None,
                    retry_count=attempt,
                    retry_history=history,
                    run_status="RUN_FAILED",
                )
    raise RuntimeError("retry loop ended without a row")


def environment_snapshot() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for module_name in ("torch", "transformers"):
        try:
            module = __import__(module_name)
            versions[module_name] = str(module.__version__)
        except Exception as exc:  # noqa: BLE001
            versions[module_name] = f"unavailable: {exc}"
    return versions


def run_public(
    public_rows: list[dict[str, Any]],
    sample_ids: list[str],
    generator: Generator,
    output_dir: Path,
    *,
    run_id: str,
    experiment_id: str,
    model_id: str,
    model_revision: str,
    config_hash: str,
    decoding: dict[str, Any],
    retry_limit: int,
    timeout_seconds: float | None,
    resume: bool,
    gold_path: str | None = None,
    public_sha256: str | None = None,
    gold_sha256: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    if prediction_path.exists() and not resume:
        raise FileExistsError(f"refusing to overwrite predictions: {prediction_path}")
    existing = _read_jsonl(prediction_path)
    done = {row["sample_id"] for row in existing}
    by_id = {row["sample_id"]: row for row in public_rows}
    missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
    if missing:
        raise ValueError(f"sample ids missing from public file: {missing}")
    manifest = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "model_revision": model_revision,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": template_sha256(),
        "config_hash": config_hash,
        "decoding": decoding,
        "public_sha256": public_sha256,
        "gold_path": gold_path,
        "gold_sha256": gold_sha256,
        "gold_used_for": "offline scoring only; not read by the generator",
        "environment": environment_snapshot(),
        "retry_limit": retry_limit,
        "timeout_seconds": timeout_seconds,
        "timeout_note": "A returned call slower than timeout_seconds is retried. A hung GPU call is not interrupted.",
        "sample_count": len(sample_ids),
        "resume": resume,
        "started_at": _now(),
        "run_status": "running",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    context = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "model_revision": model_revision,
        "config_hash": config_hash,
    }
    total = len(sample_ids)
    for index, sample_id in enumerate(sample_ids, start=1):
        if sample_id in done:
            continue
        prompt = render_prompt(by_id[sample_id])
        row = generate_one(
            generator,
            prompt,
            retry_limit=retry_limit,
            timeout_seconds=timeout_seconds,
            context={**context, "sample_id": sample_id},
        )
        if row.get("gold_label") is not None or row.get("is_correct") is not None:
            raise RuntimeError("raw prediction gained a score field")
        _append_jsonl(prediction_path, row)
        if index % 25 == 0 or index == total:
            print(f"{run_id} {index}/{total} {row['run_status']}", flush=True)
    written = _read_jsonl(prediction_path)
    manifest["ended_at"] = _now()
    manifest["completed_sample_ids"] = [row["sample_id"] for row in written]
    manifest["pending_sample_ids"] = [sample_id for sample_id in sample_ids if sample_id not in set(manifest["completed_sample_ids"])]
    manifest["success_count"] = sum(1 for row in written if row["run_status"] == "SUCCESS")
    manifest["failure_count"] = sum(1 for row in written if row["run_status"] == "RUN_FAILED")
    manifest["retry_count"] = sum(int(row["retry_count"]) for row in written)
    manifest["run_status"] = "completed" if not manifest["pending_sample_ids"] else "incomplete"
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest

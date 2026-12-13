"""CLI for the v2 evaluation framework.

Examples:
  python -m negpilot.v2eval preflight
  python -m negpilot.v2eval run --experiment exp2 --model qwen4b --mode smoke
  python -m negpilot.v2eval score --run-dir pilot_runs/v2/<run_id>
  python -m negpilot.v2eval report --run-dir pilot_runs/v2/<run_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from negpilot.evalkit.io import read_jsonl
from negpilot.v2eval.model_adapter import LocalQwen, decoding_record
from negpilot.v2eval.preflight import preflight
from negpilot.v2eval.reporting import (
    analyze_scored,
    render_combined,
    render_exp2,
    render_exp4,
    write_exp2_charts,
    write_exp4_charts,
    write_metrics_csv,
    write_model_comparison_chart,
)
from negpilot.v2eval.runner import run_public, select_ids
from negpilot.v2eval.scorer import score_run
from negpilot.v2eval.statistics import compare_models


def repo_root() -> Path:
    here = Path.cwd()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "v2_model_eval.yaml").is_file():
            return candidate
    raise FileNotFoundError("configs/v2_model_eval.yaml was not found from the current directory")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _models(root: Path, requested: str) -> list[dict[str, Any]]:
    catalog = _load(root / "configs" / "v2_model_eval.yaml")["models"]
    if requested == "all":
        return list(catalog.values())
    if requested not in catalog:
        raise SystemExit(f"unknown model {requested}; choices are {sorted(catalog)} and all")
    return [catalog[requested]]


def _experiment(root: Path, name: str) -> dict[str, Any]:
    filename = {"exp2": "v2_exp2.yaml", "exp4": "v2_exp4.yaml"}[name]
    return _load(root / "configs" / filename)


def command_preflight(root: Path) -> int:
    try:
        report = preflight(root)
    except Exception as exc:  # noqa: BLE001
        print(exc, file=sys.stderr)
        return 1
    destination = root / "reports" / "combined" / "preflight_status.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"preflight pass -> {destination}")
    return 0


def command_run(root: Path, args: argparse.Namespace) -> int:
    experiments = ["exp2", "exp4"] if args.experiment == "all" else [args.experiment]
    try:
        preflight(root, tuple(experiments))
    except Exception as exc:  # noqa: BLE001
        print(exc, file=sys.stderr)
        return 1
    for experiment_id in experiments:
        experiment = _experiment(root, experiment_id)
        public_path = root / experiment["public_path"]
        public_rows = read_jsonl(public_path)
        sample_ids = select_ids(
            experiment_id,
            [row["sample_id"] for row in public_rows],
            mode=args.mode,
            only_ids=args.sample_id,
            pair_id=args.pair_id,
            set_id=args.set_id,
        )
        if not sample_ids:
            print(f"{experiment_id}: no samples selected", file=sys.stderr)
            return 1
        for model in _models(root, args.model):
            decoding = decoding_record(model)
            run_id = args.run_id or f"{experiment_id}-{model['alias']}-{args.mode}"
            output_dir = root / "pilot_runs" / "v2" / run_id
            adapter = LocalQwen(model)
            try:
                adapter.load()
                manifest = run_public(
                    public_rows,
                    sample_ids,
                    adapter.generate,
                    output_dir,
                    run_id=run_id,
                    experiment_id=experiment_id,
                    model_id=model["model_id"],
                    model_revision=model["model_revision"],
                    config_hash=_config_hash({"model": model, "decoding": decoding, "experiment": experiment_id, "mode": args.mode}),
                    decoding=decoding,
                    retry_limit=int(model["retry_limit"]),
                    timeout_seconds=float(model["timeout_seconds"]),
                    resume=args.resume,
                    gold_path=str(root / experiment["gold_path"]),
                    public_sha256=_sha256_file(public_path),
                    gold_sha256=_sha256_file(root / experiment["gold_path"]),
                )
            finally:
                adapter.close()
            print(
                f"{run_id} status={manifest['run_status']} success={manifest['success_count']} "
                f"failed={manifest['failure_count']} -> {output_dir}"
            )
    return 0


def command_score(root: Path, run_dir: Path) -> int:
    path = run_dir if run_dir.is_absolute() else root / run_dir
    destination = score_run(path)
    print(destination)
    return 0


def command_report(root: Path, run_dir: Path) -> int:
    path = run_dir if run_dir.is_absolute() else root / run_dir
    scored_path = path / "scored.jsonl"
    if not scored_path.is_file():
        print(f"missing scored file: {scored_path}", file=sys.stderr)
        return 1
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    rows = read_jsonl(scored_path)
    experiment = manifest["experiment_id"]
    analysis = analyze_scored(experiment, rows)
    report_dir = root / "reports" / "v2" / path.name
    report_dir.mkdir(parents=True, exist_ok=True)
    model_name = manifest["model_id"]
    if experiment == "exp2":
        text = render_exp2(model_name, analysis)
        write_exp2_charts(report_dir, model_name, analysis)
    else:
        text = render_exp4(model_name, analysis)
        write_exp4_charts(report_dir, model_name, analysis)
    (report_dir / f"{experiment}_report.md").write_text(text, encoding="utf-8")
    write_metrics_csv(report_dir / "coverage.csv", [analysis["coverage"]])
    (report_dir / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report_dir)
    return 0


def command_compare(root: Path, left: Path, right: Path) -> int:
    left_dir = left if left.is_absolute() else root / left
    right_dir = right if right.is_absolute() else root / right
    left_rows = read_jsonl(left_dir / "scored.jsonl")
    right_rows = read_jsonl(right_dir / "scored.jsonl")
    result = compare_models(left_rows, right_rows)
    left_manifest = json.loads((left_dir / "run_manifest.json").read_text(encoding="utf-8"))
    right_manifest = json.loads((right_dir / "run_manifest.json").read_text(encoding="utf-8"))
    experiment = left_manifest["experiment_id"]
    destination = root / "reports" / "combined" / f"{experiment}_{left_dir.name}_vs_{right_dir.name}.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = render_combined(
        {},
        {},
        [{
            "experiment": experiment,
            "left": left_manifest["model_id"],
            "right": right_manifest["model_id"],
            "result": result,
        }],
    )
    destination.write_text(body, encoding="utf-8")
    write_model_comparison_chart(
        destination.with_suffix(".png"),
        f"{experiment} {left_manifest['model_id']} vs {right_manifest['model_id']} (n={result['n']})",
        left_manifest["model_id"],
        right_manifest["model_id"],
        ["accuracy"],
        [result["left_accuracy"] or 0],
        [result["right_accuracy"] or 0],
    )
    print(destination)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="negpilot.v2eval")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    run = sub.add_parser("run")
    run.add_argument("--experiment", required=True, choices=("exp2", "exp4", "all"))
    run.add_argument("--model", required=True)
    run.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    run.add_argument("--sample-id", action="append")
    run.add_argument("--pair-id")
    run.add_argument("--set-id")
    run.add_argument("--run-id")
    run.add_argument("--resume", action="store_true")
    score = sub.add_parser("score")
    score.add_argument("--run-dir", type=Path, required=True)
    report = sub.add_parser("report")
    report.add_argument("--run-dir", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    args = parser.parse_args(argv)
    root = repo_root()
    if args.command == "preflight":
        return command_preflight(root)
    if args.command == "run":
        return command_run(root, args)
    if args.command == "score":
        return command_score(root, args.run_dir)
    if args.command == "report":
        return command_report(root, args.run_dir)
    if args.command == "compare":
        return command_compare(root, args.left, args.right)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

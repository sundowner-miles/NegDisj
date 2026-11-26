"""CLI for the negated-disjunction A–D generator."""

from __future__ import annotations

import argparse
from pathlib import Path

from negpilot.negdisj.export import (
    global_audit,
    render_report,
    rows_for,
    summarize,
    write_jsonl,
    write_summary,
)
from negpilot.negdisj.generator import generate_families


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="generate_negdisj.py")
    parser.add_argument("--families", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--output-dir", type=Path, default=Path("data/negdisj"))
    args = parser.parse_args(argv)
    generation = generate_families(args.families, args.seed)
    symbol_rows = rows_for(generation, "symbol", args.seed)
    formal_rows = rows_for(generation, "formal", args.seed)
    global_audit(symbol_rows, formal_rows, args.families)
    symbol_summary = summarize(symbol_rows, generation, "symbol")
    formal_summary = summarize(formal_rows, generation, "formal")
    output_dir = args.output_dir
    stem = f"families{args.families}"
    write_jsonl(output_dir / f"symbol_{stem}.jsonl", symbol_rows)
    write_jsonl(output_dir / f"formal_{stem}.jsonl", formal_rows)
    write_summary(output_dir / f"symbol_{stem}.summary.json", symbol_summary)
    write_summary(output_dir / f"formal_{stem}.summary.json", formal_summary)
    report = render_report(symbol_summary, formal_summary)
    (output_dir / "generation_audit.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

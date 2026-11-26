"""Score the rule-first negdisj control. Does not touch the original v3 runs."""

from __future__ import annotations

from pathlib import Path

from negpilot.evalkit import negdisj_eval as base

ROOT = Path(__file__).resolve().parents[3]
base.DATA = {
    "symbol": ROOT / "data/negdisj/rule_first/symbol_families300.jsonl",
    "formal": ROOT / "data/negdisj/rule_first/formal_families300.jsonl",
}
base.OUTPUT_ROOT = ROOT / "pilot_runs/negdisj-rule-first-v3"
base.REPORT_DIR = ROOT / "reports/negdisj_rule_first"
base.DATASET_NAME = "negdisj-abcd-v1-rule-first"
base.DATASET_BLURB = (
    "数据是 `negdisj-abcd-v1-rule-first`：同一 300 个 A–D 家族，知识库改为规则在前、事实在后。"
    "symbol 与 formal 各 1200 条。提示词是 `v3.0`。"
)


def main() -> int:
    base.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())

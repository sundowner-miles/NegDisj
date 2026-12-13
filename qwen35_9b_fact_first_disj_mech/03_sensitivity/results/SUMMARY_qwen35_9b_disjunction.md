# Qwen3.5-9B 欠定敏感度（析取）摘要

协议见同目录 `detailed_report.md`（原报告含 4B/9B 与条件；本包 CSV/图仅保留 9B 析取）。

## Prompt-end 表（decoder blocks）

| 确定值 Acc | UNKNOWN Acc | 平均 US_U | 峰值 US_U | 峰值层 | 末层 US_U |
|---:|---:|---:|---:|---:|---:|
| 0.945 | 0.011 | 0.762 | 0.960 | 17 | 0.927 |

## 峰值（block 层，不含 embed / final_norm）

| 位点 | 指标 | 峰层 | 均值 | bootstrap 95% CI |
|---|---|---:|---:|---|
| query_atom | US_U | 16 | 0.960 | [0.937, 0.980] |
| query_atom | Effect_UT | 16 | 0.0221 | [0.0210, 0.0231] |
| prompt_end | US_U | 17 | 0.960 | [0.937, 0.980] |
| prompt_end | Effect_UT | 23 | 0.0526 | [0.0507, 0.0544] |

图：`../figures/disjunction/`（query_atom）与 `../figures/disjunction/prompt_end/`。

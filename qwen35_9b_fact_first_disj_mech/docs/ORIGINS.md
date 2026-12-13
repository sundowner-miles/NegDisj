# 原仓库路径对照

包根：`qwen35_9b_fact_first_disj_mech/`  
仓库根：`/root/autodl-tmp/negdisj/`

## 1. 数据

| 包内 | 原路径 |
|---|---|
| `01_data/code/fact_first_8case_prop.py` | `src/negpilot/negdisj/fact_first_8case_prop.py` |
| `01_data/code/templates.py` | `src/negpilot/negdisj/templates.py` |
| `01_data/dataset/formal_families300.jsonl` | `data/negdisj/fact_first_8case_prop/formal_families300.jsonl` |
| `01_data/dataset/splits.json` | `data/negdisj/probe_fact_first_disj/splits.json` |
| `01_data/source_fo/` | `data/negdisj/fact_first_8case/` |

## 2. 准确率

| 包内 | 原路径 |
|---|---|
| `02_accuracy/prompt/logical_reasoning_v3_prop_v33.txt` | `src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt` |
| `02_accuracy/code/negdisj_fact_first_8case_prop_eval.py` | `src/negpilot/evalkit/negdisj_fact_first_8case_prop_eval.py` |
| `02_accuracy/results/qwen35-9b-formal/` | `pilot_runs/negdisj-fact-first-8case-prop-v33/qwen35-9b-formal/` |

说明：评测脚本源码默认常量仍写 `v3.2-prop`；本包收录的 **正式结果** 是 **v3.3-prop**（见 `run_manifest.json` 的 `prompt_version` / `prompt_sha256`）。复跑 v33 时需把 `PROMPT_PATH` / `OUTPUT_ROOT` / `PROMPT_VERSION` 指到 v33。

## 3. 敏感度

| 包内 | 原路径 |
|---|---|
| `03_sensitivity/code/underdet_sensitivity.py` | `src/negpilot/probe/underdet_sensitivity.py` |
| `03_sensitivity/code/prompt_end_sensitivity_table.py` | `src/negpilot/probe/prompt_end_sensitivity_table.py` |
| `03_sensitivity/results/*.csv` | 自 `reports/underdet_sensitivity/` **筛出** `qwen35-9b` + `disjunction` |
| `03_sensitivity/figures/disjunction/` | `reports/underdet_sensitivity/figures/qwen35-9b/disjunction/` |
| `03_sensitivity/hidden_states/disjunction.npy` | `reports/underdet_sensitivity/hidden_states/qwen35-9b/disjunction.npy` |

## 4. Attention sink

| 包内 | 原路径 |
|---|---|
| `04_attention_sink/code/cumulative_sink.py` | `src/negpilot/probe/cumulative_sink.py` |
| `04_attention_sink/code/cumulative_sink_qwen35_9b.py` | `src/negpilot/probe/cumulative_sink_qwen35_9b.py` |
| `04_attention_sink/results/` | `results/cumulative_sink_qwen35_9b/` |
| `04_attention_sink/figures/` | `figures/cumulative_sink_qwen35_9b/` |
| `04_attention_sink/report/*.md` | `reports/cumulative_attention_sink_qwen35_9b_report.md` |

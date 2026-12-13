# Qwen3.5-9B 小规模机制实验包（fact-first · 命题 · 析取）

本目录把与 **Qwen3.5-9B**、**fact-first 命题析取**相关的小规模机制实验代码与结果收在一起，便于单独查阅与复现。原仓库路径未改动；此处为整理副本。

范围：析取（disjunction）only。不含条件/合取变体，也不含 Gemma 等其它模型。

## 目录

| 子目录 | 内容 |
|---|---|
| `01_data/` | 数据生成模板说明、生成代码、数据集、test split |
| `02_accuracy/` | v3.3 提示词、准确率评测代码、9B 正式结果 |
| `03_sensitivity/` | 逐层欠定敏感度代码、9B 析取结果与图 |
| `04_attention_sink/` | Cumulative Attention Ablation（adapted）代码、结果、图、报告 |
| `shared_src/negpilot/` | 上述脚本依赖的最小 `negpilot` 快照 |
| `docs/ORIGINS.md` | 与原仓库路径对照 |
| `docs/AGENT_DEPLOY.md` | **新服务器迁移/部署说明（给 agent 逐步执行）** |

## 实验链条

1. **数据**：300 家族 × A–H = 2400 条命题析取（事实在前）。
2. **准确率**：提示词 `v3.3-prop`，全量 2400 条；Overall Acc **0.478**，UNKNOWN Recall **0.011**。
3. **敏感度**：同一数据 + 同一提示词，家族内极性翻转 vs 原子替换距离；query atom / prompt end。
4. **Attention sink**：在种子 `20261208` 的 60 个 test 家族（480 条）上做累积消融；结论：**部分支持假设**（sink 最佳 L31 UNKNOWN 0.104；中点对照更高）。

## 常用入口

```bash
# 重新生成命题数据集（依赖 z3；会读 01_data/source_fo）
PYTHONPATH=shared_src OMP_NUM_THREADS=4 \
  python -m negpilot.negdisj.fact_first_8case_prop

# 敏感度 / sink：原脚本仍按仓库 ROOT 写死路径。
# 在本包内请直接阅读 code/ 与 results/；复跑建议回到仓库根目录：
#   PYTHONPATH=src OMP_NUM_THREADS=4 python -m negpilot.probe.underdet_sensitivity
#   PYTHONPATH=src OMP_NUM_THREADS=4 python -m negpilot.probe.cumulative_sink_qwen35_9b all
```

准确率摘要见 `02_accuracy/results/SUMMARY_qwen35_9b.md`。  
Sink 报告见 `04_attention_sink/report/cumulative_attention_sink_qwen35_9b_report.md`。

## 约束备忘

- 不改 gold / 原始 jsonl；本包只复制。
- 一次只放一个模型在 GPU；`OMP_NUM_THREADS=4`。
- 敏感度 `hidden_states/disjunction.npy` 约 1.3GB，**未纳入 git**（见包内 `.gitignore`）。本地可从 `reports/underdet_sensitivity/hidden_states/qwen35-9b/disjunction.npy` 硬链接或复制。

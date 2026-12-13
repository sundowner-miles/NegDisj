# Cumulative Attention Ablation（adapted）— Qwen3.5-9B

- 代码：`code/cumulative_sink.py`（共享实现）+ `code/cumulative_sink_qwen35_9b.py`（9B 路径绑定）
- 结果：`results/`（baseline / sink / control 预测与 bootstrap）
- 图：`figures/fig1–4_*.png`
- 报告：`report/cumulative_attention_sink_qwen35_9b_report.md`

设定：test 60 家族（480 条），基线对齐官方 scored 480/480。  
结论：**部分支持假设**；sink 最佳 L31 UNKNOWN 0.104；对照 L29 达 0.192。

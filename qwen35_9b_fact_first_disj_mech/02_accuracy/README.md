# 准确率测试

- 提示词：`prompt/logical_reasoning_v3_prop_v33.txt`（v3.3-prop）
- 评测代码：`code/negdisj_fact_first_8case_prop_eval.py`（共享逻辑在 `../shared_src`）
- 本包复跑入口：`code/run_qwen35_9b_v33.py`（把路径切到 v33 + 本包数据/结果）
- 已归档结果：`results/qwen35-9b-formal/`，摘要 `results/SUMMARY_qwen35_9b.md`

关键数字：Acc **0.4779**，TRUE Recall 0.977，FALSE 0.913，UNKNOWN **0.0108**。

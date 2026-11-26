# Mechanistic Pilot v1.1

否定析取 A/B 的机制实验准备工程。本目录现在只含准备结果和未执行的分析代码。

数据来自 `data/negdisj/formal_families300.jsonl`，没有改原文件。50 个家族由种子 `20261122` 抽出，写在 `data/selected_families.jsonl`。

## 目录

- `config/`：实验、模型和 prompt 指针
- `src/`：审计、span、tokenizer、Logit Lens、residual、attention、统计
- `tests/`：静态测试和虚拟张量测试
- `scripts/prepare_all.sh`：重做抽样、Z3 和 4B/9B 分词
- `scripts/run_tests.sh`：跑测试
- `scripts/run_experiment.sh`：正式运行入口，当前会拒绝
- `reports/`：准备报告
- `outputs/`：空目录，留给正式运行

## 准备阶段没有做的事

没有加载模型权重，没有对这 100 条样本生成，没有提取 hidden states 或 attention，没有跑 Logit Lens。

正式步骤见 `reports/formal_run_instructions.md`。准备结论见 `reports/preparation_report.md`。

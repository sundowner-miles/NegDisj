# 测试摘要

命令：`PYTHONPATH=mechanistic_pilot_v1_1/src:src python -m pytest mechanistic_pilot_v1_1/tests -q`

结果：11 passed，0 failed，约 7.4 秒。原始输出在 `reports/test_results.txt`。

没有加载模型权重。Z3 用了真实家族 f000000。Logit Lens、residual、attention 用的是手写数字和虚拟张量。

| 要求 | 所在测试 | 结果 |
| --- | --- | --- |
| 数据读取 | test_data_integrity | 通过，1200 行 |
| A/B 家族完整 | test_data_integrity | 通过，300 个家族，0 个不合格 |
| A/B 结构对照 | test_pair_alignment | 通过，f000000 |
| Z3 标签 | test_pair_alignment | 通过，A TRUE，B UNKNOWN，两个反模型都存在 |
| 否定 occurrence | test_semantic_spans | 通过，事实与规则左侧分开 |
| AST path 与 span | test_semantic_spans | 通过 |
| 重复个体独立 span | test_semantic_spans | 通过，四个不同字符位置 |
| 跨语句链接 | test_semantic_spans | 通过 |
| tokenizer offsets | test_tokenizer_alignment | 通过，200 条记录都有 prompt token 范围 |
| 多 token 标签 | test_tokenizer_alignment | 通过，换行加 TRUE 是两个 token |
| Logit Lens 数值 | test_logit_lens | 通过 |
| Residual 差异 | test_residual_stream | 通过 |
| Attention 聚合 | test_attention | 通过 |
| family bootstrap | test_residual_stream | 通过，重抽样单位是家族 |
| 正确 B / 错误 B | test_attention | 通过，虚拟标签 |
| 拒绝加载权重和生成 | test_logit_lens | 通过 |

全量 100 条的 Z3 和消融在 `src/prepare.py` 里执行过，结果是 100/100 和 150/150。那次运行不是 pytest 条目。

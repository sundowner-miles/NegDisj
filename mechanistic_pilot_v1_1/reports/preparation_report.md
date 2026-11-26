# Mechanistic Pilot v1.1 准备报告

阶段状态：准备完成。正式推理和机制提取没有启动。

## 1. 原始数据

`data/negdisj/formal_families300.jsonl`。原文件没有改。

## 2. 数据总量

1200 行，300 个 formal 家族，每个家族 A/B/C/D 四条。本实验只用 A 和 B。

## 3. 合格家族

300 个家族都同时有 A 和 B，A 的标签是 TRUE，B 的标签是 UNKNOWN，rule、query、domain、符号映射一致，事实极性按模板相反。不合格家族数是 0。没有降低门槛。

## 4. 选定的 50 个家族

种子 `20261122`，按家族随机抽取，不按历史对错分层。名单在 `reports/sampling_report.md`。

## 5. A/B 配对

50 个家族各有一条 A 和一条 B，共 100 条。`data/selected_samples.jsonl`。

## 6. 结构一致性

50/50 通过严格最小对照。没有发现 rule、query、domain 或符号映射的额外变化。已完成，已测试。

## 7. Z3

100/100 与存储标签一致。50 个 B 都重新得到查询为真和查询为假两个可满足模型。否定消融 150/150 与模板预期一致：A 翻转规则左侧否定后为 UNKNOWN；B 翻转事实否定或规则左侧否定后为 TRUE。已完成，已测试。求解器是本机 Z3，没有改标签。

## 8. 否定 occurrence

B 的事实否定和规则左侧否定是两条 span，字符位置不同。A 的事实没有否定，没有补一个空否定。已完成。

## 9. 语义 span

每个样本有 FACT、RULE、QUERY。标签候选在 OUTPUT，字符位置为空。记录在 `data/semantic_spans.jsonl`，4B 和 9B 各一份，共 200 条。已完成。

## 10. 个体绑定

同一个体在事实、规则左侧、规则右侧、查询里是四条独立 span。链接是 `fact_individual → rule_left_individual` 和 `rule_right_individual → query_individual`。已完成，已用 f000000 测试。

## 11. 三个模型的静态架构

见 `reports/model_architecture_report.md` 和 `reports/model_adapter_config.json`。

4B 与 9B 的配置和源码接口已读。运行时 attention 实现、hidden states 和 attention weights 都还没有用真实前向确认。

27B 的 GGUF 头信息已记录。它没有 Hugging Face 模块图，当前 llama-server 用法不能提取 residual 或 attention。一词生成可以做，机制提取标为暂时无法实现。

## 12. Tokenizer

4B 和 9B 已用各自 chat template 编码 100 条样本，没有加载权重。200/200 条记录的 prompt span 都落到了 token 上。500/2100 个 span 的 token 边界与字符边界完全重合。细节在 `reports/tokenizer_alignment_report.md`。

27B 分词没有做，因为词表在 GGUF 里。需要正式运行时，如果只生成文本，可以不单独对齐；如果要做 token 级机制分析，当前文件做不到。

这 100 条上 4B 和 9B 的 span token id 相同。这是观察，不是把两个模型当成同一个 tokenizer。

## 13. 模块

| 模块 | 状态 |
| --- | --- |
| 抽样、结构审计、Z3、消融 | 已完成，已在 50 个家族上执行 |
| 语义 span 与个体链接 | 已完成，已执行 |
| 4B/9B tokenizer 对齐 | 已完成，已执行 |
| 27B tokenizer 对齐 | 暂时无法实现 |
| prompt v3 与生成配置 | 代码已完成；生成未执行 |
| Logit Lens 数值 | 代码已完成，虚拟 logits 已测试；真实层未跑 |
| Residual 差异与个体余弦 | 代码已完成，虚拟向量已测试；真实 hidden 未提取 |
| Attention span 聚合 | 代码已完成，虚拟矩阵已测试；真实 attention 未提取 |
| 正确 B / 错误 B 分类 | 代码已完成，虚拟标签已测试；没有正式预测 |
| family bootstrap | 代码已完成，已测试 |
| 绘图函数 | 代码已完成，未对假数据作图 |
| 权重加载 | 代码会拒绝；未测试真实加载 |

## 14. 测试

`mechanistic_pilot_v1_1/tests/` 下 7 个文件、11 个测试已执行，11 通过、0 失败。结果见 `reports/test_results.txt` 和 `reports/test_summary.md`。未执行的测试没有记成通过。

虚拟张量覆盖了 Logit Lens、residual、attention、bootstrap 和 B 分类。Z3 测试使用真实家族 f000000。全量 100 条的 Z3 在准备脚本里执行过。

## 15. 尚未解决

- 4B/9B 运行时 attention 实现 UNKNOWN。
- eager 能否返回权重、以及和默认生成是否一致，都要正式前向才能确认。
- 24 层 linear attention 没有 attention 矩阵。
- 否定、个体、析取符经常和一个相邻字符共用 token。位置分析必须用 span id。
- 第一个答案 token 可能是 `TRUE` 或 `ĠTRUE`。两套 id 都已记录，正式运行再决定用哪一套，或者两套都留。
- 27B 不能做 residual、attention、Logit Lens。
- 历史一词 v3 里，这 50 个 B 的正确数是 0。正确组和错误组的比较可能没有正确组。那是旧 prompt 的背景，不是本次抽样依据。

## 16. 风险

实验单位是 50 个家族。A/B 是配对，不是 100 个独立样本。

Logit Lens 只作为层间读数。中间层 logits 不是模型的最终决定，层间变化也不是因果结论。

高余弦相似度不是逻辑绑定已经成立。attention 质量大也不能直接说模型看见了或忽略了否定。

历史一词结果不能写成这次实验的准确率。

`outputs/` 里只有空目录。没有虚构的生成、hidden state 或 attention 文件。

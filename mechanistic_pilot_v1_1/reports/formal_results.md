# 正式运行结果

生成配置：prompt v3.0，greedy，do_sample false，max_new_tokens 8，enable_thinking false。
Logit Lens 使用每个 block 输出，再过最终 RMSNorm（含 1+weight）和 lm_head。主分数是无前导空格的 TRUE、FALSE、UNKNOWN 单 token，三类之间做归一化。
这是诊断读数，不是模型的最终决定，也不是因果结论。

## 生成

### Qwen3.5-4B

50/100 与金标一致。单位是这 50 个家族里的样本，不是总体准确率。
- A: 50/50 与金标一致。预测分布：TRUE 50。
- B: 0/50 与金标一致。预测分布：TRUE 50。
B 组：正确 0，错误 50，无效 0。
正确 B 与错误 B 没有同时出现，组间机制比较不做差异结论。

### Qwen3.5-9B

50/100 与金标一致。单位是这 50 个家族里的样本，不是总体准确率。
- A: 50/50 与金标一致。预测分布：TRUE 50。
- B: 0/50 与金标一致。预测分布：TRUE 48, FALSE 2。
B 组：正确 0，错误 50，无效 0。
正确 B 与错误 B 没有同时出现，组间机制比较不做差异结论。

### Qwen3.8-27B

50/100 与金标一致。单位是这 50 个家族里的样本，不是总体准确率。
- A: 50/50 与金标一致。预测分布：TRUE 50。
- B: 0/50 与金标一致。预测分布：TRUE 50。
B 组：正确 0，错误 50，无效 0。
27B 只做了生成和 tokenizer 对齐。当前 GGUF 服务不提供 residual 和 attention。

## 机制读数

4B 和 9B 的默认 attention 是 sdpa。各抽 4 条，eager 与 sdpa 的生成文本一致，4/4。正式标签来自 sdpa 生成。attention 权重来自另一次 eager 前向，因为 sdpa 不返回权重。residual 来自 sdpa 的 block 输出。
8 个 full attention 层下标是 3、7、11、15、19、23、27、31。其余 24 层是 linear attention，没有 attention 矩阵。
Fact→Rule 和 Rule→Query 的 attention mass 为 0，因为规则在事实之后、查询在规则之后，因果掩码不允许看未来 token。能读的方向是后面的位置看前面。
Qwen3.5-4B 最后一层：A 的三类概率里 TRUE 均值 0.994；B 的 TRUE 均值 0.967，UNKNOWN 均值 0.019，TRUE−UNKNOWN margin 均值 3.985。
Qwen3.5-9B 最后一层：A 的三类概率里 TRUE 均值 0.972；B 的 TRUE 均值 0.641，UNKNOWN 均值 0.102，TRUE−UNKNOWN margin 均值 1.968。
4B 的 A 和 B 在前 20 层几乎一起摆动，中间层三类概率偏向 UNKNOWN，第 23 层两边都转到 TRUE。最后一层 B 的 margin 仍为正。
9B 的 B 在第 27 层均值转到 UNKNOWN，最后一层又回到 TRUE。这是层间读数，不是决策已经在第 27 层完成。
A 没有事实否定 span，所以事实极性的 A/B 向量差只在两边都存在的角色上计算。最后一层余弦距离最大的是事实谓词，规则和查询位置更接近。
这 50 个家族里没有模型把 B 答成 UNKNOWN，正确 B 与错误 B 的对照没有正确组。9B 有 2 条 B 答成 FALSE，家族是 f000264 和 f000265，数量太少，不单独做机制结论。

## 读图时的限制

A/B 按语义 span 对齐。否定号、个体和析取符经常与相邻字符共用 token，hidden state 里包含这些相邻字符。
linear attention 层没有 attention 矩阵。attention 只来自 8 个 full attention 层；如果默认实现不返回权重，则这些层使用 eager，并在 manifest 里记录了它和默认生成是否一致。
跨模型只比较归一化后的 margin、距离和 attention mass。
高余弦相似度只表示向量接近。attention mass 只表示权重质量。

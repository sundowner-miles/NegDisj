# 逐层欠定敏感度

## 1. 目的与假设

问题是 UNKNOWN 与 TRUE、FALSE 的隐藏状态距离，是否大于同标签、同骨架、只替换另一个原子字母时的距离。假设是描述性的：如果事实极性翻转带来的余弦距离稳定地大于这个参照，就说该层对这个逻辑差异更敏感。距离不是语义，也不是因果效应。

## 2. 数据与匹配

数据是 Z3 验证过的命题析取和条件，各 300 个家族、8 个 case。家族内 A/B、E/F 只差事实极性，标签是 UNKNOWN 对 TRUE。C/D、G/H 只差事实极性，标签是 UNKNOWN 对 FALSE。规则、查询和两个字母都相同。纳入 2400 对，排除 0 对。

严格的同标签表面基线数量是 0。每个 (事实字母, 查询字母) 只出现一次，没有第二份只改标点或空白的样本。参照距离因此改成预先规定的原子替换：同一 case、同一查询字母、家族编号环上下一个家族，事实字母不同。US 和 Effect 用的是这个参照，不是非关键表面波动。

## 3. 模型与配置

Qwen3.5-4B 和 Qwen3.5-9B，bfloat16，v3.3 提示词，chat template，thinking 关闭。只做一次前向，不生成文本。两个模型都是 32 层，但层号分开报告。4B 隐藏维 2560，9B 隐藏维 4096。

## 4. 隐藏状态

Query atom 取查询字母跨度里最后一个 token。抽查时这个跨度都是 1 个 token。Prompt end 是模板最后一个非空 token。保存三类向量：embedding 输出、每一层 decoder block 残差输出、最终 RMSNorm 输出。图只用 32 个 block。原始向量以 float16 存在 hidden_states/。

## 5. 指标

D = 1 − cosine。Effect_UT = 家族内平均 D_UT − 家族内平均 D_TT。US_UT 是家族内两对 UT 里 D_UT > D_TT 的比例，再对家族平均。US_U 是家族平均后的 D_UT > D_TT 且 D_UF > D_FF。Ratio 是均值之比，分母加 1e-8。Bootstrap 以家族为单位重抽 2000 次。BH 校正在每个模型、形式、位置、指标内部的 32 层上进行。

## 6. 各层结果

Query atom 上的轨迹不是从第 0 层单调上升。4B 析取的家族均值是：层 0 的 D_UT 只有 0.0001，D_TT 是 0，US_UT 却有 0.755，因为两边都接近 0，大小比较没有可解释的距离。层 5 的 Effect_UT 是 −0.0052，原子替换比极性翻转更远。层 16 的 D_UT 是 0.0278，Effect_UT 是 +0.0118，US_UT 是 0.818。层 26 的 US_UT 最高，0.843。层 31 的 Effect_UT 回到 −0.003，US_UT 降到 0.172。最终 RMSNorm 的 Effect_UT 是 −0.0037。

因此敏感度的可解释区间在中后层，大约层 11 到层 26，并且没有保持到最后一层。Prompt end 的 US_UT 在 32 层的 bootstrap 区间都高于 0.5，Effect 也更大，4B 析取最高 0.021，9B 析取最高 0.053。

- qwen35-4b disjunction query_atom：US_UT 最高在层 26，均值 0.843，bootstrap CI [0.808, 0.875]。US_UF 最高在层 26，均值 0.928。Effect_UT 最高在层 16，均值 0.0118。
- qwen35-4b disjunction prompt_end：US_UT 最高在层 18，均值 0.928，bootstrap CI [0.907, 0.950]。US_UF 最高在层 17，均值 0.983。Effect_UT 最高在层 20，均值 0.0211。
- qwen35-4b conditional query_atom：US_UT 最高在层 0，均值 0.867，bootstrap CI [0.838, 0.895]。US_UF 最高在层 26，均值 0.898。Effect_UT 最高在层 16，均值 0.0057。
- qwen35-4b conditional prompt_end：US_UT 最高在层 20，均值 0.947，bootstrap CI [0.925, 0.967]。US_UF 最高在层 19，均值 0.915。Effect_UT 最高在层 21，均值 0.0397。
- qwen35-9b disjunction query_atom：US_UT 最高在层 17，均值 0.935，bootstrap CI [0.915, 0.955]。US_UF 最高在层 22，均值 0.930。Effect_UT 最高在层 16，均值 0.0221。
- qwen35-9b disjunction prompt_end：US_UT 最高在层 27，均值 0.952，bootstrap CI [0.935, 0.968]。US_UF 最高在层 18，均值 0.952。Effect_UT 最高在层 23，均值 0.0526。
- qwen35-9b conditional query_atom：US_UT 最高在层 17，均值 0.927，bootstrap CI [0.903, 0.948]。US_UF 最高在层 19，均值 0.940。Effect_UT 最高在层 16，均值 0.0096。
- qwen35-9b conditional prompt_end：US_UT 最高在层 21，均值 0.955，bootstrap CI [0.938, 0.970]。US_UF 最高在层 21，均值 0.940。Effect_UT 最高在层 31，均值 0.0431。

## 7. UNKNOWN–TRUE 与 UNKNOWN–FALSE

- qwen35-4b disjunction query：D_UT 最大层 16 均值 0.0278；D_UF 最大层 13 均值 0.0286。
- qwen35-4b conditional query：D_UT 最大层 15 均值 0.0204；D_UF 最大层 15 均值 0.0250。
- qwen35-9b disjunction query：D_UT 最大层 16 均值 0.0308；D_UF 最大层 16 均值 0.0204。
- qwen35-9b conditional query：D_UT 最大层 16 均值 0.0177；D_UF 最大层 16 均值 0.0160。

## 8. 与参照距离

D_TT、D_FF、D_UU 是同查询字母的原子替换，不是严格表面基线。Effect 为正表示极性翻转的距离更大。

Query atom 上，Effect 的 bootstrap 区间完全大于 0 且 BH 后 p < 0.05 的层数是 142 / 256。

## 9. 家族异质性

- qwen35-4b disjunction 层 16 的家族 Effect_UT：最小五个是 -0.1252, -0.1087, -0.0773, -0.0607, -0.0538。300 个家族里小于 0 的有 21 个。
- qwen35-4b conditional 层 16 的家族 Effect_UT：最小五个是 -0.0881, -0.0800, -0.0765, -0.0702, -0.0601。300 个家族里小于 0 的有 51 个。
- qwen35-9b disjunction 层 16 的家族 Effect_UT：最小五个是 -0.0634, -0.0142, -0.0119, -0.0046, -0.0010。300 个家族里小于 0 的有 6 个。
- qwen35-9b conditional 层 16 的家族 Effect_UT：最小五个是 -0.0696, -0.0241, -0.0209, -0.0090, -0.0088。300 个家族里小于 0 的有 33 个。

## 10. 图

每张图有四份，分别是 4B/9B 和析取/条件。下面用 4B 析取的 query atom 作代表，并写出另外三份在同一坐标下的差别。纵轴都不从数据中间截起。阴影是 300 个家族的 95% bootstrap 区间。

### 图 1. 逐层敏感度

![4B 析取 query atom 的 US 曲线](figures/qwen35-4b/disjunction/fig1_sensitivity.png)

横轴是该模型自己的 block 层号 0–31，纵轴是 US，固定为 0 到 1。虚线是 0.5。蓝线 US_UT 是 UNKNOWN–TRUE 距离超过同标签原子替换的家族比例，橙线 US_UF 是 UNKNOWN–FALSE，粉线 US_U 是一个家族里两种比较同时超过参照。

4B 析取上，三条线在层 1–10 掉到 0.5 以下，US_UT 在层 5 是 0.088。层 11 重新过线，US_UT 0.640、US_UF 0.787、US_U 0.690。层 11–26 维持在 0.8 上下，层 26 的 US_UT 是 0.843、US_UF 是 0.928。层 27 之后下降，层 31 的 US_UT 是 0.172、US_U 是 0.077。

4B 条件的形状相同，层 26 的 US_UT 是 0.865，层 31 降到 0.065。9B 析取也在层 11 跳上 0.5，平台更高，层 16 的 US_UT 是 0.920；层 31 的 US_UT 仍有 0.665，US_UF 降到 0.297。9B 条件的平台同样在层 16 附近，层 16 的 US_UT 是 0.925，层 31 降到 0.337。

另外三份：`figures/qwen35-4b/conditional/fig1_sensitivity.png`，`figures/qwen35-9b/disjunction/fig1_sensitivity.png`，`figures/qwen35-9b/conditional/fig1_sensitivity.png`。

### 图 2. 逐层表示距离

![4B 析取 query atom 的余弦距离](figures/qwen35-4b/disjunction/fig2_distance.png)

纵轴是余弦距离 1 − cosine，从 0 画到这张图最大区间的上方。4B 析取的上界约 0.032。蓝、橙是极性翻转距离 D_UT、D_UF，灰和绿是同标签原子替换 D_TT、D_FF、D_UU。

前 10 层五条线都低于 0.017，而且灰线和绿线在蓝、橙线上面：换事实字母带来的距离更大。层 11 之后蓝线和橙线升到灰线之上。橙线在层 13–16 最高，约 0.029；蓝线在层 16 是 0.0278。层 18 之后五条线一起降到 0.010 以下，层 31 又挤回 0.005–0.009。条件形式的峰更低，4B 条件 D_UT 最高 0.0204，9B 条件最高 0.0177。9B 析取的 D_UT 峰在层 16，是 0.0308。

另外三份：`figures/qwen35-4b/conditional/fig2_distance.png`，`figures/qwen35-9b/disjunction/fig2_distance.png`，`figures/qwen35-9b/conditional/fig2_distance.png`。

### 图 3. 逐层效应

![4B 析取 query atom 的 Effect](figures/qwen35-4b/disjunction/fig3_effect.png)

纵轴是 Effect，也就是极性翻转距离减去同标签原子替换距离。虚线是 0。正值表示极性翻转更远。

4B 析取上，两条线从层 1 到层 10 在 0 以下，层 5–8 大约是 −0.005。层 11 附近过 0，层 16 达到最大，Effect_UT 0.0118，Effect_UF 0.013。之后下降。Effect_UT 在层 27 前后回到 0 以下，层 31 是 −0.003。Effect_UF 在层 26 仍约为 +0.004，到层 31 也略低于 0。条件形式的峰大约只有析取的一半：4B 条件层 16 的 Effect_UT 是 0.0057，9B 条件是 0.0096。9B 析取层 16 是 0.0221。

另外三份：`figures/qwen35-4b/conditional/fig3_effect.png`，`figures/qwen35-9b/disjunction/fig3_effect.png`，`figures/qwen35-9b/conditional/fig3_effect.png`。

### 图 4. 家族联合敏感度

![4B 析取 300 个家族的 US_U](figures/qwen35-4b/disjunction/fig4_family_heatmap.png)

每一行是一个家族，按家族编号排列，每一列是一层。颜色是该家族的 US_U，0 为蓝，1 为红，色标固定为 0 到 1。US_U 在一个家族里只有 0 或 1：两种比较的家族平均距离都超过参照才是 1。

4B 析取呈现三道竖带。层 1–10 几乎整列是蓝，层 11–26 几乎整列是红，层 27–31 又回到蓝。红带里有少量蓝色横纹，对应第 9 节里 Effect 为负的家族，不是某一种规则类型单独偏离。4B 条件的红带同样止于层 26 附近，层 31 的平均 US_U 只有 0.017。9B 析取的红带更干净，层 31 仍有 US_U 0.247，主要剩在 US_UT 一侧。9B 条件层 31 的 US_U 是 0.200。

另外三份：`figures/qwen35-4b/conditional/fig4_family_heatmap.png`，`figures/qwen35-9b/disjunction/fig4_family_heatmap.png`，`figures/qwen35-9b/conditional/fig4_family_heatmap.png`。

### 图 5. Query atom 与 Prompt end

![4B 析取两个读取位置的 US](figures/qwen35-4b/disjunction/fig5_query_vs_prompt.png)

纵轴仍是 0 到 1，点线是 0.5。实线是 query atom，虚线是 prompt end。蓝色是 US_UT，橙色是 US_UF。

4B 析取的实线就是图 1：层 5 附近降到 0.1，层 11–26 升到 0.8 以上，层 31 落到 0.17 和 0.29。虚线没有这段深谷，也没有最后的下跌。Prompt end 的 US_UT 最低仍高于 0.5，层 31 是 0.818；US_UF 在层 31 是 0.918。4B 条件的 prompt end 在层 31 仍是 US_UT 0.875、US_UF 0.793。9B 析取的 prompt end 更高，层 31 的 US_UT 是 0.947、US_UF 是 0.905。9B 条件层 31 是 0.845 和 0.930。

Query atom 上的中后层高峰因此有位置限制。Prompt end 从浅层到最后一层都保持 US 高于 0.5，读的是模板末 token，不是查询字母本身。

另外三份：`figures/qwen35-4b/conditional/fig5_query_vs_prompt.png`，`figures/qwen35-9b/disjunction/fig5_query_vs_prompt.png`，`figures/qwen35-9b/conditional/fig5_query_vs_prompt.png`。

### 图 1b. Prompt end 逐层敏感度

![4B 析取 prompt end 的 US 曲线](figures/qwen35-4b/disjunction/prompt_end/fig1_sensitivity.png)

坐标与图 1 相同：横轴层 0–31，纵轴 US 固定 0–1，虚线 0.5。读的是模板末 token，不是查询字母。

4B 析取上，US_UT 全程高于 0.5，层 8 附近最低约 0.63，层 18 最高 0.928。US_UF 在层 5–8 落到 0.5 以下，最低约 0.35，层 12 之后升到 0.9 以上，层 17 最高 0.983；层 31 仍是 US_UT 0.818、US_UF 0.918。没有 query atom 那种层 31 的崩塌。

4B 条件的峰更高：US_UT 层 20 为 0.947，层 31 为 0.875。9B 析取在层 17 附近三线汇合到约 0.95，US_UT 最高在层 27，0.952，层 31 仍是 0.947。9B 条件 US_UT 最高在层 21，0.955。

同目录还有距离、效应和家族热图：`fig2_distance`、`fig3_effect`、`fig4_family_heatmap`。另外三份敏感度图：`figures/qwen35-4b/conditional/prompt_end/fig1_sensitivity.png`，`figures/qwen35-9b/disjunction/prompt_end/fig1_sensitivity.png`，`figures/qwen35-9b/conditional/prompt_end/fig1_sensitivity.png`。

## 11. 显著性

检验单位是 300 个家族。p 值来自 bootstrap 分布越过 0 或 0.5 的比例，并做了加一校正。BH 只在 32 个 block 层内校正。显著不等于表征已经形成。

## 12. 反例

上面列出的负 Effect 家族是反例：极性翻转后的距离没有大于原子替换。它们留在均值里，没有删除。

## 13. 局限

参照不是非关键表面变化。查询位置的原子替换仍然换了事实字母，上下文不同。余弦距离受向量范数和 token 身份影响。float16 保存会损失尾数。两个模型的同号层不能当成同一个计算步骤。没有干预，不能说这些层造成了 UNKNOWN 判断。

## 14. 对假设的支持

结论等级 A，范围限于中后层，而且效应很小。两个模型、析取和条件、UNKNOWN–TRUE 与 UNKNOWN–FALSE，在 query atom 的大约层 11–26 上，Effect 的校正后区间大于 0。4B 析取层 16 的 Effect_UT 是 0.0118，对应 D_UT 0.0278。9B 析取同一层是 0.0221。这个差距对 300 个家族稳定到多数家族为正，但条件形式仍有 33–51 个家族为负，析取是 6–21 个。最后一层和最终 norm 没有保持这个方向。层 0 的高 US 来自接近 0 的距离，不记成敏感度起点。对照是同查询字母的原子替换，不是非关键表面波动。结果不说明模型形成了 UNKNOWN 的语义表征，也不说明这些层造成了标签。

## 15. 下一步 Probe

如果某一层的 Effect 在两个模型、两种形式上区间都大于 0，再用该层 query atom 的隐藏状态做三分类线性 probe，并和 prompt end、相邻层比较。Probe 之前先把原子替换参照和极性翻转分成两个预测目标，避免把字母差异当成欠定性。

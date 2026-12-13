# 命题析取 A–H 模板（fact-first）

每个家族两个原子命题：前件字母 `W`、查询字母 `M`（不同字母）。  
知识库顺序：**事实 → 析取规则**；查询恒为正向 `M`。

极性骨架 `_SKELETON[case] = (fact, left, right)`，`True`=正文字，`False`=带 `¬`：

| Case | Fact | Rule | Query | Gold |
|---|---|---|---|---|
| A | W | ¬W ∨ M | M | TRUE |
| B | ¬W | ¬W ∨ M | M | UNKNOWN |
| C | W | W ∨ ¬M | M | UNKNOWN |
| D | ¬W | W ∨ ¬M | M | FALSE |
| E | W | W ∨ M | M | UNKNOWN |
| F | ¬W | W ∨ M | M | TRUE |
| G | W | ¬W ∨ ¬M | M | FALSE |
| H | ¬W | ¬W ∨ ¬M | M | UNKNOWN |

实现：

- 生成主脚本：`code/fact_first_8case_prop.py`（亦在 `shared_src/negpilot/negdisj/`）
- 骨架与期望标签：`shared_src/negpilot/negdisj/rule_first_8case.py` 中 `_SKELETON` / `EXPECTED_LABEL`
- 早期 A–D 固定模板参考：`code/templates.py`（本实验用的是 A–H）
- 字母映射来源：`source_fo/formal_families300.jsonl`（一阶 fact-first 同源家族的字母对）

数据集：`dataset/formal_families300.jsonl`（2400 行）。  
Sink / probe 使用的 test split：`dataset/splits.json`（种子 20261208）。

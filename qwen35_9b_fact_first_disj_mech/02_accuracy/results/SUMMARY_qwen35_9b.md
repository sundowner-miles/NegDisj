# Qwen3.5-9B 准确率（fact-first 命题析取，v3.3-prop）

## 配置

- 模型：`Qwen/Qwen3.5-9B`
- 数据：`negdisj-abcdefgh-v1-fact-first-prop` formal，2400 条
- 提示词：`v3.3-prop`（`logical_reasoning_v3_prop_v33.txt`）
- 解码：greedy，enable_thinking=False，max_new_tokens=8
- seed：20261116

## 总体

| n | 正确 | Accuracy | Macro-F1 | invalid |
|---:|---:|---:|---:|---:|
| 2400 | 1147 | 0.4779 | 0.4440 | 0 |

## 按类 Recall

| 类 | Recall | Precision | F1 |
|---|---:|---:|---:|
| TRUE | 0.9767 | 0.6621 | 0.7892 |
| FALSE | 0.9133 | 0.3648 | 0.5214 |
| UNKNOWN | 0.0108 | 1.0000 | 0.0214 |

## 按 case 准确率

| Case | Gold | Acc |
|---|---|---:|
| A | TRUE | 0.9533 |
| B | UNKNOWN | 0.0000 |
| C | UNKNOWN | 0.0133 |
| D | FALSE | 0.8333 |
| E | UNKNOWN | 0.0300 |
| F | TRUE | 1.0000 |
| G | FALSE | 0.9933 |
| H | UNKNOWN | 0.0000 |

## 混淆矩阵

| Gold \ Pred | TRUE | FALSE | UNKNOWN | invalid |
|---|---:|---:|---:|---:|
| TRUE | 586 | 14 | 0 | 0 |
| FALSE | 52 | 548 | 0 | 0 |
| UNKNOWN | 247 | 940 | 13 | 0 |

原始文件：`results/qwen35-9b-formal/`（metrics / scored / predictions / confusion）。

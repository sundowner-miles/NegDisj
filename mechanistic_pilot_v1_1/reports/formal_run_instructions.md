# 正式运行说明

本次没有执行下面的命令。

## 启动条件

只有用户明确说“开始正式运行”之后，才能去掉 `scripts/run_experiment.sh` 末尾的保护并真正加载权重。

当前脚本有两道拒绝：

1. 未设置 `MECHANISTIC_FORMAL_RUN=1` 时退出码 2。
2. 即使设置了该变量，脚本仍然退出码 2。这是准备阶段留下的锁。

准备阶段结束后，锁还在。不要为了试脚本而设置这个变量。

## 命令

在仓库根目录：

```bash
MECHANISTIC_FORMAL_RUN=1 bash mechanistic_pilot_v1_1/scripts/run_experiment.sh
```

现在运行它会退出，不会加载模型。

## 正式运行时要做的事

一次只加载一个模型。顺序建议 4B、9B、27B。

生成配置已经写在 `config/models.yaml`：

- prompt v3.0，文件 `src/negpilot/v2eval/prompts/logical_reasoning_v3.txt`
- `do_sample=false`
- `max_new_tokens=8`
- greedy
- `enable_thinking=False`
- 4B/9B 通过 `apply_chat_template(..., enable_thinking=False)`
- 27B 通过 llama-server 的 `chat_template_kwargs.enable_thinking=false` 和 `--reasoning off`

4B 与 9B 的模板在关闭 thinking 之后仍会写出空的 `<think></think>`。第一个答案 token 的位置在这个空块之后。

Logit Lens、residual、attention 只对 4B 和 9B 尝试。27B 只做生成，不做内部状态提取。

保存 span 聚合，不保存完整 attention 张量。linear attention 层没有 attention 矩阵，不要填零冒充。

## 硬件

这次检查里 `nvidia-smi` 没有列出 GPU。正式运行前要先确认设备可见。

权重大小：

- 4B 目录 8.8GB，BF16
- 9B 目录 19GB，BF16
- 27B GGUF 16GB，Q4_K_M

激活若按 100 条、约 200 token、全部 32 层 residual、BF16 估计：

- 4B：约 3.1GB
- 9B：约 5.0GB

8 个 full-attention 层如果保存完整 attention，4B 大约再要 1GB。默认不要保存完整矩阵。三份权重不要同时放在一张卡上。

## 正式运行前仍要确认

- 4B/9B 实际走到的是 eager、SDPA 还是 Flash
- eager 是否真的返回 attention weights，以及它和默认实现的生成是否一致
- 空 think 块之后，第一个 token 用的是 `TRUE` 还是 `ĠTRUE`
- 27B 生成服务的端口和上下文长度

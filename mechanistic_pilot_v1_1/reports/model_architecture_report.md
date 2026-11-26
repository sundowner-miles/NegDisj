# 模型架构

本文件只记录静态配置和源码里看得到的接口。没有加载任何权重，也没有做前向。

本地目录与任务书里的 Instruct 名称不完全相同。配置使用实际目录。

## Qwen3.5-4B

- 路径：`/root/autodl-tmp/models/Qwen/Qwen3.5-4B`
- 目录大小：8.8GB
- 配置架构：`Qwen3_5ForConditionalGeneration`，文本 `qwen3_5_text`
- 计划精度：BF16，未量化
- 层数 32，hidden 2560，attention heads 16，KV heads 4，head dim 256
- 词表 248320，`tie_word_embeddings` 为 true
- LayerNorm：源码类 `Qwen3_5RMSNorm`，`rms_norm_eps` 1e-6
- 层类型：24 层 `linear_attention`，8 层 `full_attention`，下标 3、7、11、15、19、23、27、31
- 配置里的 `attn_implementation` 是 null。运行时实现标为 UNKNOWN
- 源码有 `eager_attention_forward`，作为 attention 接口的回退。未做前向，不能写成已经可用
- `output_hidden_states`：源码 `_can_record_outputs` 把 hidden states 记到 `Qwen3_5DecoderLayer`。decoder 返回的是残差更新后的 hidden state。未执行
- `output_attentions`：捕获目标是 `Qwen3_5Attention`。decoder 在 full attention 分支把权重返回值丢掉。linear attention 没有 softmax 矩阵。未执行
- residual hook：可以挂在 decoder 输出上。未执行
- tokenizer：已加载 `Qwen2Tokenizer`，没有加载权重

## Qwen3.5-9B

- 路径：`/root/autodl-tmp/models/Qwen/Qwen3.5-9B`
- 目录大小：19GB
- 与 4B 同架构、同层数、同 head 数、同 full-attention 下标
- hidden 4096
- `tie_word_embeddings` 为 false
- 其余接口状态与 4B 相同：源码里看得到，正式前向没有做
- tokenizer 已单独加载

## Qwen3.8-27B-UD-Q4_K_M

- 路径：`/root/autodl-tmp/models/Qwen/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf`
- 文件大小：16GB
- 后端：llama-server。没有旁边的 Hugging Face 模块
- GGUF 头里读到的静态字段：architecture `qwen35`，block_count 65，其中 1 层是 next-token prediction，embedding 5120，heads 24，KV heads 4，key/value length 256，`full_attention_interval` 4
- tokenizer 标记：`gpt2` / `qwen35`。词表在 GGUF 里面。准备阶段没有把词表读出来
- `file_type` 和权重 dtype：UNKNOWN。量化名称来自文件名 `UD-Q4_K_M`
- `output_hidden_states`、`output_attentions`、eager attention、residual hook：当前 llama-server 用法都不提供。标为不可用，不补造数据
- 一词生成仍然可以走 llama-server。机制提取不行

## 跨模型

hidden size 是 2560、4096、5120。正式比较只用归一化统计量。不比较 hidden 坐标，不比较 token id。

# Tokenizer 对齐

4B 与 9B 使用各自目录里的 Qwen2Tokenizer 和 chat template，`enable_thinking=False`。没有加载权重。
100 条样本 × 2 个模型 = 200 条对齐记录。
语义 span 全部落到 token 上的记录：200/200。
token 边界与字符边界完全重合的 span：500/2100。
其余 span 与相邻空格、括号或 UTF-8 字节共用 token。正式比较必须用 span id，不能把 token 下标当成语义边界。
4B 与 9B 的 chat template 在 `enable_thinking=False` 时仍写出空的 `<think></think>`。第一个答案 token 的位置在这个空块之后。
27B 只有 GGUF，词表嵌在权重文件里。准备阶段不读取该文件来做分词，因此 27B 没有 token 对齐结果。
跨模型比较使用语义角色，不比较 token id。
标签是否为单 token 见 `data/label_tokens_qwen35-4b.json` 和 `data/label_tokens_qwen35-9b.json`。

## 这次 100 条样本上的实际切分

4B 与 9B 的词表对这 100 条 prompt 给出了相同的 span token id。这只是这次文本上的观察，比较时仍然按模型分开记录。

A 的 prompt 是 199 token，B 是 200 token。B 多出的是事实里的否定。

4B 上各角色的边界：

- 完全重合：A 的事实谓词 50 个、规则左谓词 100 个、查询谓词 100 个。合计每个模型 250 个，两个模型 500/2100。
- 否定 `¬` 落在带前导空格的 token `Ġ¬` 上，token 比字符多一个空格。
- 个体和左括号合成一个 token `(f`。
- 析取 `∨` 是两个 token。
- 规则右谓词带前导空格，例如 `ĠT`。

TRUE、FALSE、UNKNOWN 在无前缀和前导空格两种上下文里都是单 token，id 不同。前面再加换行时，换行单独成 token，标签本身仍是一个 token。正式 Logit Lens 要同时记录无空格和前导空格两套 id，不能把其中一套叫做完整答案概率。

OUTPUT 区的三个标签候选写在 `semantic_spans.jsonl` 里，字符位置为空。它们不在 prompt 内部。

## 27B

正式运行时用 llama-server 的模板和词表做了 100 条对齐，结果在 `data/tokenizer_alignment_qwen38-27b.jsonl` 和 `data/semantic_spans_qwen38-27b.jsonl`。

100/100 条的 prompt span 都落到了 token 上。A 是 199 token，B 是 200 token。析取号 `∨` 仍是两个字节 token。TRUE、FALSE、UNKNOWN 在无前缀和前导空格下都是单 token；换行另成一个 token。无前缀的三个 id 与 4B/9B 相同：19986、29362、49649。

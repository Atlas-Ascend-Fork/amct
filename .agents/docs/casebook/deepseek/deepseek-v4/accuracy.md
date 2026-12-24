# DeepSeek-V4 量化实践

本文介绍 DeepSeek-V4 的保守部署方案，以及 Attention、MoE 和 Cache 联合直转量化的激进实测方案。保守方案按目标硬件选择；benchmark 精度对应第 2 节的激进方案。

## 1. 保守方案：对齐推理部署配置

层名采用原始模型命名：`wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b` 分别对应推理说明中的 `q_a_proj`、`q_b_proj`、`kv_proj`、`o_a_proj`、`o_b_proj`。花括号表示分别列举这些层，不是 CLI 匹配表达式。

相关实现可以参考[DeepSeek-V4推理优化实践](https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek_v4/deepseek_v4_inference_guide.md)

### 1.1 Atlas-A3 Pod：INT8 / Hybrid INT8-INT4

INT8 方案推荐用于 DeepSeek-V4-Flash。Hybrid INT8-INT4 方案推荐用于 DeepSeek-V4-Pro，其区别是 routed experts 使用 INT4 权重，激活仍为 INT8。

| Layer name / 量化点位 | INT8 方案 | Hybrid INT8-INT4 方案 | 粒度与计算说明 |
| --- | --- | --- | --- |
| `layers.*.attn.wq_b` | A8W8，INT8 | A8W8，INT8 | W：静态 Per-Channel；A：动态 Per-Token |
| `layers.*.attn.{wq_a,wkv,wo_a}` | 不量化 | 不量化 | 保持浮点路径 |
| `layers.*.attn.wo_b` | A8W8，INT8 | A8W8，INT8 | W：静态 Per-Channel；A：动态 Per-Token |
| `layers.*.attn.indexer.wq_b` | A8W8，INT8 | A8W8，INT8 | W：静态 Per-Channel；A：动态 Per-Token |
| `layers.*.attn.indexer.weights_proj` | 不量化 | 不量化 | 保持浮点路径 |
| LI Query / Indexer Cache | A8C8，INT8 | A8C8，INT8 | 动态 Per-Token-Head；LI 矩阵乘使用 INT8 |
| KV Cache | C16，BF16 | C16，BF16 | BF16 存储与计算 |
| Compressor Linear | 不量化 | 不量化 | 保持浮点路径 |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A8W8，INT8 | A8W4，A 为 INT8、W 为 INT4 | W：静态 Per-Channel；A：动态 Per-Token |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | A8W8，INT8 | A8W8，INT8 | W：静态 Per-Channel；A：动态 Per-Token |
| `head` | 不量化 | 不量化 | 保持浮点路径 |

Compressor Linear 包括 `layers.*.attn.compressor.{wkv,wgate}` 和 Indexer 路径中的 `layers.*.attn.indexer.compressor.{wkv,wgate}`。

### 1.2 Ascend 950PR/DT：Hybrid MXFP8-MXFP4

该方案适用于 DeepSeek-V4-Flash / Pro。Linear 使用 MXFP 格式，routed experts 使用 MXFP4 权重与 MXFP8 激活；Cache 按各自的格式和粒度处理。

| Layer name / 量化点位 | Dtype | 粒度与计算说明 |
| --- | --- | --- |
| `layers.*.attn.{wq_a,wq_b,wkv}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `layers.*.attn.{wo_a,wo_b}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `layers.*.attn.indexer.wq_b` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `layers.*.attn.indexer.weights_proj` | 不量化 | 保持浮点路径 |
| LI Query / Indexer Cache | A8C8，FP8 | 动态 Per-Token-Head，FP32 scale；LI 矩阵乘使用 FP8 |
| KV Cache | C8，FP8 | 动态 Per-Group-64，E8M0 scale；存 8 bit、算 16 bit |
| Compressor Linear | 不量化 | 保持浮点路径 |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A8W4，A 为 MXFP8、W 为 MXFP4 | W / A：32 元素一组，E8M0 scale |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `head` | 不量化 | 保持浮点路径 |

LI 的 Per-Token-Head FP8、KV Cache 的 Per-Group-64 FP8 与 Linear 的 MXFP8 是不同的量化配置，部署时需分别配置。

### 1.3 Ascend 950PR/DT：Hybrid HiF8-MXFP8-MXFP4

该方案适用于 DeepSeek-V4-Flash / Pro。Attention 和 Compressor 的指定 Linear 使用 HiF8，MoE 保持上一节的 MXFP 混合格式。

| Layer name / 量化点位 | Dtype | 粒度与计算说明 |
| --- | --- | --- |
| `layers.*.attn.{wq_a,wq_b,wkv,wo_a,wo_b}` | A8W8，HiF8 | W：离线 Per-Channel；A：Per-Tensor；FP32 scale |
| `layers.*.attn.indexer.{wq_b,weights_proj}` | A8W8，HiF8 | W：离线 Per-Channel；A：Per-Tensor；FP32 scale |
| Compressor Linear：`wkv`、`wgate` | A8W8，HiF8 | W：离线 Per-Channel；A：Per-Tensor；FP32 scale |
| KV Cache、LI Query / Indexer Cache | 8 bit，HiF8 | LI 矩阵乘使用 HiF8；Cache 配置遵循对应推理算子 |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A8W4，A 为 MXFP8、W 为 MXFP4 | W / A：32 元素一组，E8M0 scale |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `head` | 不量化 | 保持浮点路径 |

## 2. 激进方案：Attention + MoE + Cache 直转量化

本方案采用 AMCT 直转量化。Attention Linear 使用 A8W8-MXFP8，MoE 的 routed experts 使用 A4W4-MXFP4，SWA、LI 和 Compressor Cache 使用 A8C8-MXFP8。shared experts 保持基线精度，不参与本次量化。

| Layer name / 量化点位 | Dtype | 粒度 / 量化方式 |
| --- | --- | --- |
| Attention Linear（Attn-Linear） | A8W8，MXFP8 | MXFP8 分组量化；直转 |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A4W4，MXFP4 | MXFP4 分组量化；直转 |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | 保持基线精度 | 不量化 |
| SWA Cache 及对应激活 | A8C8，MXFP8 | MXFP8 分组量化；直转 |
| LI Cache 及对应 Query | A8C8，MXFP8 | MXFP8 分组量化；直转 |
| Compressor Cache 及对应激活 | A8C8，MXFP8 | MXFP8 分组量化；直转 |

表中 Cache 为运行时量化点位。Compressor Cache 量化描述的是缓存及对应激活的格式，不等同于指定 Compressor Linear 的权重量化配置。本节按实测方案的模块范围展示 Attention Linear。

与保守部署方案相比，本次实测中 routed experts 的激活降为 4 bit，shared experts 保持基线精度；Cache 使用表中列出的 MXFP8 格式。

### Benchmark 精度

baseline 为同组实验的基线，表中保留各 benchmark 的原始分数。

| 量化方案 | MMLU-Pro | CMMLU | MATH500 | GPQA-Diamond | HumanEval+ | LiveCodeBench | LongBench_v2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 82.68 | 89.41 | 94.4 | 72.2 | 87.2 | 64.55 | 54.87 |
| **量化方案** | 82.41 | 89.21 | 93.8 | 73.23 | 87.2 | 64.55 | 54.76 |

其中，**量化方案**：Attention A8W8-MXFP8 + routed experts A4W4-MXFP4 + SWA / LI / Compressor A8C8-MXFP8（直转）

### 结果结论

相较同组 baseline，该激进直转方案在 MMLU-Pro、CMMLU、MATH500 和 LongBench_v2 上分别下降 0.27、0.20、0.60 和 0.11 个百分点，在 GPQA-Diamond 上提升 1.03 个百分点，HumanEval+ 和 LiveCodeBench 保持不变。整体结果表明，Attention、routed experts 和 Cache 联合量化后多数任务仍接近 baseline，但数学能力有小幅下降，GPQA-Diamond 有提升。该结果对应本节的激进量化范围，不能直接替代第 1 节面向部署的保守方案。是否采用该方案还需要结合目标业务精度要求和硬件收益判断。

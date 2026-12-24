# DeepSeek-V4.1 量化实践

本文介绍 DeepSeek-V4.1 的保守部署方案，以及 MoE routed experts A4W4-MXFP4 直转量化的激进实测方案。benchmark 精度对应第 2 节的激进方案。

相关实现可以参考[DeepSeek-V4.1-Flash CANN 优化实践](https://gitcode.com/cann/cann-recipes-infer/blob/master/docs/models/deepseek_v4_1/deepseek_v4.1_flash_cann_tech_report.md)

## 1. 保守方案：对齐推理部署配置

本节对齐 DeepSeek-V4.1-Flash 的推理部署配置：Linear 与 MoE 使用 MXFP 混合精度，Window KV、Compressed KV 与 Indexer Cache 分别使用不同的缓存格式。

层名采用原始模型命名，`wq_a`、`wq_b`、`wkv` 分别对应 Q_a、Q_b 和 KV 投影。花括号表示分别列举这些层，不是 CLI 匹配表达式。

### 1.1 Linear 与 MoE

| Layer name / 量化点位 | Dtype | 粒度与计算说明 |
| --- | --- | --- |
| `layers.*.attn.{wq_a,wq_b,wkv}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `layers.*.attn.indexer.wq_b` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale |
| `layers.*.attn.indexer.weights_proj` | BF16 | 不量化 |
| `layers.*.attn.indexer.wk` | BF16 | 不量化；后续 K 写入 Indexer Cache |
| `layers.*.attn.compressor.{wkv,wgate}` | BF16 | 不量化；压缩状态与归约计算保持浮点路径 |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A8W4，A 为 MXFP8、W 为 MXFP4 | W / A：32 元素一组，E8M0 scale；A8W4 伪量化计算，权重按 MXFP4 存储 |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | A8W8，MXFP8 | W / A：32 元素一组，E8M0 scale；全量化计算 |

该部署方案中未标注量化格式的 Linear 保持 BF16。Indexer Query 的量化发生在线性投影之后，与 `indexer.wq_b` 的权重量化配置分别说明。

### 1.2 Query、Cache 与 Engram

| Layer name / 量化点位 | Dtype | 粒度与计算说明 |
| --- | --- | --- |
| Window KV Cache：`win_cache` | C8，FP8 E4M3 | 32 元素一组，BF16 scale；`mxfp8_bf16` 模式 |
| LI Query | A4，MXFP4 | 动态分组量化，32 元素一组，E8M0 scale |
| Indexer Cache：`cmp_li_cache` | C4，MXFP4 | 32 元素一组；`li_scale_cache` 保存 E8M0 scale |
| Lightning Indexer 的 Q / K 矩阵乘 | A4，MXFP4 | 两个输入均为带 scale 的 MXFP4 |
| Compressed KV Cache：`cmp_cache` | C4，MXFP4 | 16 元素一组，BF16 scale；`mxfp4_bf16` 模式 |
| Engram 表 | FP8 存储 | 查询时按行反量化到 BF16 |

Cache 名称是运行时张量名，不是 checkpoint 权重层。Window KV 的 C8 仅表示缓存存储格式，不表示写回阶段存在独立的量化权重。Indexer Cache 与 Compressed KV Cache 虽然同为 C4，但分组大小及 scale 类型不同，不能互换配置。

`li_candidates` 和 `li_candidate_lengths` 是候选索引元数据，不属于 W / A / C 量化点位。

## 2. 激进方案：MoE A4W4-MXFP4 直转量化

本次实测方案为 `moe-w4a4@mxfp`，采用 AMCT 直转量化，仅对 MoE routed experts 使用 A4W4-MXFP4。shared experts 不参与量化，其余模块保持基线配置。

| Layer name / 量化点位 | Dtype | 粒度 / 量化方式 |
| --- | --- | --- |
| `layers.*.ffn.experts.*.{w1,w2,w3}` | A4W4，MXFP4 | MXFP4 分组量化；直转 |
| `layers.*.ffn.shared_experts.{w1,w2,w3}` | 保持基线精度 | 不量化 |
| Attention Linear、Compressor、Cache、Engram 等其余模块 | 保持基线配置 | 不纳入本次 MoE 直转量化范围 |

该实测方案独立于第 1 节的保守部署方案：routed experts 的权重和激活均使用 MXFP4，shared experts 保持基线精度。

### Benchmark 精度

baseline 为同组实验的基线，表中保留各 benchmark 的原始分数。

| 量化方案 | MMLU-Pro | CMMLU | MATH500 | GPQA-Diamond | HumanEval+ | LiveCodeBench | LongBench_v2(short) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 87.81 | 92.1 | 97.8 | 88.38 | 95.12 | 88.34 | 68.33 |
| moe-w4a4@mxfp（仅 routed experts，直转） | 87.6 | 92.19 | 96.8 | 87.88 | 94.51 | 88.53 | 68.33 |

### 结果结论

仅对 routed experts 使用 A4W4-MXFP4 直转量化后，MMLU-Pro、GPQA-Diamond 和 HumanEval+ 分别下降 0.21、0.50 和 0.61 个百分点，CMMLU 提升 0.09 个百分点，MATH500 下降 1.00 个百分点，LiveCodeBench 提升 0.19 个百分点，LongBench_v2 保持不变。整体结果接近 baseline，说明 routed experts 采用该低比特方案具有可行性，但数学和代码能力存在一定波动。是否采用该方案需要结合业务对 MATH500、HumanEval+ 等敏感指标的容忍度评估。

# 〈模型名及版本〉量化实践

> **速览**：〈用一句话说明量化方案、覆盖模块，以及关键指标相对基线的变化；尚未实测时填写评测状态。〉
>
> **触发信号**：〈填写可从 config 或 checkpoint 确认的特征，如专家数量、缓存格式，并说明哪些量化点位受其影响。〉在模型目录中查阅 L2 `../../structure-family-pitfalls.md` 的对应家族条目及 L1 `../../cross-model-pitfalls.md`。

## 量化方案（保守方案/激进方案）

〈填写方案名和量化方法，如直转或校准。说明相对本次实验基线改了哪些点位。〉

| 层名或量化点位 | 数据类型 | 粒度与量化方式 |
| --- | --- | --- |
| 〈本次量化的层〉 | 〈激活、权重各自的格式〉 | 〈量化粒度与算法〉 |
| 〈其余模块〉 | 〈基线精度〉 | 沿用基线配置 |

### Benchmark 精度

〈注明 baseline 的模型与精度。用同一评测设置填写原始分数，列名写实际 benchmark 或指标，缺测项标“未测”。〉

| 量化方案 | 〈Benchmark / 指标 A〉 | 〈Benchmark / 指标 B〉 |
| --- | --- | --- |
| baseline（〈基线配置〉） | 〈分数〉 | 〈分数〉 |
| 〈实测方案名及量化范围〉 | 〈分数〉 | 〈分数〉 |

## 示例

以 DeepSeek-V4 的一个 routed expert 为例，其 `w1` 投影使用以下配置。完整方案见 [DeepSeek-V4 量化实践](deepseek/deepseek-v4/accuracy.md) 第 2 节。

| 层名或量化点位 | 数据类型 | 粒度与量化方式 |
| --- | --- | --- |
| `layers.*.ffn.experts.*.w1` | A4W4，激活和权重均为 MXFP4 | MXFP4 分组量化，AMCT 直转 |

### Benchmark 精度

下表为 DeepSeek-V4 整模型的实测分数。联合直转方案对 Attention Linear 使用 A8W8-MXFP8，对 routed experts 使用 A4W4-MXFP4，对 SWA、LI 和 Compressor Cache 及对应激活使用 A8C8-MXFP8。shared experts 保持基线精度。

| 量化方案 | MMLU-Pro | CMMLU | MATH500 | GPQA-Diamond | HumanEval+ | LiveCodeBench | LongBench_v2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 82.68 | 89.41 | 94.4 | 72.2 | 87.2 | 64.55 | 54.87 |
| Attention + MoE + Cache 联合直转 | 82.41 | 89.21 | 93.8 | 73.23 | 87.2 | 64.55 | 54.76 |

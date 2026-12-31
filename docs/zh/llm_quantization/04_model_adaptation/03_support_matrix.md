# 模型支持矩阵

本文记录 AMCT LLM 模型适配、量化和部署能力的当前状态。模型进入注册表，不代表已经完成 BF16、PTQ 或部署验证。

本文中的代码路径均相对 AMCT 源码根目录。模型适配流程见 [适配器架构](01_overview.md) 和 [新模型接入](02_new_model.md)。

## 1. 状态定义

| 状态 | 含义 | 需要的证据 |
|---|---|---|
| `Registered` | `model_name` 已进入模型注册表 | 注册表路径和名称 |
| `Implemented` | 已有可调用的模型适配器 | 适配器源码和基本接口。 |

量化、PTQ 和部署能力在“能力明细”和具体验证记录中单独说明，不合并到模型状态字段。

## 2. 当前模型状态

下表根据当前模型注册表和已整理的验证记录填写。没有独立证据的项目不标记为已完成。

| `model_name` | 结构 | Registered | Implemented |
|---|---|---:|---:|
| `deepseek_v3_2` | MLA + DSA / MoE | ✅ | ✅ |
| `deepseek_v4` | MLA + Compressor + Indexer / MoE | ✅ | ✅ |
| `deepseek_v4_1` | MLA + Compressor + Indexer / MoE | ✅ (Tensorwise-Deploy-only) | ❌ |
| `longcat_lite` | 双 Attention / 双 MLP + Packed MoE | ✅ | ✅ |
| `longcat_next` | 双 Attention / 双 MLP + Packed MoE（含 `ngram_embeddings`） | ✅ | ✅ |
| `glm5` | MLA / MoE | ✅ | ✅ |
| `glm5_2` | MLA / MoE | ✅ | ✅ |
| `glm5_3` | MLA / MoE | ✅ (Tensorwise-Deploy-only) | ❌ |
| `hy_v3` | GQA / MoE | ✅ | ✅ |
| `qwen3` | GQA / Dense MLP | ✅ | ✅ |
| `qwen3_moe` | GQA / MoE | ✅ | ✅ |
| `qwen3_5` / `qwen3_6` | Linear Attention + Full Attention / Dense MLP | ✅ | ✅ |
| `qwen3_5_moe` / `qwen3_6_moe` | Linear Attention + Full Attention / MoE | ✅ | ✅ |
| `qwen3_next` | Linear Attention + Full Attention / MoE | ✅ | ✅ |
| `kimi_k3` | MLA + KDA / MoE | ✅ (Tensorwise-Deploy-only) | ❌ |
| `inkling2_mini` | 循环 Transformer | ✅ (Tensorwise-Deploy-only) | ❌ |

表格只表达注册和适配器实现状态，不表达量化或部署是否已经验证。

## 3. 能力明细

| 能力维度 | 记录内容 |
|---|---|
| 模型来源 | 模型仓库、revision、本地权重路径和权重格式 |
| 适配器 | 适配器源码路径、注册入口和 `model_name` |
| 模型结构 | Dense、MoE、混合 Attention、packed experts、shared expert 等 |
| 量化目标 | `attn-linear`、`mlp`、`moe`、`attn-cache` 或其他 |
| 数据类型 | 支持的 `quant_dtype` |
| 位宽配置 | 支持的 bit 配置和对应配置文件 |
| 算法 | 支持的 activation、weight、structure 算法 |
| 粒度 | `block`、`tensor` 或其他粒度 |
| BF16 | 是否完成原始模型和适配路径的 BF16 验证 |
| 校准提取 | 是否能完整生成目标层校准输入 |
| PTQ | 是否能生成、保存和回载 PTQ 参数 |
| 量化评估 | 是否能加载预期参数并得到可复现结果 |
| 部署导出 | 是否能生成完整部署权重、配置和索引 |
| 部署加载 | 目标推理环境是否能加载导出目录 |
| 生成推理 | 是否验证逐 token、cache 和生成路径 |
| 限制 | 未支持的结构、目标、粒度、平台或输入路径 |

## 4. 已有 Qwen3.5-9B 验证记录

每个模型至少记录模型结构、运行环境、量化目标、配置、校准与 PTQ 结果、量化评估结果、部署状态和未验证项，建议直接复制下方表格作为记录模板。

当前有一组 Qwen3.5-9B 的实际验证记录，不能代表所有 Qwen3.5 版本或所有部署场景。模型 revision、软件版本、设备、数据处理和运行环境不同，PPL 可能出现微小差异，历史结果比较时应保持评测口径一致：

| 项目 | 记录 |
|---|---|
| `model_name` | `qwen3_5` |
| 模型 | Qwen3.5-9B |
| 结构 | Linear Attention + Full Attention / Dense MLP |
| 设备 | Ascend 910 |
| CANN | 8.5.1 |
| Python | 3.12（本例实测） |
| 量化目标 | `attn-linear`、`mlp` |
| 量化配置 | MXFP A4W4 |
| 算法 | LWC + LET |
| 粒度 | `block` |
| 序列长度 | 4096 |
| 校准样本 | 128 |
| BF16 PPL | 8.2047（本例实测） |
| MXFP4 直转量化 PPL | 9.5725 |
| MXFP4（LWC + LET）量化 PPL | 8.7263 |

| Benchmark | BF16 | MXFP4 直转 | MXFP4（LWC + LET） |
|---|---:|---:|---:|
| MMLU-Pro | 78.7% | 68.36% | 74.3% |
| MATH-500 | 94% | 79% | 91.6% |
| LiveCodeBench | 58.39% | 31% | 46.64% |

| 验证项 | 结果 |
|---|---|
| BF16 评估 | 已验证 |
| 校准数据提取 | Attention 和 MLP 均完成 32 层 |
| PTQ | Attention 和 MLP 均完成 32 层参数优化 |
| 量化评估 | 已验证 |
| 部署导出 | 未验证；Deploy CLI 支持 `block` 和 `tensor` 两种粒度；本例仅列出模型适配范围，具体参数见部署指南 |

因此，`qwen3_5` 当前可标记为已实现；上述 Qwen3.5-9B 的 BF16、校准提取、PTQ 和量化评估结果只作为能力记录，不改变状态定义。不同环境下的实测 PPL 可能存在微小差异。

## 5. 证据记录与维护规则

每个状态或能力结论至少关联：

- AMCT 提交、注册表路径、适配器路径和配置；
- 模型名称、revision、权重格式和 tokenizer；
- Python、PyTorch、TorchNPU、CANN、驱动、固件和设备；
- 实际执行的完整命令及参数；
- 日志、PPL、参数文件、导出目录和加载结果；
- 验证范围、日期和未验证路径。

以下情况发生时更新矩阵：新增或移除注册模型、适配器或 wrapper 变化，以及模型结构或注册入口变化。量化目标、算法、位宽、粒度、PTQ 和部署验证结果更新“能力明细”或对应验证记录。

模型版本、源码提交、配置或硬件变化后，旧结果只能作为参考，不能自动沿用能力结论。

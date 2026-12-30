# AMCT 通用权重格式转换与 Tensorwise 低精权重部署设计总览

简体中文 | [English](./generic_weight_conversion_and_tensorwise_deploy_en.md)

> 本文从架构视角系统介绍 AMCT Tensorwise 低精度部署的唯一主通路：**「`--source_config` + `ConfigSourceLayout` 声明式源解析 → 模型无关 `Generic Conversion Graph` 格式转换 → `LlmDeployWorkflow` + `ShardWriter` 统一分片编排与静态自检」**。
>
> 配套详细参考：
>
> - 数值转换边、BFS 可达矩阵与快速通路：[格式转换路径与快速通路说明](format_conversion_paths.md)
> - 声明式源配置 Schema、官方模板复用与已验证模型矩阵：[`source_config.json` 与 `ConfigSourceLayout` 设计与编写指南](source_config_guide.md)

---

## 一、背景与概览

### 1.1 面临的核心挑战

随着开源大模型演进与昇腾 NPU 多代硬件并行，低精度模型部署正面临典型的 **$M \times N$ 组合爆炸** 问题：

- **源端（$M$ 系列异构模型与原生格式）**：不同开源模型不仅在模块命名、层结构（MLA / GQA / 线性注意力 / Engram / MTP）上各不相同，物理存储与原生精度也高度分化——既有标准 2-D `BF16`（如 `GLM-5.2`、`HY V3`、`Qwen3/3.5/3.6`）和 3-D 连续打包 Gated-MoE 专家（如 `Qwen3.5/3.6/4 MoE`），也有原生 `Block FP8`（`DeepSeek-V4/V4.1` 的 UE8M0 块缩放、`GLM-5.3-Flash` 的 F32 浮点块缩放）、`MXFP4`（`DeepSeek-V4/V4.1` 路由专家、`Kimi-K3` 的 `compressed-tensors` `.weight_packed`）以及交错行堆叠的 `NVFP4 / MXFP8`（`Inkling-2-Mini`）。
- **目标端（$N$ 代昇腾 NPU 与目标格式）**：不同代际硬件支持的低精度算子与 ABI 各有侧重——**Ascend A3** 侧重 `INT8`（及后续补齐的 `INT4`），**Ascend950** 同时支持 `INT8`（及后续 `INT4`）、`MXFP8`、`MXFP4`、`HiFloat8`（`W8A8_HIFP8`）及分层混合精度部署。

如果每接入一个新模型或一种新硬件格式，都在模型适配器内重写一遍“分片遍历 → 跨片读 scale → 解码/量化 → 写盘校验”，代码会迅速演变为难以维护的 $M \times N$ 烟囱式实现。

### 1.2 核心设计思路：$M \times N \rightarrow M + N$

AMCT 将 Tensorwise 低精权重部署拆解为三个职责正交的层次，把 $M \times N$ 的逐对适配收敛为 $M + N$：

1. **声明式源布局解析层（`--source_config` + `ConfigSourceLayout`）**：通过静态 v1 JSON 规则描述单个模型系列的物理存储（命名、专家切片、跨片辅助张量、格式元数据），统一翻译为标准逻辑权重视图，彻底消除逐模型手写 Python Layout 与自定义转换代码。
2. **通用格式转换图（`Generic Conversion Graph`）**：纯数值抽象，只关心“从什么 `WeightFormat` 转到什么 `WeightFormat`”，完全不感知模型结构与分片方式。
3. **统一部署编排与写片（`LlmDeployWorkflow` + `ShardWriter`）**：统一处理参数与目录校验、JSON 选层、模型成组约束、两阶段非目标张量透传、流式分片写出、源配置元数据清理与静态产物自检。

![AMCT 通用权重格式转换与 Tensorwise 部署全景](figures/generic-conversion-overview.svg)

### 1.3 当前能力与验证表现

目前仓内全部 Tensorwise 模型已统一收口至 **`--source_config` + `ConfigSourceLayout` + Generic Conversion** 唯一主路径，并在 Ascend950 实机上完成多系列真实大模型的字节级与端到端闭环验证：

- **覆盖规模与字节级一致性**：已覆盖 Qwen3 / Qwen3.5 / Qwen3.6（Dense 与 MoE）、HY V3（557 GiB / 99 分片）、GLM-5.3-Flash（`128×128` F32 Block FP8）、Inkling-2-Mini（交错行 NVFP4 + MXFP8 + 整模 BF16 反量化）及 DeepSeek-V4 / V4.1（UE8M0 Block FP8 + MXFP4 + MXFP8 Engram）共 **10 个真实大模型快照、21 组 CPU 量化方案、660 对分片 / 1,253,790 个张量**，跨版本逐片 A/B 全部 **0 差异** 且静态产物校验全过（详表见 [已验证可用模型与配套 `source_config.json` 矩阵](source_config_guide.md#已验证可用模型与配套-source_configjson-矩阵)）。
- **端到端 vLLM-Ascend 服务拉起与精度闭环**：基于统一主通路纯 CPU 导出的低精度权重，已在 Ascend950DT 上完成 **Qwen3.6-35B-A3B**（`98.00%`）、**HY V3 295B**（`96.80%`）、**DeepSeek-V4-Flash-0731**（`94.80%`，DSpark + FP8 KV）及 **DeepSeek-V4.1-Flash-1017 552B**（`97.00%`，DP8/TP1/EP8 + Engram CPU Offload + DSpark + Thinking）共 4 个代表模型的 `vllm-ascend` 服务四门探活与全量 500 题 `MATH-500` 评测，精度全部与历史基线持平或略优（详见 [端到端 vLLM-Ascend 服务与精度验收摘要](source_config_guide.md#端到端-vllm-ascend-服务与精度验收摘要ascend950dt)）。
- **性能与内存表现**：得益于快速直转边、受界句柄缓存与流式分块反量化，DeepSeek-V4.1 累计分片耗时由 `3,168s` 降至 `559s`（**5.6× 提速**），GLM-5.3-Flash 整模峰值 RSS 降低 **24%**。

### 1.4 快速上手：转换命令示例

统一入口只需同时传入 **`--source_config`**（描述源权重物理布局与格式）与 **`--quant_layers_config`**（描述目标选层与量化方案），INT8 / MXFP / BF16 导出均支持 `--device cpu` 零 NPU 显存运行：

```bash
# 示例 1：标准 BF16 3-D Packed MoE 模型（直接复用通用模板）→ INT8 W8A8
python3 -m amct_pytorch.deploy \
  --model /path/to/Qwen3.6-35B-A3B \
  --model_name qwen3_6_moe \
  --device cpu \
  --granularity tensor \
  --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6_moe/qwen3_6_moe_w8a8_int.json \
  --output_dir outputs/qwen36-w8a8-int

# 示例 2：原生低精度模型（Block FP8 + MXFP4 + MXFP8 Engram）→ Attn W8A8 + MoE W4A4 MXFP 混精
python3 -m amct_pytorch.deploy \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --model_name deepseek_v4_1 \
  --device cpu \
  --granularity tensor \
  --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json \
  --quant_layers_config amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_attn_w8a8_moe_w4a4_mxfp.json \
  --output_dir outputs/deepseek-v41-mxfp-mixed
```

导出完成后检查 `<output_dir>/deployment_validation.json` 中 `"status": "passed"` 即可确认索引、分片、dtype/shape 契约与元数据清理全部通过；纯 2-D BF16 模型（含 `Qwen3` Dense 与 `Hy3` 独立专家 MoE）将 `--source_config` 换为 `amct_pytorch/configs/deploy/common/source_standard_bf16.json` 即可直接复用。

---

## 二、通用格式转换 —— 单个 Linear 层视角

剥离整模分片和命名差异后，每一个待处理的逻辑 Linear 权重面临的都是同一个纯数学问题：**给定源数值格式、逻辑形状 `(R, C)` 与目标数值格式，如何以最少失真和最低开销完成转换？**

### 2.1 转换图的核心抽象

通用格式转换将这一问题建模为一个**有向图搜索问题**（`Generic Conversion Graph`，定义于 [weight_conversion_graph.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py)）：

- **节点（Node）= `WeightFormat`**：完整描述逻辑权重的元素编码、分块几何、scale 编码、打包方式与缩放公式，而不是简单用一个存储 dtype（如 `U8` / `F8_E4M3`）代替。
- **有向边（Edge）= `ConversionEdge`**：声明从源节点到目标节点的准入条件检查函数 `accepts(source_format, shape)` 与格式转换函数 `execute(payload, source_format, shape)`。
- **路径规划 = BFS 最短路径**：`shortest_weight_path(source, target, shape)` 在图上搜索合法的最短边序列，写入单权重任务 `WeightConversionJob.steps: tuple[str, ...]`。
- **执行 = 顺序流水线**：`execute_weight_conversion()` 按 `TensorRef` 读取原始载荷 `WeightPayload` 后，依次执行 `job.steps` 中每条转换边，最终按 `job.output` 契约强校验输出键、dtype 与 shape。

#### 示例：同一份权重的不同目标路径

以真实 DeepSeek-V4.1 快照中的 `layers.0.attn.wq_a.weight`（逻辑形状 `[1280, 5120]`，源格式 `Block FP8 · 32×32 · UE8M0`）为例：

- **目标为 `MXFP8`（`QuantSpec("mxfp", 8, 8)`）**：满足 `block_fp8_to_mxfp8` 准入条件（`E4M3` + `UE8M0` + `bk % 32 == 0`），BFS 选中 **1 跳无损直转** `("block_fp8_to_mxfp8",)`，保留 FP8 原码并复制展开指数 scale，零反量化误差。
- **目标为 `INT8`（`QuantSpec("int", 8, 8)`）**：无直接边，BFS 自动经 `BF16` 中枢规划出 **2 跳路径** `("to_bf16", "bf16_to_int8")`，先反量化还原 `BF16`，再执行 INT8 逐通道量化并输出 `.weight` / `.weight_scale` / `.weight_offset`。
- **若为 `GLM-5.3-Flash` 的 `Block FP8`（F32 浮点 scale）转 `MXFP8`**：不满足 `UE8M0` 条件，快速边 `accepts()` 返回 `False`，BFS 自动退化为 `("to_bf16", "bf16_to_mxfp8")`。

### 2.2 核心设计要点与详细路径索引

- **`BF16` 中枢与无损快速直转**：以 `BF16` 为中心枢纽，使 $S$ 种源格式与 $T$ 种目标格式只需维护 $S + T$ 条基础边；在此之上为热点格式对注册 2 条无损快速直转边（`block_fp8_to_mxfp8`、`mxfp4_to_mxfp8`），任意同格式默认走 0 跳原码透传（`steps == ()`）。
- **模型无关原则**：转换图内全部函数仅接收 `(WeightPayload, WeightFormat, logical_shape)`，不解析任何模型名、层号前缀、分片文件名或专家堆叠方式，可跨所有模型零修改复用。
- **单权重边与整模部署的边界**：单权重图具备转换边不自动等同于整模 CLI 开放。例如 `INT4` 已在转换图中实现 `bf16_to_int4` 边，但整模部署尚需对齐 `QUANT_SCHEMES` 注册、产物校验契约与下游推理 ABI，将在后续阶段补齐。

> 完整的有向转换图、全部注册边表、BFS 可达矩阵、快速通路无损原理及各目标格式输出张量契约，见 [格式转换路径与快速通路说明](format_conversion_paths.md)。

---

## 三、源权重配置化解析 —— `--source_config` + `ConfigSourceLayout`

转换图解决了“数值怎么转”，而 **`--source_config` + `ConfigSourceLayout`** 解决了“不同模型的物理权重在哪、怎么切、怎么解释”。

### 3.1 核心思想与数据结构关系

`ConfigSourceLayout` 的职责是将异构 checkpoint 中的物理张量按静态 JSON 规则“翻译”为 AMCT 公共框架可理解的标准逻辑投影（`LogicalProjection`）。

在数据结构设计上，[weight_conversion_types.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_types.py) 严格区分**规划期静态元数据**（不可变 frozen dataclass，仅由文件头构建、不占权重内存）与**执行期运行时张量载荷**（逐分片流式加载与释放）：

![Tensorwise Deploy 与通用格式转换核心数据结构关系图](figures/tensorwise_deploy_data_structures.svg)

### 3.2 核心数据结构职责说明

| 数据结构 | 所属阶段 | 核心职责与设计约束 |
| --- | --- | --- |
| **`TensorRef`** | 规划期 | 记录物理张量的 `shard`、`key`、`storage_dtype`、`storage_shape` 与可选切片 `selection`；支持在不读数据前提下推导切片后形状。 |
| **`WeightFormat`** | 规划期 | 完整刻画逻辑权重的数值与存储语义（`kind`、`element_encoding`、`block_shape`、`scale_encoding`、`packing`、`scale_rule`），作为转换图 Node。 |
| **`LogicalProjection`** | 规划期 | 源规则展开后的候选投影：给出规范化逻辑名、模块角色、主权重及辅助引用、可选预期形状与冲突标记 `problem`，将结构识别与严格校验解耦。 |
| **`WeightReadPlan`** | 规划期 | 经 `_read_plan()` 校验通过后的可执行读取计划：确认了 `source_format`、解包后的二维 `logical_shape` 及全部非空主/辅 `TensorRef`。 |
| **`SourceCheckpointPlan`** | 规划期 | 汇总源检查点的 `source_id`、全部有效 `weights`、阶段 1 合法未消费物理张量文件头 `passthrough_tensors` 与阻断性 `diagnostics`。 |
| **`QuantSpec`** | 规划期 | 来自部署 JSON 选层计划 `ResolvedDeployPlan.module_schemes` 的冻结规格三元组 `(quant_dtype, weight_bits, activation_bits)`。 |
| **`WeightConversionJob`** | 规划期 | 单个逻辑权重的自包含转换指令：绑定 `source`、`target_format`、`quant_spec`、有序边序列 `steps` 与输出契约 `output`。 |
| **`TensorOutput`** | 规划期 | 约定每个落盘张量的最终 `key`、`dtype` 与存储 `shape`，执行完毕后逐项强校验。 |
| **`WeightPayload`** | 执行期 | 转换边之间的运行时载体（`weight: Tensor` + 按角色索引的 `auxiliary` 字典），不包含任何模型或路径信息。 |
| **`ShardWriteResult`** | 执行期 | 写片完成后汇总的 `weight_map`、`quantized_modules` 与 `tensor_bytes`，用于核对计划一致性与刷新权重索引。 |

### 3.3 统一声明式配置取代逐模型 Python Layout

当前仓内已移除所有逐模型手写的 Python Layout 类与私有转换分支，全部 Tensorwise 部署模型统一通过必传 `--source_config` 交由公共解析器 [ConfigSourceLayout](../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) 解析。仓内 [amct_pytorch/configs/deploy/](../../amct_pytorch/configs/deploy/) 下已沉淀 **7 份官方正式源配置**（2 份通用 BF16 模板位于 `common/`，5 份专属模型 `source_config.json` 位于各模型目录），覆盖当前开源大模型的全部三类典型物理排布：

| 物理排布范式 | 代表官方源配置 | 覆盖模型系列 |
| --- | --- | --- |
| **范式 1 · 独立 2-D 权重（BF16 或原生低精度 + 跨片辅助键）** | `common/source_standard_bf16.json`、`glm/glm5_3/source_config.json`、`deepseek/deepseekv4/source_config.json`、`deepseek/deepseek4_1/source_config.json`、`kimi/kimi_k3/source_config.json` | `Qwen3/3.5/3.6` Dense、`HY V3`、`GLM-5.3-Flash`、`DeepSeek-V4 / V4.1`、`Kimi-K3` |
| **范式 2 · 3-D 连续打包 Gated-MoE 专家展开** | `common/source_standard_bf16_packed_moe.json` | `Qwen3.5-35B-A3B`、`Qwen3.6-35B-A3B` |
| **范式 3 · 3-D 交错行堆叠专家 + 多级辅助键 + 补充分片** | `inkling/inkling2_mini/source_config.json` | `Inkling-2-Mini`（`NVFP4` / `MXFP8` + `mtp.safetensors`） |

> 完整的 `ConfigSourceLayout` 三层透传防漏守卫、v1 Schema 协议规范、7 份模板复用决策与 10 条避坑指南，见 [`source_config.json` 与 `ConfigSourceLayout` 设计与编写指南](source_config_guide.md)。

### 3.4 典型模型实例解析

#### 实例 A：DeepSeek-V4.1 两层异构权重（`source_config.json → ConfigSourceLayout → SourceCheckpointPlan`）

以 DeepSeek-V4.1 的两个典型层为例，演示源扫描如何仅读取 `source_config.json` 与 SafeTensors 文件头构造物理 `TensorRef`，经 `ConfigSourceLayout` 与公共 `_read_plan()` 识别出完整的 `WeightFormat` 与 `WeightReadPlan`（第 4.1 节继续沿用这两层演示整模 `deploy_plan` 与 `WeightConversionJobs` 的构建）：

- **层 1（Attention 投影）**：`layers.0.attn.wq_a.weight`（`F8_E4M3`，`[1280, 5120]`）与配套 `.scale`（`F8_E8M0`，`[40, 160]`）；
- **层 2（路由专家投影）**：`layers.5.ffn.experts.0.w1.weight`（`I8` 打包 E2M1，`[2304, 2560]`）与配套 `.scale`（`F8_E8M0`，`[2304, 160]`）；
- **非目标物理张量**：`layers.0.attn_norm.weight`（1-D `BF16`，`[5120]`），用于对照说明透传分流。

![DeepSeek-V4.1 两层权重源解析过程图解](figures/deepseek-v41-source-parsing-example.svg)

```python
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import _read_plan
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP4,
    SourceCheckpointPlan,
    TensorRef,
    WeightFormat,
)

# 1) 声明式 source_config 规则（完整配置见 amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json）
layout = ConfigSourceLayout(
    {
        "version": 1,
        "weights": [
            {
                "pattern": "layers.*.attn.wq_a.weight",
                "role": "attention.sliding",
                "format": {"type": "block_fp8", "block_shape": [32, 32], "scale_encoding": "UE8M0"},
                "aux": {"block_scale": "{module}.scale"},
            },
            {
                "pattern": "layers.*.ffn.experts.*.w1.weight",
                "role": "routed_experts",
                "format": "mxfp4",
                "aux": {"block_scale": "{module}.scale"},
            },
        ],
    }
)

# 2) _read_tensor_headers() 仅读文件头构造物理 TensorRef（不加载权重数据）
tensors = {
    "layers.0.attn.wq_a.weight": TensorRef(
        "model-00003.safetensors", "layers.0.attn.wq_a.weight", "F8_E4M3", (1280, 5120)
    ),
    "layers.0.attn.wq_a.scale": TensorRef(
        "model-00003.safetensors", "layers.0.attn.wq_a.scale", "F8_E8M0", (40, 160)
    ),
    "layers.5.ffn.experts.0.w1.weight": TensorRef(
        "model-00008.safetensors", "layers.5.ffn.experts.0.w1.weight", "I8", (2304, 2560)
    ),
    "layers.5.ffn.experts.0.w1.scale": TensorRef(
        "model-00008.safetensors", "layers.5.ffn.experts.0.w1.scale", "F8_E8M0", (2304, 160)
    ),
    "layers.0.attn_norm.weight": TensorRef(
        "model-00003.safetensors", "layers.0.attn_norm.weight", "BF16", (5120,)
    ),
}

# 3) ConfigSourceLayout 匹配规则、配对 .scale → 产出 LogicalProjection（1-D attn_norm 自动跳过）
projections = list(layout.iter_full_projections({}, tensors))

# 4) 公共 _read_plan() 校验 dtype、解包逻辑形状与 scale 网格 → 生成已校验 WeightReadPlan
weights = {proj.logical_name: _read_plan(proj) for proj in projections}
source_checkpoint = SourceCheckpointPlan("demo-source-id", weights, diagnostics={})

attn_read = source_checkpoint.weights["layers.0.attn.wq_a.weight"]
assert attn_read.logical_shape == (1280, 5120)
assert attn_read.source_format == WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0")
assert attn_read.auxiliary["block_scale"].key == "layers.0.attn.wq_a.scale"

expert_read = source_checkpoint.weights["layers.5.ffn.experts.0.w1.weight"]
assert expert_read.logical_shape == (2304, 5120)  # low_nibble_first 物理列宽 2560 × 2
assert expert_read.source_format == MXFP4         # E2M1 · 1×32 · UE8M0 · low_nibble_first
assert expert_read.auxiliary["block_scale"].key == "layers.5.ffn.experts.0.w1.scale"
```

#### 实例 B：3-D Packed Gated-MoE 声明式展开（`common/source_standard_bf16_packed_moe.json`）

在 `Qwen3.5/3.6/4 MoE` 中，一层全部路由专家被打包为两个 3-D `BF16` 物理张量 `*.mlp.experts.gate_up_proj`（`[E, 2*I, H]`）与 `*.mlp.experts.down_proj`（`[E, H, I]`）。通过 [common/source_standard_bf16_packed_moe.json](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) 中的 `layout.expert_axis = 0` 与 `split = {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "contiguous"}`，`ConfigSourceLayout` 自动为每个专家 `e` 产出 3 个带 `selection` 切片的 `LogicalProjection`：

- `...experts.{e}.gate_proj.weight` → `selection=(e, slice(0, I), slice(None))`
- `...experts.{e}.up_proj.weight` → `selection=(e, slice(I, None), slice(None))`
- `...experts.{e}.down_proj.weight` → `selection=(e, slice(None), slice(None))`

当某专家被选中量化时，Job 读出切片执行目标量化；**即使某专家未被选中量化，也保留 0 跳 `WeightConversionJob` 完成切片改名写出独立 2-D `BF16`**，原 3-D 物理键被消费、不会误入 `passthrough_map`。

#### 附：DeepSeek-V4.1 整模五类权重统一归属速查

以 DeepSeek-V4.1 的 MXFP 混精场景为例，同一模型内五类异构权重经 `ConfigSourceLayout` 解析后均统一到同一套 Job / 透传语义中：

| 模块示例 | 源物理存储与依赖 | `ConfigSourceLayout` 产出 | 规划后的执行路径与落盘结果 |
| --- | --- | --- | --- |
| `layers.0.attn.wq_a` | `F8_E4M3` + 跨片 `UE8M0` `.scale`（32×32） | `WeightReadPlan`（`Block FP8`） | 选中 MXFP8 → **`block_fp8_to_mxfp8`**（1 跳无损快速直转） |
| `layers.5.ffn.experts.0.w1` | `I8` 打包 E2M1 + `UE8M0` `.scale`（1×32） | `WeightReadPlan`（`MXFP4`） | 选中 MXFP4 → **`steps=()`**（0 跳原码保留）；选 MXFP8 → **`mxfp4_to_mxfp8`** |
| `mtp.0.ffn.experts.0.w1` | `MXFP4`（MTP 被 ignore） | `WeightReadPlan`（`MXFP4`） | 未选中 → **`to_bf16`**（解包还原 BF16，消费源 `.scale`） |
| `layers.1.engram.embed` | `F8_E4M3` + `1×32` `UE8M0` `.scale` | `WeightReadPlan`（`MXFP8`） | 未选中 → **`to_bf16`**（分块还原 BF16，标为 `FLOAT`） |
| `layers.0.attn_norm.weight` | 1-D `BF16` | 规则跳过，经守卫放行 | 进入 **`passthrough_map`**，按原键原样拷贝 |

---

## 四、端到端 Tensorwise Deploy 全流程

### 4.1 入口前置校验与四阶段执行流

在 [LlmDeployWorkflow](../../amct_pytorch/workflows/llm_deploy.py) 中，全部 Tensorwise 部署统一走单一主路径。进入四阶段转换前，工作流先由主流程单点完成前置把关：

- **参数与目录校验归一**：[prepare_deploy_args()](../../amct_pytorch/common/models/llm/common/deployment/deploy_selection.py) 统一拦截 Tensorwise 不支持的 4 项 PTQ 专属参数（`algos`、`attn_linear_param_dir`、`attn_cache_param_dir`、`moe_mlp_param_dir`）与非结构化规则，强制校验 `--source_config` 与 `--quant_layers_config` 合法性；`validate_deploy_output_dir()` 在创建目录前检查输出路径安全（避免指向输入模型目录或非法目标）。
- **无 NPU 后端 CPU 导出支持**：当 `--granularity tensor --device cpu` 时，通过 `seed_everything(seed, cpu_only=True)` 初始化随机种子，不触发 NPU 后端依赖，INT8 / MXFP / BF16 导出可在纯 CPU 环境直接运行。

随后通过四个阶段完成从源目录到可部署目录的整模转换：

![通用格式转换接入 Tensorwise Deployment 四阶段执行流](figures/tensorwise-four-stage-flow.svg)

1. **阶段 1 · 源扫描与三层守卫**：通过 `ConfigSourceLayout.from_json(source_config)` 加载规则并调用 `inspect_source_checkpoint()` 扫描文件头，生成 `SourceCheckpointPlan`（含 `weights`、阶段 1 合法未消费文件头 `passthrough_tensors` 与 `diagnostics`）；存在任何诊断错误立即阻断。
2. **阶段 2 · 统一选层与约束校验**：`build_logical_weight_map()` 排除已被消费的主/辅物理键并拆分逻辑选层映射；`build_tensor_deploy_plan()` 与 `validate_tensor_deploy_plan()` 结合 `--quant_layers_config` 及模型适配器声明的平台能力、候选模块、融合对与专家组约束生成唯一 `ResolvedDeployPlan`。同时记录 `_ConfiguredPlan`（锁定 `source_config` 路径、SHA256 与源权重索引），确保规划与执行期一致。
3. **阶段 3 · 单权重规划与两阶段透传分流**：`attach_weight_conversion_jobs()` 结合 `_can_passthrough_weight()` 将整模张量清晰分流：
   - **选中量化权重** → 搜索转换图绑定 `WeightConversionJob`（0/1/2 跳），计入 `quantized_modules`；
   - **未选中但需切片/解码的权重**（如未选中 Packed Expert、未选中 FP8/MXFP4/MTP/Engram）→ 绑定 `WeightConversionJob`（0 跳切片改名或 `to_bf16` 反解），输出独立 BF16；
   - **未选中恒等 2-D `BF16` / `FP32` 权重**（原键原形状、无切片与辅助依赖）→ **阶段 2 透传**直接并入 `ResolvedDeployPlan.passthrough_tensors`，免建无意义的 0 跳任务；
   - **非目标物理张量**（Norm / Bias / Conv / Token Embedding / 整数 buffer）→ **阶段 1 透传**原键拷贝，已被消费的源 `.scale` 自动丢弃。
4. **阶段 4 · 流式分片写出与静态闭环自检**：`write_converted_shards()` 按主权重所属分片依次执行转换、合并 `passthrough_map` 并原子落盘；收尾核对 `quantized_modules == selected_modules`，写入 `quant_model_description.json`，刷新 `model.safetensors.index.json`（含准确 `total_size`），调用 `strip_source_quantization_config()` 清理顶层及 `text_config` 中的源 `quantization_config` 与 `expert_dtype`，最后由 `validate_artifacts()` 输出 `deployment_validation.json`（核对量化契约、透传文件头 dtype/shape 及 MXFP `UE8M0` scale 不含保留码 `0xFF`，仅 `status == "passed"` 返回成功）。

#### 衔接 3.4 实例：从 `quant_config.json` 到 `deploy_plan` 与 `WeightConversionJobs`

承接 3.4 节构建好的 `source_checkpoint`（含 `layers.0.attn.wq_a`、`layers.5.ffn.experts.0.w1` 两层及非目标 `layers.0.attn_norm.weight`），假设用户输入如下混精 `quant_config.json`：

```json
{
  "quant_layers": [
    {"pattern": "layers.*.attn.wq_a", "quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
    {"pattern": "layers.*.ffn.experts.*.w1", "quant_dtype": "mxfp", "w_bits": 4, "a_bits": 4}
  ],
  "ignore_layers": ["mtp.*"]
}
```

工作流按以下四步完成 `deploy_plan` 与 `weight_conversion_jobs` 的构建：

![DeepSeek-V4.1 从量化配置到 DeployPlan 与 WeightConversionJobs 过程图解](figures/deepseek-v41-plan-jobs-example.svg)

```python
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    QuantSpec,
    get_quant_scheme,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP4,
    MXFP8,
)

# 1) load_deploy_selection() 解析上述 quant_config.json 得到 DeploySelection
selection = DeploySelection(
    quant_layers=(
        QuantLayerRule("layers.*.attn.wq_a", QuantSpec("mxfp", 8, 8)),
        QuantLayerRule("layers.*.ffn.experts.*.w1", QuantSpec("mxfp", 4, 4)),
    ),
    ignore_layers=("mtp.*",),
)

# 2) build_logical_weight_map() 拆分逻辑选层键与透传键（两条源 .scale 已消费，自动排除）
source_weight_map = {key: ref.shard for key, ref in tensors.items()}
selection_weight_map, passthrough_map = build_logical_weight_map(
    source_weight_map, source_checkpoint
)
assert passthrough_map == {"layers.0.attn_norm.weight": "model-00003.safetensors"}
assert "layers.0.attn.wq_a.scale" not in selection_weight_map

# 3) build_tensor_deploy_plan() 匹配规则并绑定 QUANT_SCHEMES 单例 → ResolvedDeployPlan
resolved_selection = build_tensor_deploy_plan(
    selection_weight_map, selection, config={}, source_plan=source_checkpoint
)
assert (
    resolved_selection.module_schemes["layers.0.attn.wq_a"]
    is get_quant_scheme(QuantSpec("mxfp", 8, 8))
)
assert (
    resolved_selection.module_schemes["layers.5.ffn.experts.0.w1"]
    is get_quant_scheme(QuantSpec("mxfp", 4, 4))
)

# 4) attach_weight_conversion_jobs() 逐逻辑权重搜索 Generic Conversion Graph → 绑定 Jobs
deploy_plan = attach_weight_conversion_jobs(resolved_selection, source_checkpoint)

# Attention 层：Block FP8(32×32 UE8M0) → MXFP8，命中 1 跳无损快速直转
job_attn = deploy_plan.weight_conversion_jobs["layers.0.attn.wq_a.weight"]
assert job_attn.target_format == MXFP8
assert job_attn.steps == ("block_fp8_to_mxfp8",)
assert job_attn.output["weight"].dtype == "F8_E4M3"
assert job_attn.output["block_scale"].shape == (1280, 160)

# 路由专家层：MXFP4 → MXFP4，命中 0 跳原码保留
job_expert = deploy_plan.weight_conversion_jobs["layers.5.ffn.experts.0.w1.weight"]
assert job_expert.target_format == MXFP4
assert job_expert.steps == ()
assert job_expert.output["weight"].dtype == "U8"
assert job_expert.output["weight"].shape == (2304, 2560)
```

> **不同目标配置下的自动切边**：若将上述配置中路由专家的目标改为 `QuantSpec("mxfp", 8, 8)`，`job_expert.steps` 自动切换为 `("mxfp4_to_mxfp8",)`（1 跳精确扩位）；若改为 `QuantSpec("int", 8, 8)`，则自动规划为 `("to_bf16", "bf16_to_int8")`（2 跳标准低精量化），无需修改任何模型侧代码。

### 4.2 关键工程设计与受控特殊能力

在保证架构简洁的同时，实现层重点解决了大参数量（数百 GiB、十万级张量）整模转换的**内存上限、I/O 吞吐与落盘安全性**问题：

- **规划期零权重内存（Header-Only Inspection）**：扫描阶段仅读 `source_config.json`、`config.json`、索引及 SafeTensors 文件头，500+ GiB 模型可在秒级完成全量格式、形状、scale 网格与三层透传守卫核验，坏输入在写第一个字节前即暴露。
- **受界分片句柄缓存（`MAX_OPEN_SHARDS = 16`）**：[shard_writer.py](../../amct_pytorch/common/models/llm/common/deployment/shard_writer.py) 中的 `convert_and_write_shard()` 写每个分片时常驻打开当前主分片及最多 15 个跨片依赖分片句柄，既避免反复解析 SafeTensors JSON 头，又防止超大模型耗尽文件描述符；纯 scale 分片若无输出张量则自动跳过不写空文件。
- **超大表分块反量化与 256 项 LUT 解包**：`to_bf16` 对 Engram 等超大权重按完整分块行流式切分（单块 FP32 中间张量预算控制在 ~64 MiB 内），防止主机内存尖峰；`unpack_mxfloat4_to_fp32()` 使用 256 项查表一次展开两个 E2M1 值，避免临时内存膨胀并精确保留 `0x8 → -0.0` 符号位。
- **逐片原子落盘与产物校验**：每个输出分片先写入隐藏临时文件 `.xxx.tmp` 再 `os.replace()` 原子替换；收尾阶段由 `validate_artifacts()` 按头信息校验全部分片键集合、索引映射、dtype/shape、透传头一致性和 `UE8M0` 非 `0xFF` 约束。
- **主通路内显式收敛的受控特例**（所有特例均不破坏统一主路径，仅以显式策略钩子挂载于 `LlmDeployWorkflow` 与 `attach_weight_conversion_jobs()`）：
  - **`Inkling-2-Mini` 整模 BF16 反量化模式**：当配置声明 `dequantize_to_bf16` 时，通过 `prepare_configured_bf16_plan()` 构造空量化选层计划并跳过 `quant_model_description.json`，复用同一套 `ConfigSourceLayout` + `attach_weight_conversion_jobs()` + `write_converted_shards()` 将原生 NVFP4 / MXFP8 权重全量反量化导出为 BF16（仅导出主索引内分片，不导出补充分片 `mtp.safetensors`），收尾由 `validate_bf16_export()` 完成产物校验。
  - **同格式显式重排（`requantize_formats`）**：如 `Inkling-2-Mini` 声明 `requantize_formats=(MXFP8,)`，当源与目标同为 `MXFP8` 时，不走 0 跳原码透传，而是经主流程路由为 `to_bf16 → bf16_to_mxfp8` 重数量化，以满足下游推理框架对 MXFP8 权重分布与布局的约束。
  - **DeepSeek `HiFP8` 特殊处理**（封装于 [deepseek_deploy_common.py](../../amct_pytorch/common/models/llm/deepseek/deepseek_deploy_common.py)，受下游推理框架约束且不支持与其他 `quant_dtype` 混精）：
    - **分组 scale（`hifp8_groups`）**：针对 DeepSeek V4 / V4.1 的 `*.attn.wo_a` 投影，按 `config.json` 中 `o_groups` × `o_lora_rank` 校验行数并执行分组 HiFP8 scale 计算（其余层默认单组）。
    - **未选中 MXFP4 专家导出精度（`unselected_mxfp4_format`）**：在 HiFP8 方案且默认 dtype 为 `float32` 时，未被选中量化的原生 `MXFP4` 路由专家经内部 `mxfp4_to_fp32` 边反解为 `FP32` 输出（非 HiFP8 方案或默认 `bfloat16` 时仍统一回退 `BF16`）。

### 4.3 新模型接入成本对比与标准化流程

| 新模型类型 | 旧方式（逐模型编写 Layout 与转换钩子） | 现行统一主路径（`--source_config` + Generic Conversion） |
| --- | --- | --- |
| **标准 BF16 / 3-D Packed Gated-MoE 模型** | 需维护分支导出逻辑、打包展开与分片/索引刷新 | **0 行 Layout 代码、0 行转换代码**；直接复用官方 `common/source_standard_bf16.json` 或 `common/source_standard_bf16_packed_moe.json`，仅补齐轻量模型注册与选层约束 |
| **新型低精度开源模型**（已有数值格式） | 需重写数百至上千行 Layout、跨片读 scale、解码量化与写片校验代码 | **仅编写声明式 `source_config.json`** + 轻量 Deploy-Only 模型注册（候选模块与成组约束）；跨片读数、转换图、写片、索引与校验全部零代码复用 |
| **新增硬件目标格式 / 快速直转** | 需逐模型改造每个 converter 分支 | 仅在转换图新增 1 个 Node/Edge 与输出契约，所有已接入模型统一受益 |

**新模型接入 4 步闭环**：

1. **源证据盘点**：固定模型快照，核对 `config.json`、权重索引、真实 SafeTensors 文件头及官方 `modeling` / 下游推理加载代码。
2. **复用或编写 `source_config.json`**：按 [source_config_guide.md](source_config_guide.md) 优先复用官方模板，或参考最相近模板在测试目录编写新规则。
3. **离线全量扫描与抽样转换验收**：调用 `inspect_source_checkpoint(root, layout_adapter=ConfigSourceLayout.from_json(path))` 核对全量零诊断、独立预期逻辑键零差异及缺层/错位反例，再用 `plan_weight_conversion()` / `execute_weight_conversion()` 与合成单测完成抽样数值与字节比对。
4. **Deploy-Only 注册与整模验收**：在模型适配器中提供 `get_deploy_capabilities()` / `get_deploy_candidates()` / `validate_deploy_selection()` / `validate_deploy_quant_specs()`（参考 [glm5_3.py](../../amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py) / [kimi_k3.py](../../amct_pytorch/common/models/llm/kimi/kimi_k3/kimi_k3.py)），完成整模导出与 `deployment_validation.json`（`status == "passed"`）验收后将 `source_config.json` 迁入官方配置目录。

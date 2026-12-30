# AMCT 通用权重格式转换路径与快速通路说明

简体中文 | [English](./format_conversion_paths_en.md)

本文整理当前 AMCT 通用逐权重格式转换已注册的标准转换边、BFS 最短路径可达矩阵，以及 0 跳原码透传与 1 跳快速直接转换路径的准入条件和退化规则。端到端 Tensorwise 部署全流程见 [AMCT 通用权重格式转换与 Tensorwise 部署总览](generic_weight_conversion_and_tensorwise_deploy.md)，源权重格式声明与解析见 [`source_config.json` 配置与源布局解析指南](source_config_guide.md)。

![通用权重格式转换有向图](figures/format-conversion-graph.svg)

## 前置形状与格式约束（全局适用）

以下约束在规划阶段（`shortest_weight_path()` / `plan_weight_conversion()`）统一校验，不满足直接报错拒绝，下文各表格不再重复赘述：

- **MXFP 目标（`MXFP8` / `MXFP4`）**：逻辑输入列宽必须满足 `cols % 32 == 0`（适用所有以 MXFP 为目标的快速直接边与重数量化边）。
- **INT4 目标**：逻辑输出行数必须满足 `rows % 2 == 0`（AMCT INT4 沿输出行两两打包）。
- **INT8 / INT4 / HiFP8 方向**：当前仅支持作为转换目标输出，不支持作为源格式输入转换。
- **同格式 0 跳透传**：任意相同源/目标格式（含 `Block FP8 → Block FP8`、`NVFP4 → NVFP4` 等）均走 `0 跳` 原码透传，无需经过任何转换边。
- **FP32 源**：当前无出边，仅支持 `FP32 → FP32` 0 跳保留。

---

## 一、已注册的转换边

转换图在 [weight_conversion_graph.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py) 中静态注册，路径规划器按 BFS 选取满足源格式与形状约束的最短边序列：

| 边 ID | 源 → 目标 | 类别 | 核心准入条件 | 实现与复用接口 |
| --- | --- | --- | --- | --- |
| `block_fp8_to_mxfp8` | `Block FP8 → MXFP8` | **快速直转** | `F8_E4M3`、`UE8M0` 乘法缩放、`plain`、`bk % 32 == 0` | [convert_block_fp8_to_mxfp8()](../../amct_pytorch/common/models/llm/common/deployment/weight_direct_conversion.py)（原码保留 + scale 复制） |
| `mxfp4_to_mxfp8` | `MXFP4 → MXFP8` | **快速直转** | 源为标准 `MXFP4` | [convert_mxfp4_to_mxfp8()](../../amct_pytorch/common/models/llm/common/deployment/weight_direct_conversion.py)（E2M1 精确扩位 + 沿用 scale） |
| `mxfp4_to_fp32` | `MXFP4 → FP32` | 反量化（1 跳直达） | 源为标准 `MXFP4`（仅限 1 跳直达 `FP32`，不参与多跳链式转换；供 DeepSeek HiFP8 未选中 MXFP4 专家按 FP32 导出） | [dequantize_weight()](../../amct_pytorch/common/models/llm/common/deployment/weight_dequantization.py)（`dtype=torch.float32`） |
| `to_bf16` | `block_fp8 / mxfp4 / mxfp8 / nvfp4 → BF16` | 反量化 | 源为上述 4 类低精度格式之一 | [dequantize_weight()](../../amct_pytorch/common/models/llm/common/deployment/weight_dequantization.py)（FP32 统一解码缩放转 BF16） |
| `bf16_to_mxfp4` | `BF16 → MXFP4` | 重数量化 | 源为 `BF16` | [QuantDequantMx(bits=4).export_deploy()](../../amct_pytorch/quantization/dtypes/mxfp.py) |
| `bf16_to_mxfp8` | `BF16 → MXFP8` | 重数量化 | 源为 `BF16` | [QuantDequantMx(bits=8).export_deploy()](../../amct_pytorch/quantization/dtypes/mxfp.py) |
| `bf16_to_int8` | `BF16 → INT8` | 重数量化 | 源为 `BF16` | [QuantDequantInt(bits=8).export_deploy()](../../amct_pytorch/quantization/dtypes/int.py) + [adapt_payload()](../../amct_pytorch/common/models/llm/common/deployment/deploy_export.py) |
| `bf16_to_int4` | `BF16 → INT4` | 重数量化 | 源为 `BF16` | [QuantDequantInt(bits=4).export_deploy()](../../amct_pytorch/quantization/dtypes/int.py) |
| `bf16_to_hifp8` | `BF16 → HiFP8` | 重数量化 | 源为 `BF16`（需原生 `torch_npu.hifloat8`） | [hif8_pack()](../../amct_pytorch/quantization/dtypes/hifp_impl.py) |

---

## 二、实际可达的源 → 目标转换矩阵（BFS 最短路径）

> - **符号说明**：`0 跳` 表示同格式原码透传（`steps = ()`）；`—` 表示当前无可达路径；`A → B` 表示 2 跳序列 `("A", "B")`。目标为 `MXFP8` / `MXFP4` 或 `INT4` 时须满足文首对齐约束。
> - **补充说明**：下表 `Block FP8 (UE8M0)` 指满足 `E4M3` + `UE8M0` 乘法缩放 + `bk % 32 == 0` 的快照（如 DeepSeek V4.1 Flash 的 `32×32`、DeepSeek V4 Flash/Pro 的 `128×128`）；其余浮点 scale（如 GLM-5.3 的 F32 `.weight_scale_inv`）或非 32 倍数块宽归入 `Block FP8 (浮点/非对齐)`。`INT8` / `INT4` / `HiFP8` 当前仅支持输出目标，不作为源格式行。

| 源 \ 目标 | `BF16` | `FP32` | `MXFP8` | `MXFP4` | `INT8` | `INT4` | `HiFP8` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`BF16`** | `0 跳` | — | `bf16_to_mxfp8` | `bf16_to_mxfp4` | `bf16_to_int8` | `bf16_to_int4` | `bf16_to_hifp8` |
| **`FP32`** | — | `0 跳` | — | — | — | — | — |
| **`Block FP8 (UE8M0)`** | `to_bf16` | — | **`block_fp8_to_mxfp8`** | `to_bf16 → bf16_to_mxfp4` | `to_bf16 → bf16_to_int8` | `to_bf16 → bf16_to_int4` | `to_bf16 → bf16_to_hifp8` |
| **`Block FP8 (浮点/非对齐)`** | `to_bf16` | — | `to_bf16 → bf16_to_mxfp8` | `to_bf16 → bf16_to_mxfp4` | `to_bf16 → bf16_to_int8` | `to_bf16 → bf16_to_int4` | `to_bf16 → bf16_to_hifp8` |
| **`MXFP4`** | `to_bf16` | `mxfp4_to_fp32` | **`mxfp4_to_mxfp8`** | `0 跳` | `to_bf16 → bf16_to_int8` | `to_bf16 → bf16_to_int4` | `to_bf16 → bf16_to_hifp8` |
| **`MXFP8`** | `to_bf16` | — | `0 跳` | `to_bf16 → bf16_to_mxfp4` | `to_bf16 → bf16_to_int8` | `to_bf16 → bf16_to_int4` | `to_bf16 → bf16_to_hifp8` |
| **`NVFP4`** | `to_bf16` | — | `to_bf16 → bf16_to_mxfp8` | `to_bf16 → bf16_to_mxfp4` | `to_bf16 → bf16_to_int8` | `to_bf16 → bf16_to_int4` | `to_bf16 → bf16_to_hifp8` |

### DeepSeek-V4.1 Engram Embedding

`layers.*.engram.embed.weight` 的 FP8 表按每行连续 32 个元素共享一个 UE8M0 scale，形状为 `(R, C)` 的权重对应 `(R, C/32)` 的 `.scale`。`ConfigSourceLayout`（经 `source_config.json`）将其声明为已有的 `MXFP8`。普通 Attention 仍采用配置声明的 `32×32` 分块。Engram Embedding 不参与目标量化，导出时通过 `to_bf16` 消费源 scale，保留原权重键并标记为 `FLOAT`。原生 BF16 表直接保留。

通用 `to_bf16` 按完整的分块行切分大权重，每次最多处理约 1,678 万个补齐后的逻辑元素，至少处理一个分块行。单个稠密 FP32 中间张量通常不超过 64 MiB。此预算不包含最终 BF16 权重和同分片其他张量，写出完整分片仍需足够的主机内存。

## 三、快速转换路径说明

通用转换优先走**无需反量化与重数量化**的快速通路，避免二次舍入误差并显著减少计算开销。

### 1. 0 跳原码透传（`steps = ()`）

整模部署先完成 JSON 选层。未选中的恒等权重（原键、原形状保持不变，且无切片或辅助引用的二维 BF16/FP32 权重）直接并入透传集合按物理分片复制，不创建 0 跳转换任务；写盘时使用 `attach_weight_conversion_jobs()` 返回的 `plan.passthrough_map`，因为选层前的映射尚未包含这些权重。Packed Expert 拆分和控制器改名仍需执行 0 跳任务。

- **触发条件**：`source_format == target_format`（`WeightFormat` 全部字段完全一致），且未被模型显式声明强制重数量化（如 `requantize_formats=(MXFP8,)` 可显式退化为 `to_bf16 → bf16_to_mxfp8` 以满足下游重排需求）。
- **行为**：跳过数值转换边，直接按 `TensorRef` 读取原始切片并完成必要的存储容器规范化（MXFP4 将 `I8/U8` 统一视图为 `U8`；MXFP4/MXFP8 校验 `UE8M0` scale 不含保留码 `0xff` 并输出 `U8`），随后按输出契约校验 dtype 与 shape。
- **典型场景**：`BF16 → BF16`、`FP32 → FP32`、`MXFP4 → MXFP4`（如 Kimi-K3 原生路由专家透传）、`MXFP8 → MXFP8`。

### 2. 快速路径一：`block_fp8_to_mxfp8`（复制 scale，保留 FP8 原码）

- **适用通路**：原生 UE8M0 `Block FP8`（例如 DeepSeek V4.1 Flash 的 `32×32`、DeepSeek V4 Flash/Pro 的 `128×128` Attention / FFN 权重）直转 `MXFP8`。
- **无损原理**：源与目标元素编码均为 `F8_E4M3`、scale 均为 `UE8M0` 乘法缩放；当 `bk % 32 == 0` 时，每个目标 `1×32` 组完整落在单个源 `br×bk` 块内，直接继承对应源块指数码即可，无需反量化或重算 scale。
- **执行步骤**：校验 `UE8M0` 非 `0xff` → `block_scale` 沿行重复 `br` 次、沿列重复 `bk // 32` 次并裁剪至 `(R, C/32)`（兼容尾块）→ 主权重 `F8_E4M3` 原码直通。
- **自动退化**：若源使用浮点 scale、非乘法规则或 `bk % 32 != 0`（如 `32×48`），`_can_duplicate_fp8_scale()` 返回 `False`，BFS 自动退化为 `to_bf16 → bf16_to_mxfp8`。

### 3. 快速路径二：`mxfp4_to_mxfp8`（精确扩位，保留 UE8M0 scale）

- **适用通路**：原生 `MXFP4`（例如 DeepSeek V4.1 Flash 路由专家权重）直转 `MXFP8`。
- **无损原理**：两者共享 `(1, 32)` 分组几何和 `UE8M0` scale；E2M1 的全部 16 个取值（`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`）均可被 `F8_E4M3` 精确表示，扩位后反量化 FP32 数值完全一致且保留 `-0.0` 符号位。
- **执行步骤**：调用 `unpack_mxfloat4_to_fp32()` 解包为 FP32 → 转为 `torch.float8_e4m3fn` → 校验并沿用原 `UE8M0` `block_scale`。
- **对比说明**：`NVFP4`（`1×16` 块、E4M3 局部 scale + 外层 `amax / denominator`）与 `MXFP8` 几何及缩放语义不兼容，无法走快速边，须经 `to_bf16 → bf16_to_mxfp8`。

---

## 四、输出张量契约与未覆盖边界

设逻辑权重形状为 `(R, C)`，各目标格式输出契约如下：

| 目标格式 | 输出张量（键后缀 · dtype · shape） | 批量 `QuantSpec` |
| --- | --- | --- |
| **`BF16` / `FP32`** | `.weight` · `BF16` / `F32` · `(R, C)` | 未选中默认回退（`FP32` 保 `FP32`，其余回 `BF16`） |
| **`MXFP8`** | `.weight` · `F8_E4M3` · `(R, C)`<br/>`.weight_scale` · `U8` · `(R, C/32)` | `QuantSpec("mxfp", 8, 8)` |
| **`MXFP4`** | `.weight` · `U8` · `(R, C/2)`<br/>`.weight_scale` · `U8` · `(R, C/32)` | `QuantSpec("mxfp", 4, 8)` / `QuantSpec("mxfp", 4, 4)` |
| **`INT8`** | `.weight` · `I8` · `(R, C)`<br/>`.weight_scale` · `BF16` · `(R, 1)`<br/>`.weight_offset` · `BF16` · `(R, 1)` | `QuantSpec("int", 8, 8)`（对齐 `W8A8_DYNAMIC`） |
| **`INT4`** | `.weight` · `I8` · `(R/2, C)`<br/>`.weight_scale` · `U64` · `(R, 1)`<br/>`.weight_bias` · `F32` · `(R,)` | `QuantSpec("int", 4, *)`（单权重 API 支持；`QUANT_SCHEMES` 暂未注册 `int/W4`） |
| **`HiFP8`** | `.weight` · `U8` · `(R, C)`<br/>`.weight_scale` · `F32` · `(R, 1)` | `QuantSpec("hifp", 8, 8)`（对齐 `W8A8_HIFP8`，仅作目标不作源） |

当前未覆盖范围：

- `FP32` 权重量化出边（未选中时 0 跳保留 `FP32`，选中量化尚未定义直转或舍入策略）。
- `FP16` 源/目标、`HiFP8` 源反量化，以及以 `NVFP4` / `Block FP8` 为新量化目标的转换边。

# `source_config.json` 与 `ConfigSourceLayout` 设计与编写指南

简体中文 | [English](./source_config_guide_en.md)

> 本文系统说明 AMCT Tensorwise 部署如何通过声明式 **`--source_config` JSON + 公共解析器 `ConfigSourceLayout`** 解析多系列大模型的源权重物理结构与数值格式，提供完整的 v1 协议规范、7 份官方模板复用指南、高频避坑清单与已验证模型矩阵。
>
> 配套文档：[AMCT 通用权重格式转换与 Tensorwise 部署总览](generic_weight_conversion_and_tensorwise_deploy.md) · [格式转换路径与快速通路说明](format_conversion_paths.md)

`--source_config` 描述源 checkpoint 中的**物理键、数值格式、辅助张量与专家切片规则**；`--quant_layers_config` 描述**逻辑模块选层与目标量化方案**。两者职责正交、不可互换。**Tensorwise 部署（`--granularity tensor`）强制要求显式传入 `--source_config`**，统一经 `ConfigSourceLayout` + Generic Conversion 导出，不提供默认隐式路由或旧模型专属 Python Layout 回退。配置校验失败时直接阻断，须修正快照或规则后再执行。

---

## 一、`ConfigSourceLayout` 解析架构与校验机制

核心实现位于 [config_source_layout.py](../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) 与 [source_checkpoint.py](../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py)。解析全过程坚持**规划期零权重内存（Header-Only Inspection）**：仅读取 `source_config.json`、`config.json`、权重索引与各 `.safetensors` 文件头，不加载任何权重张量数据即可在秒级完成全量结构与格式核验。

![ConfigSourceLayout 声明式源权重解析与三层透传守卫](figures/source-config-layout-flow.svg)

解析分为四个阶段：

1. **配置加载与严格反序列化（`ConfigSourceLayout.from_json()`）**：
   - 使用 `object_pairs_hook=_unique` 禁止重复 JSON 键；所有顶层与规则字段做**严格白名单校验**，出现未定义字段、非法类型或越界参数立即报错。
   - 同步计算原始文件字节的 `config_sha256`。整模部署时 `LlmDeployWorkflow` 通过 `_ConfiguredPlan` 将规划结果与 `source_config` 路径、SHA256 摘要及源索引绑定，防止规划后配置或索引发生漂移。
2. **物理键单归属匹配与展开（`match()` + `_Rule.expand()`）**：
   - **通配符秩过滤**：含 `*` / `?` / `[` 通配符的非堆叠规则只匹配 **2-D 张量**（自动跳过 1-D Norm/Bias、3-D Conv）；精确字面键则按字面命中后再校验秩。
   - **单归属约束**：禁止两条规则同时认领同一物理键，也禁止 `exclude` 与 `weights` 规则重叠。
   - **全量扫描严校验（`iter_full_projections()`）**：整模扫描（`full=True`）要求 `weights` 中的**每一个 pattern**、每一个 `exclude` 键以及每一个 `supplemental_shards` 补充分片均真实命中，杜绝静默漏配。
   - **辅助键唯一消费**：规则展开前预先锁定所有归属主键与 `exclude` 键，每个辅助张量（如 `.scale` / `.weight_scale_inv` / `.weight_scale`）仅允许被一条物理权重消费；若同模块存在未声明的残余 scale 伴随键（`SCALE_SUFFIXES`），直接报错。
3. **公共读计划校验（`_read_plan()`）**：
   - 校验主权重物理 dtype 与声明的 `format` 一致（如 `E2M1` 仅接受 `I8`/`U8`、`F8_E4M3` 仅接受 `F8_E4M3`）；
   - 按 `packing`（如 `low_nibble_first` 列宽翻倍）与 `selection` 切片解算真实 2-D `logical_shape`，核对可选 `shape` 断言以及 `block_scale` 网格形状；
   - 校验产出 `logical_name` 全局唯一，汇总为 `SourceCheckpointPlan.weights`。
4. **三层未消费透传防漏守卫（`_guard_unconsumed_passthrough()`）**：
   - 已被 `WeightReadPlan` 消费的主权重与辅助键绝不进入透传集合；对其余未消费物理张量按三层规则把关：
     - **守卫 1（孤儿辅助键拦截）**：拦截所有未消费的显式量化辅助后缀（`EXPLICIT_QUANT_AUX_SUFFIXES`）及存在配对权重的伴随后缀（`PAIRED_QUANT_AUX_SUFFIXES`），防止源低精度 scale 残留到产物目录；
     - **守卫 2（未消费低精度拦截）**：拦截所有未消费低精度 dtype（`LOW_PRECISION_DTYPES`，含 `F8_E4M3`、`F8_E8M0`、`I8`、`U8` 等），不限于 `.weight` 后缀，确保低精度参数不会静默漏转；
     - **守卫 3（合法高精度/buffer 放行）**：仅放行 `ALLOWED_PASSTHROUGH_DTYPES`（`BF16`、`F32`、`F16`、`BOOL`、`I16`、`I32`、`I64`）与 `exclude` 豁免的非 Linear 高精度键（`non_linear_weight_keys()`），将其源文件头登记到 `SourceCheckpointPlan.passthrough_tensors`，供后续产物校验精确比对 dtype 与 shape。

---

## 二、`source_config.json` 完整协议规范（v1 Schema）

### 2.1 顶层字段

| 字段 | 必填 | 类型 | 含义与硬约束 |
| --- | :---: | --- | --- |
| `version` | 是 | `int` | 协议版本号，当前固定为 `1`（严格 `type(v) is int`，布尔值非法）。 |
| `weights` | 是 | `list[object]` | 非空规则数组；每条规则将命中的物理张量映射为 1 个（普通 2-D）或多个（堆叠 3-D）`LogicalProjection`。 |
| `exclude` | 否 | `list[str]` | 唯一的**精确物理键**列表（禁止含 `*` / `?` / `[` 通配符），用于将特定非 Linear 浮点权重（如词嵌入 `embed.weight` / `embed_tokens.weight`）声明为合法透传并移出 `weights` 匹配范围。仅允许 `BF16` / `F32` / `F16` 且不得命中孤儿量化辅助后缀；全量扫描下每个排除键必须真实存在，且不得同时被 `weights` 命中。 |
| `supplemental_shards` | 否 | `list[str]` | 唯一的同目录本地 `.safetensors` 文件名列表（如 `["mtp.safetensors"]`，禁路径分隔符），用于声明主索引之外的补充分片。仅在全量扫描或无索引单分片扫描时自动纳入；全量扫描下声明的补充分片必须真实存在。 |

### 2.2 单条 `weights[]` 规则字段

| 字段 | 必填 | 类型 | 含义与硬约束 |
| --- | :---: | --- | --- |
| `pattern` | 是 | `str` \| `list[str]` | 物理键匹配模式（`fnmatchcase` 区分大小写，`*` 可跨 `.`，支持 `[0-9]` 字符类）。含通配符且非堆叠规则时仅匹配 **2-D 张量**；精确字面键按字面命中后校验秩。全量扫描要求数组内**每一个 pattern 至少命中 1 个键**，且禁止跨规则重复认领同一物理键。 |
| `role` | 是 | `str` | 逻辑模块角色标签（非空字符串），如 `linear`、`attention`、`mla`、`indexer`、`router`、`routed_experts`、`shared_experts`、`dense_ffn`、`vision`、`engram`、`other` 等。**关键语义**：以 `mtp`、`mtp.*` 或 `dspark.*` 开头的 `role` 会被选层器纳入 MTP 模块集合，直接参与 MTP 选层守门与日志统计。 |
| `format` | 是 | `str` \| `object` | 物理权重数值格式，详见 2.3 节。v1 每条规则只能声明单一确定格式（不支持 `when` 条件、候选格式数组或按 dtype 自动推断）。 |
| `name` | 否 | `str` | 产出的逻辑键名模板，默认 `"{key}"`。必须产出全局唯一逻辑键名，通常以 `.weight` 结尾以匹配选层与下游推理加载契约。可用占位符见 2.4 节。 |
| `layout` | 否 | `object` | 仅 3-D 堆叠专家权重 `[专家, 行, 列]` 填写。必填 `"expert_axis": 0`；可选 `"split": {"axis": 1, "parts": [...], "mode": "contiguous" \| "interleaved"}`，其中 `axis` 固定 `1`、`parts` 至少 2 个唯一字符串、`dims[1]` 须被 `len(parts)` 整除、`mode` 默认 `"contiguous"`（前后半区连续切分；`"interleaved"` 为步长交错行切分，如 `0::2` / `1::2`）。不支持任意轴、非等长分段或任意切片表达式。 |
| `shape` | 否 | `[int, int]` | 预期**解包并切片后的 2-D 逻辑形状** `[rows, cols]`（均为正整数）；填写后 `_read_plan()` 强校验实际逻辑形状与之完全一致。 |
| `aux` | 否 | `object` | 辅助量化张量绑定，键为辅助角色（`block_scale` / `amax` / `outer_scale_denominator`），值为字符串（等价于 `{"key": "<模板>", "select": "all"}`）或 `{"key": "<模板>", "select": "all" \| "same" \| "expert"}`。若 `format` 需要辅助张量则必填，否则必须省略。每个辅助物理键只允许被一条物理权重消费，允许跨分片。 |

### 2.3 `format` 取值与物理/辅助契约

| `format` 写法 | 适用物理 dtype | 支持 3-D `layout` | 必需 `aux` 角色 | 说明 |
| --- | --- | :---: | --- | --- |
| `"bf16"` | `BF16` | 是 | 无 | 标准 BF16 浮点矩阵或 3-D 堆叠专家。 |
| `"fp32"` | `F32` | 是 | 无 | 标准 FP32 浮点矩阵（通用转换图中 `FP32` 当前仅支持 0 跳保留，不可直接量化）。 |
| `"mxfp4"` | `I8` / `U8` | **否**（v1 限 2-D） | `block_scale`（`U8`/`F8_E8M0`，`1×32`） | `low_nibble_first` 每字节 2 个 E2M1，逻辑列数 = 存储列数 × 2，且须整除 32。 |
| `"mxfp8"` | `F8_E4M3` | 是 | `block_scale`（`U8`/`F8_E8M0`，`1×32`） | 逐行每 32 列共享 1 个 UE8M0 scale；逻辑列数须整除 32。 |
| `"nvfp4"` | `I8` / `U8` | 是 | `block_scale`（`F8_E4M3`，`1×16`）、`amax`（`F32`）、`outer_scale_denominator`（`F32`） | `low_nibble_first` 每字节 2 个 E2M1，反解公式 `q × block_scale × (amax / outer_scale_denominator)`；逻辑列数须整除 16。 |
| `{"type": "block_fp8", "block_shape": [bh, bw], "scale_encoding": "UE8M0" \| "float"}` | `F8_E4M3` | **否**（v1 限 2-D） | `block_scale`（`UE8M0` 为 `U8`/`F8_E8M0`；`float` 为 `BF16`/`F32`） | 块网格为 `[ceil(R / bh), ceil(C / bw)]`；`UE8M0` 常见 `32×32` / `128×128`，`float` 常见 `128×128`。 |

### 2.4 模板变量与 `aux.*.select` 语义

- **模板变量（用于 `name` 与 `aux.*.key` 字段，禁止格式说明符如 `{expert:02d}`）**：
  - **同时适用于 `name` 和 `aux.*.key`**：
    - `{key}`：原始完整物理键（如 `model.llm.layers.17.mlp.experts.w13_weight`）。
    - `{parent}`：`{key}` 去掉最后一段 `.xxx`（如 `model.llm.layers.17.mlp.experts`）；物理键不含 `.` 时报错。
    - `{module}`：仅当 `{key}` 以 `.weight_packed` 或 `.weight` 结尾时剥离该后缀；若不以两者结尾（如 `w13_weight`、`gate_up_proj`），使用 `{module}` 会直接报错。
  - **仅适用于 `name` 字段**（不可用于 `aux.*.key`）：
    - `{expert}`：仅声明 `layout` 时可用，取 `0 .. dims[0]-1`。
    - `{part}`：仅声明 `layout.split` 时可用，依次取 `split.parts` 中的分段名。
- **`aux.*.select` 固定绑定规则**：
  - 非堆叠（2-D）权重：全部辅助角色必须为 `"all"`（可直接简写为字符串）。
  - 堆叠（3-D）权重：`block_scale` **必须显式写 `"same"`**（要求存储形状前两维与主权重 `[E, R]` 一致，随专家与行切片同步切出）；`amax` **必须写 `"expert"`**（形状 `[E]`）；`outer_scale_denominator` 取 `"all"`（形状 `[1]`，可简写字符串）。

### 2.5 典型规则片段示例

```json
{
  "version": 1,
  "exclude": ["model.embed_tokens.weight"],
  "weights": [
    {
      "pattern": "layers.*.attn.wq_a.weight",
      "role": "attention",
      "format": {"type": "block_fp8", "block_shape": [32, 32], "scale_encoding": "UE8M0"},
      "aux": {"block_scale": "{module}.scale"}
    },
    {
      "pattern": "*.weight_packed",
      "role": "routed_experts",
      "name": "{module}.weight",
      "format": "mxfp4",
      "aux": {"block_scale": "{module}.weight_scale"}
    },
    {
      "pattern": "*.mlp.experts.gate_up_proj",
      "role": "routed_experts",
      "name": "{parent}.{expert}.{part}.weight",
      "format": "bf16",
      "layout": {"expert_axis": 0, "split": {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "contiguous"}}
    },
    {
      "pattern": "model.llm.layers.*.mlp.experts.w13_weight",
      "role": "routed_experts",
      "name": "{parent}.{expert}.{part}.weight",
      "format": "nvfp4",
      "layout": {"expert_axis": 0, "split": {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "interleaved"}},
      "aux": {
        "block_scale": {"key": "{key}_scale", "select": "same"},
        "amax": {"key": "{key}_amax", "select": "expert"},
        "outer_scale_denominator": "{key}_scale_2"
      }
    }
  ]
}
```

---

## 三、官方模板复用与新模型编写方法

仓内 `amct_pytorch/configs/deploy/` 下已沉淀 **7 份官方正式源配置**（2 份跨模型通用 BF16 模板位于 `common/`，5 份专属模型 `source_config.json` 位于各自模型目录下，与量化规则 JSON 同目录存放）。接入新模型快照时，先核查 `config.json`、量化 sidecar、权重索引、真实 SafeTensors 文件头及官方 `modeling` / 下游推理加载代码，再按四步决策：

### 3.1 四步决策流

1. **优先原样复用**：
   - 若所有二维 `.weight` 均为 `BF16`（含 Dense 与专家已独立存为 `experts.{e}.{gate,up,down}_proj.weight` 的 MoE，如 `Hy3`），直接复用 [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)。
   - 若为标准 BF16 + 3-D 连续堆叠门控专家（`*.mlp.experts.gate_up_proj` `[E, 2I, H]` 前半 gate / 后半 up + `*.mlp.experts.down_proj` `[E, H, I]`，即使混含 2-D 独立 MTP 专家如 `Qwen3.5-35B-A3B`），直接复用 [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json)。
2. **复制最接近的官方模板改造**：按「原生格式 + 物理排布 + Scale 后缀」从下表挑出最接近的模板，复制到测试目录调整键前缀、层号范围、`block_shape`、`exclude` 与可选 `shape`。
3. **验收通过后再迁入官方目录**：未通过实模逐片/整模验收的规则暂留在测试目录；验收通过后再迁入 `amct_pytorch/configs/deploy/<family>/<model>/source_config.json`，并在打包单测 [test_packaging.py](../../tests/unit_test/test_packaging.py) 中登记覆盖。
4. **超界即止**：若出现 v1 未支持的编码、非 `0/1` 堆叠轴、非等长切分或新缩放公式，停止硬套模板，先评审扩展公共协议与转换图。

### 3.2 七份官方模板速查对照

| 官方源配置（`amct_pytorch/configs/deploy/` 下） | 规则数 | 典型源结构特征 | 复用 / 参考场景 |
| --- | :---: | --- | --- |
| [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) | 1 | 全量 2-D `.weight` 为 `BF16`（含 Dense 与独立 2-D 专家 MoE） | **直接复用**：Qwen3 / Qwen3.5 / Qwen3.6 Dense、HY V3（`Hy3`）、标准 BF16 独立专家模型 |
| [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) | 3 | 2-D `BF16` + 3-D 连续堆叠 `*.mlp.experts.gate_up_proj` / `down_proj` | **直接复用**：Qwen3.5 / 3.6 / 4 MoE 等同构连续打包 BF16 MoE；键名不同时复制改 `pattern` / `parts` |
| [`glm/glm5_3/source_config.json`](../../amct_pytorch/configs/deploy/glm/glm5_3/source_config.json) | 7 | 原生 `128×128` 浮点 `Block FP8`（`.weight_scale_inv`）+ 混合 BF16 + `exclude` 词嵌入 + 末尾层 MTP | **参考模板**：原生浮点 `Block FP8`（`scale_encoding: "float"`）、同层异构注意力拆分、`role: "mtp"` |
| [`deepseek/deepseekv4/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/source_config.json) | 9 | 原生 `128×128` `UE8M0` `Block FP8`（`.scale`）+ 2-D 独立 `MXFP4` 专家 + `mtp.*` DSpark 块 | **参考模板**：`128×128` UE8M0 + 独立 MXFP4 专家混合源权重、DSpark `role: "dspark.*"` |
| [`deepseek/deepseek4_1/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json) | 13 | 原生 `32×32` `UE8M0` `Block FP8` + 2-D `MXFP4` 专家 + `1×32` `MXFP8` Engram + 视觉分支 | **参考模板**：`32×32` UE8M0、混含 `MXFP8` Engram、多词嵌入 `exclude` |
| [`inkling/inkling2_mini/source_config.json`](../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json) | 4 | 3-D 交错行堆叠专家（`w13_weight` / `w2_weight`）+ 分层 `NVFP4`（3 项 aux）与 `MXFP8` + `supplemental_shards` | **参考模板**：`mode: "interleaved"`、`NVFP4` 多级辅助键（`same`/`expert`/`all`）、无 `.weight` 后缀命名、补充分片 |
| [`kimi/kimi_k3/source_config.json`](../../amct_pytorch/configs/deploy/kimi/kimi_k3/source_config.json) | 2 | `compressed-tensors` 原生 `MXFP4`（`.weight_packed` + `.weight_scale`）+ 其余 `BF16` 线性层 | **参考模板**：`.weight_packed` 剥离并经 `{module}.weight` 归一化逻辑名、配对 `{module}.weight_scale` |

### 3.3 高频易错问题排查

| # | 易错点 | 典型报错 / 隐性风险 | 正确做法 |
| :---: | --- | --- | --- |
| **1** | **用裸 `*.weight` 匹配含非 BF16 2-D 权重的快照** | 命中 `FP32` Router（`gate.weight`）或 `F8_E4M3` 权重，报 `expected nonempty ('BF16',) rank 2, got ...` | `common/source_standard_bf16.json` 仅适用于所有 2-D `.weight` 均为 BF16 的快照；若存在 2-D `FP32` Router 或原生低精度权重，须显式写分层/分模块 `pattern`。 |
| **2** | **独立 2-D 专家 MoE 误套打包专家规则** | 全扫描报 `weights[1] matched no tensors: *.mlp.experts.gate_up_proj` | 先看真实物理键：`Hy3` 等专家已拆成 `experts.{e}.gate_proj.weight` 的模型走 `common/source_standard_bf16.json`，切勿误用 `common/source_standard_bf16_packed_moe.json`。 |
| **3** | **混淆 `contiguous` 与 `interleaved`，或猜错 `gate/up` 顺序** | **静默精度崩坏**：逻辑形状合法、导出通过，但推理输出完全错误 | 务必对照同版本官方 `modeling` / 下游加载代码核实：Qwen3.5/3.6/4 MoE 为前半 `gate` 后半 `up`（`contiguous`），Inkling `w13_weight` 为偶行 `gate` 奇行 `up`（`interleaved`）；抽测相邻专家与相邻分段数值。 |
| **4** | **轻信 sidecar 声明或混淆 `block_shape` / `scale_encoding`** | `_read_plan()` 报 scale 网格不匹配，或 `UE8M0` / `float` 选错导致数值错误 | 以真实 SafeTensors 文件头的 `scale` dtype 与形状反推网格：DeepSeek V4 为 `128×128` UE8M0、V4.1 为 `32×32` UE8M0、GLM-5.3 为 `128×128` float；Inkling MXFP8 物理头为 `[1, 32]`，按实测声明 `"mxfp8"`。 |
| **5** | **混用 `{module}` 与 `{key}` 拼错辅助键名** | 报 `cannot resolve template` 或 `missing or conflicting block_scale` / `unexpected scale companions` | 主键以 `.weight` / `.weight_packed` 结尾时用 `{module}`（如 Kimi-K3 用 `name: "{module}.weight"`、`block_scale: "{module}.weight_scale"`）；无 `.weight` 后缀时（如 `w13_weight`）用 `{key}_scale` 与 `{parent}.{expert}.{part}.weight`。 |
| **6** | **堆叠权重漏写或错写 `aux.*.select`** | 报 `block_scale: expected select=same, got 'all'` 或 `amax: expected select=expert` | 堆叠规则下禁止将 `block_scale` / `amax` 简写为字符串，须显式写 `{"key": "...", "select": "same"}` 和 `{"key": "...", "select": "expert"}`。 |
| **7** | **换快照后层号范围变化、规则重叠或通配符零命中** | 报 `matched weights[i] and weights[j]`、`excluded key also matched` 或 `weights[i] matched no tensors` | 注意 `fnmatchcase` 字符类（如 `[0-9]`、`[1-3][0-9]`、`4[0-4]`）须严格覆盖实际层数且互不相交；更换不同层数快照时须重算层号段。 |
| **8** | **通配符命中掩盖单层缺失** | 某层权重缺失时，`layers.*.self_attn.q_proj.weight` 仍命中其余层，`full=True` 不会报错 | 验收阶段必须独立依据 `config.json` 枚举每层预期投影全集并与 `set(source.weights)` 做集合差核对，并注入「删除单层主辅键」反例。 |
| **9** | **`exclude` 误写通配符或豁免低精度 / 孤儿辅助键** | 报 `exclude requires unique exact keys` 或 `Cannot exempt ... with dtype ...` | `exclude` 只放精确的非 Linear 浮点键（如 `embed.weight`、`embed_tokens.weight`），不可用于绕过低精度解析或屏蔽未消费 scale。 |
| **10** | **忽略 `role` 的 MTP 语义，或混用离线规则与部署规则** | MTP 层被误放行或误拦截；或导出多余补充分片/改名键导致下游加载失败 | 凡属于 MTP/DSpark 的投影统一使用 `mtp` / `mtp.*` / `dspark.*` 角色前缀；整模部署始终使用 `amct_pytorch/configs/deploy/` 下的正式部署规则。 |

---

## 已验证可用模型与配套 `source_config.json` 矩阵

在仓库根目录运行。使用安装包时请将相对路径换为已安装 `amct_pytorch` 目录下对应文件的实际路径。下表汇总仓内 **7 份官方正式源配置** 对应的模型与验证状态；同系列不同快照在复用前仍需核对文件头。

| 源模型快照 | `--model_name` | 源权重格式特征 | 配套 `--source_config`（复用 / 专属） | 目标量化方案 | 验证状态 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | `qwen3` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)（复用） | INT8、MXFP8 | 实模跨版本逐片 A/B 通过（2/2 组） |
| Qwen3.5-4B | `qwen3_5` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)（复用） | INT8、MXFP8 | 实模跨版本逐片 A/B 通过（2/2 组） |
| Qwen3.6-27B | `qwen3_6` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)（复用） | INT8、MXFP8 | 实模跨版本逐片 A/B 通过（2/2 组） |
| HY V3（`Hy3`） | `hy_v3` | 2-D BF16（专家独立存储） | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)（复用） | INT8、MXFP8、仅 MoE W4A4 MXFP4 | 逐片 A/B 通过（2/2 组，198 片）；vLLM-Ascend + 全量 MATH-500 通过（`96.80%`） |
| Qwen3.6-35B-A3B | `qwen3_6_moe` | 2-D BF16 + 3-D 连续打包专家 | [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json)（复用） | INT8、MXFP8、注意力 W8A8 + 专家 W4A8 | 逐片 A/B 通过（2/2 组，52 片）；vLLM-Ascend + 全量 MATH-500 通过（`98.00%`） |
| Qwen3.5-35B-A3B | `qwen3_5_moe` | 主干 3-D 连续打包 + MTP 2-D 专家 | [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json)（复用） | INT8、MXFP8、注意力 W8A8 + 专家 W4A8 | 实模跨版本逐片 A/B 通过（3/3 组，42 片） |
| GLM-5.3-Flash | `glm5_3` | 原生 `128×128` 浮点 Block FP8 + 混合 BF16 | [`glm/glm5_3/source_config.json`](../../amct_pytorch/configs/deploy/glm/glm5_3/source_config.json)（专属） | INT8、MXFP8、W4A8 + W4A4 | 实模跨版本逐片 A/B 通过（3/3 组，186 片） |
| Inkling-2-Mini | `inkling2_mini` | 3-D 交错行 NVFP4 + MXFP8 专家 + `mtp.safetensors` | [`inkling/inkling2_mini/source_config.json`](../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json)（专属） | MXFP4 + MXFP8、整模 BF16 反量化 | 实模跨版本逐片 A/B 通过（2/2 组） |
| DeepSeek-V4-Flash-0731 | `deepseek_v4` | 原生 `128×128` UE8M0 Block FP8 + MXFP4 专家 | [`deepseek/deepseekv4/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/source_config.json)（专属） | [INT8](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/deepseekv4_w8a8_int.json)、W8A8 + W4A4 MXFP、[HiFP8](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/deepseekv4_w8a8_hifp.json) | INT8 逐片 A/B 通过（48 片）；MXFP 混精 vLLM-Ascend + 全量 MATH-500 通过（`94.80%`）；HiFP8 原生 NPU 已验 |
| DeepSeek-V4.1-Flash-1017 | `deepseek_v4_1` | 原生 `32×32` UE8M0 Block FP8 + MXFP4 + MXFP8 Engram | [`deepseek/deepseek4_1/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json)（专属） | INT8、W8A8 + W4A4 MXFP、[HiFP8](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_w8a8_hifp.json) | INT8/MXFP 逐片 A/B 通过（96 片）；MXFP 混精 vLLM-Ascend + 全量 MATH-500 通过（`97.00%`）；HiFP8 原生 NPU 已验 |
| Kimi-K3 | `kimi_k3` | `compressed-tensors` MXFP4（`.weight_packed`）+ BF16 | [`kimi/kimi_k3/source_config.json`](../../amct_pytorch/configs/deploy/kimi/kimi_k3/source_config.json)（专属） | MXFP4（专家）+ MXFP8（线性） | 已迁入官方目录，合成/文件头通过，待实模整模复核 |

### 端到端 vLLM-Ascend 服务与精度验收摘要（Ascend950DT）

以下汇总使用统一 `--source_config` + `ConfigSourceLayout` 导出权重（均经 CPU 零 HBM 导出且 `deployment_validation.json=passed`），在 Ascend950DT 上以 `vllm-ascend`（`v0.30.0` 系列）拉起推理服务并完成 EvalScope 全量 500 题 `MATH-500` 评测的端到端实测结果：

| 模型快照 | 配套 `--source_config` | 量化方案 | CPU 导出体积 / 耗时 | vLLM-Ascend 拓扑 | 全量 `MATH-500`（500 题）与结论 |
| --- | --- | --- | :---: | --- | --- |
| Qwen3.6-35B-A3B | `common/source_standard_bf16_packed_moe.json` | Attention `W8A8` + MoE `W4A8`（MXFP） | `21.82 GiB` | TP=2，135K | **`98.00%`**（490/500），与旧版基线 `98.00%` 对齐 |
| HY V3（295B/21B MoE） | `common/source_standard_bf16.json` | 仅 MoE `W4A4_MXFP4` | `164.93 GiB` | TP=4 + EP，256K | **`96.80%`**（484/500），对齐旧版基线 `96.80%` 与 BF16 `96.40%` |
| DeepSeek-V4-Flash-0731 | `deepseek/deepseekv4/source_config.json` | Attn/共享专家 `W8A8` + 路由专家 `W4A4`（MXFP） | `185.04 GiB` / `2m44s` | TP=4 + EP，256K，DSpark + FP8 KV | **`94.80%`**（474/500，0 截断）；基线 `94.40%` |
| DeepSeek-V4.1-Flash-1017 | `deepseek/deepseek4_1/source_config.json` | Attn/共享专家 `W8A8` + 路由专家 `W4A4`（MXFP） | `674.95 GiB` / `8m55s` | DP=8 / TP=1 / EP=8，256K，DSpark + Engram CPU Offload | **`97.00%`**（485/500，Thinking 0 截断）；基线 `96.60%` |

### 典型模型选配说明

- **Inkling-2-Mini**：使用四条正式部署规则，控制器和 SConv 保留物理键，主索引之外的 `mtp.safetensors` 不导出；除 MXFP4+MXFP8 混精部署外，保留整模 BF16 反量化模式（`prepare_configured_bf16_plan` / `validate_bf16_export`）。
- **DeepSeek V4 / V4.1**：`deepseek_v4` 入口要求 `--trust_remote_code`（仅对可信来源启用），0731 快照的三个 MTP 物理块参与 INT8 选层；V4.1 使用独立的 `32×32` 源配置（含 `MXFP8` Engram Embedding，导出时反解为 `BF16` 并消费源 `.scale`）。
- **BF16 复用判定**：选择配置时先看物理键。HY V3 的专家矩阵已独立存储为 `experts.{e}.gate_proj.weight` 等 2-D 权重，使用 `common/source_standard_bf16.json`；仅当存在 `*.mlp.experts.gate_up_proj` 和 `*.mlp.experts.down_proj` 两类 3-D 堆叠权重且切片顺序匹配（前半 gate、后半 up）时，才使用 `common/source_standard_bf16_packed_moe.json` 三条打包规则。
- **Qwen Dense / MoE**：Qwen Dense 共用单条 `*.weight` 规则（`common/source_standard_bf16.json`，前提是全部匹配 2-D 矩阵均为 BF16）；Qwen3.5-35B-A3B（主干打包 + MTP 独立 2-D 权重）与 Qwen3.6-35B-A3B 均复用 `common/source_standard_bf16_packed_moe.json`。

### 整模导出命令示例

以下命令会生成完整模型，请预留充足输出空间；`--device cpu` 支持在无 NPU 后端环境中直接导出（INT8 / MXFP / BF16 方案），HiFP8 方案需在支持原生 `torch_npu.hifloat8` 的 Ascend950 环境执行。

```bash
python -m amct_pytorch.cli.llm.deploy \
  --model /path/to/Qwen3.6-35B-A3B --model_name qwen3_6_moe \
  --device cpu --granularity tensor --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6_moe/qwen3_6_moe_w8a8_int.json \
  --output_dir outputs/qwen36-config-int
```

> 源元数据清理由 `strip_source_quantization_config()` 统一移除顶层及 `text_config` 中的 `quantization_config` 与 `expert_dtype`。解析器能描述某源格式不代表对应模型已自动获得整模准入，整模导出仍须经过注册模型适配器与目标量化方案校验。

---

## 四、新快照离线与整模验收步骤

1. **独立源证据盘点**：核对 `config.json`、量化 sidecar、权重索引、真实 SafeTensors 文件头及官方 `modeling` / 下游推理加载代码，独立枚举每层预期逻辑权重全集（避免仅凭通配符命中掩盖单层缺失）。
2. **离线全量扫描校验**：显式通过 `ConfigSourceLayout.from_json(path)` 调用 `inspect_source_checkpoint(root, layout_adapter=...)` 执行全量扫描，核对 `diagnostics == {}`、预期逻辑键零缺失/零多余、透传集合、角色标签、专家切片及跨片辅助数量：

   ```python
   from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
       ConfigSourceLayout,
   )
   from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
       inspect_source_checkpoint,
   )

   layout = ConfigSourceLayout.from_json("path/to/source_config.json")
   plan = inspect_source_checkpoint("path/to/model", layout_adapter=layout)
   assert not plan.diagnostics, plan.diagnostics
   ```

3. **反例注入与整模验收**：构造缺层、错配 scale、错切专家（相邻专家与相邻分段数值抽测）反例确认均可拦截；随后补充合成单测覆盖单权重转换与整模导出路径，并通过 `amct_pytorch.cli.llm.deploy` 与 [deploy_validation.py](../../amct_pytorch/common/models/llm/common/deployment/deploy_validation.py) 验证输出分片、索引、`quant_model_description.json`、`config.json` 清理与 `deployment_validation.json`（`status == "passed"`）。仅通过文件头校验的规则保留在测试目录，完成全流程验收后再迁入官方配置目录。

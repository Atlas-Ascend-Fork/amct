---
name: source-layout-adapter
description: 适配和审查 AMCT 源 checkpoint Layout，优先生成 source_config.json，涵盖无 Model-Adapter 全新模型勘探、ConfigSourceLayout 零代码复用判定、SourceLayoutAdapter 协议与统一 --source_config 入口、物理切片与 .weight_packed 映射、Generic Conversion Graph 与 HiFP8 验收口径，以及独立预期映射与 L1-L4 离线/整模验收。
---

# AMCT 源权重 Layout 适配

**逻辑投影**确认哪些参数用于线性计算、各自的角色和逻辑形状。**物理映射**确认每份投影及其辅助张量来自哪个分片、物理键和切片。**数值格式**确定如何解码这些字节并应用缩放。

## 优先生成 source_config.json

先按下文收集源证据，再按 [编写、模板复用与避坑指南](references/source-config-authoring.md)（字段含义、7 份官方模板复用决策、10 条易错问题）与 [已验证可用模型与配套 `source_config.json` 矩阵](../../../../examples/weight_conversion/source_config_guide.md#已验证可用模型与配套-source_configjson-矩阵) 判定是否可直接复用或参考改造，并用 [公共解析器](../../../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) 确认表达能力。生成阶段确定格式、角色和实际层范围。每条规则只有一个 format，不生成 when 或候选数组。全部 tensorwise 模型统一走 `--source_config` + `ConfigSourceLayout`，不再提供默认旧 Layout 回退；新模型保留 `MODEL_REGISTRY` 的 Deploy-Only 注册。

**v1 硬边界**　普通权重限二维。三维堆叠仅 BF16、FP32、MXFP8、NVFP4，expert_axis=0，split.axis=1，仅等长连续或交错行。辅助键单独定位，普通用 all，堆叠的 block_scale、amax、outer_scale_denominator 分别用 same、expert、all。禁止用模板模拟任意轴、非等长或任意切片。超界时记录具体物理样本与缺失能力，先评审公共协议扩展。

**显式配置验收**　生产部署统一必传 `--source_config`，通过 `ConfigSourceLayout.from_json(path)` 做离线完整扫描与整模 Generic Conversion 导出，独立枚举每层投影和可选组，反例须覆盖删除一层主辅键后其他层仍命中通配符。逐类记录主辅同片和跨片数，零跨片也记录并补合成跨片测试。BF16 反量化须有模型计划与校验支持。完整实模逐片 A/B（跨版本对照冻结基线）通过后再将规则从测试目录迁至 `amct_pytorch/configs/deploy/<family>/<model>/source_config.json`（通用 BF16 模板位于 `amct_pytorch/configs/deploy/common/`）。

## 职责边界与无 `Model-Adapter` 分阶段衔接

| 阶段 | 是否依赖 `MODEL_REGISTRY` / `Model-Adapter` | 本 skill 覆盖范围 |
| --- | :---: | --- |
| **阶段 A · 源布局适配与逐权重离线转换验收** | **不依赖** | 源结构勘探、三档决策门、独立预期映射、源规则生成与验证、`inspect_source_checkpoint()` 全量校验及单权重数值/字节验收 |
| **阶段 B · 整模 Tensorwise Deploy 导出** | **需要注册入口（可仅 Deploy-Only）** | 提供最小 Deploy-Only Adapter 衔接清单与双入口契约（无需写完整 `BaseModel` / PTQ 前向 wrapper）；前向 wrapper 与 PTQ 适配转 `model-adapter`，整模导出与 `deploy_quantization.md` 交付转 `deploy-export` |

面向仓内尚无 `Model-Adapter` 的全新模型（可参考仓内 Deploy-Only 标杆 [glm5_3.py](../../../../amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py) 与 [kimi_k3.py](../../../../amct_pytorch/common/models/llm/kimi/kimi_k3/kimi_k3.py)），必须先走完 **7 项源证据勘探清单** 与 **三档决策门**，详见 [全新模型接入与 Deploy-Only 衔接指南](references/new-model-onboarding.md)。

## 三档架构决策门（含 `ConfigSourceLayout` 零代码复用前置门）

生成配置或修改 Layout 之前，必须先从 `config.json`、`model.safetensors.index.json`、真实 SafeTensors 文件头及官方 `modeling` / 下游推理加载代码完成 [7 项源证据勘探清单](references/new-model-onboarding.md#零先验假设的-7-项源证据勘探清单)（可先查阅 [已探测模型源结构档案](references/model-profiles.md) 做差异对照，但**严禁凭模型名猜架构或跳过真实文件头核验**），然后严格按三档分流：

| 档位 | 源 checkpoint 特征 | 处理策略 |
| --- | --- | --- |
| **档 1 · 零代码复用** | 全部待量化线性层均为标准 2-D `BF16`（`.weight`、2-D、非空），或同时包含标准 3-D 连续 Packed Gated-MoE（`*.experts.gate_up_proj` `[E, 2*I, H]` 前半 gate / 后半 up + `*.experts.down_proj` `[E, H, I]`） | 直接复用 [`common/source_standard_bf16.json`](../../../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) 或 [`common/source_standard_bf16_packed_moe.json`](../../../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) 交由 [`ConfigSourceLayout`](../../../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) 解析，禁止新建模型专属 Layout；直接进入整模选层约束或 Deploy-Only 轻量接入 |
| **档 2 · 特化规则配置** | 复用已有数值格式（`BF16` / `FP32` / `Block FP8` / `MXFP4` / `MXFP8` / `NVFP4`），但存在原生低精度元数据、非标准后缀/命名（如 `.weight_packed`、控制器权重）、非标准切片/交错行（如 `w13_weight` 偶奇交错）、需排除低精度非 Linear 键或含补充分片（如 `mtp.safetensors`） | 编写静态 `source_config.json` 规则描述物理映射和主辅切片，通过 `ConfigSourceLayout` 接入公共转换图，禁止新增模型专属 Python Layout 类 |
| **档 3 · 升级评审（Stop & Escalate）** | 出现当前公共框架未支持的**新元素编码**、**新打包轴/码序**（非 `plain`/`low_nibble_first`）或**新缩放公式** | **强制停止并升级评审**：禁止在 Layout 中私自实现数值解码或硬编码量化，须先扩展 `WeightFormat`、公共 `Generic Conversion Graph` 与独立参考解码器 |

## `SourceLayoutAdapter` 完整协议与统一配置入口

### 1. 协议成员

定义见 [source_checkpoint.py](../../../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py) 与 [config_source_layout.py](../../../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py)：

| 成员 | 必需 | 职责与生效边界 |
| --- | :---: | --- |
| `iter_projections(config, tensors) -> Iterable[LogicalProjection]` | 是 | 遍历物理 `TensorRef` 映射，产出候选逻辑投影；冲突通过 `LogicalProjection.problem` 或异常上抛，规划期**严禁加载权重张量本体** |
| `non_linear_weight_keys(tensors) -> set[str]` | 否 | 向公共透传看护声明已确认的非 Linear 物理键（如词嵌入表）；未消费物理张量经阶段 1 三层透传看护检查（规则 1 拦截孤儿量化辅助张量，含 `EXPLICIT_QUANT_AUX_SUFFIXES` 与带配对权重的 `PAIRED_QUANT_AUX_SUFFIXES`；规则 2 拦截所有未消费低精度 dtype，不限于 `.weight`/`.weight_packed`；规则 3 仅放行常规高精度浮点及 `BOOL`/`I16`/`I32`/`I64` buffer） |
| `iter_full_projections(config, tensors) -> Iterable[LogicalProjection]` | 否 | 全量扫描（`weight_map=None`）时由 `inspect_source_checkpoint()` 优先调用，强制校验每条 `pattern`、`exclude` 与 `supplemental_shards` 均实际命中 |
| `supplemental_shards: tuple[str, ...]` | 否 | 声明主索引外的补充分片文件名（如 `("mtp.safetensors",)`）；仅在默认全量扫描或无索引单分片扫描时自动纳入 |

### 2. 统一配置入口

| 入口场景 | 路由机制 | 说明与约束 |
| --- | --- | --- |
| **离线独立扫描与验收** | `inspect_source_checkpoint(root, layout_adapter=ConfigSourceLayout.from_json(path))` | 必须显式传入 `layout_adapter`，供单测与离线校验脚本独立调用，无需在 `MODEL_REGISTRY` 注册 |
| **整模部署工作流（`LlmDeployWorkflow`）** | 必传 `--source_config <path>` → `ConfigSourceLayout.from_json(path)` | 见 [llm_deploy.py](../../../../amct_pytorch/workflows/llm_deploy.py)：所有 `deploy --granularity tensor` 统一走 `ConfigSourceLayout` + Generic Conversion，不再提供无 `--source_config` 隐式路由或旧 Layout 兜底 |

## Layout 数据结构的生产与消费

| 数据结构 | 由谁产生、记录什么 | 交给谁使用 |
| --- | --- | --- |
| `TensorRef` | `_read_tensor_headers()` 根据 SafeTensors 文件头记录物理键、分片、存储 dtype 和完整形状。模型 Layout 按需为主权重及各辅助引用指定 `selection`。 | `_read_plan()` 用引用校验形状与依赖。执行时 `read_tensor_ref()` 按引用读取字节。 |
| `LogicalProjection` | Layout 的 `iter_projections()` 给出候选逻辑名、角色、主辅引用，以及可用的预期形状、格式提示或冲突原因。 | `_read_plan()` 检查候选，通过后生成单权重读计划。 |
| `WeightReadPlan` | `_read_plan()` 确认源 `WeightFormat`、解包后的逻辑形状及主辅引用。 | 调用方按逻辑键从 `source.weights` 取出读计划。单权重规划器用源格式、目标格式和逻辑形状选择转换路径。 |
| `SourceCheckpointPlan` | `inspect_source_checkpoint()` 汇总 `source_id`、有效读计划 `weights`、阻断性 `diagnostics` 及阶段 1 未消费物理张量文件头 `passthrough_tensors`。 | 全量验收检查集合与诊断。`build_logical_weight_map()` 与 `attach_weight_conversion_jobs()` 消费该计划生成选层映射、两阶段透传映射与各权重任务。 |
| `WeightConversionJob` | `plan_weight_conversion(read, target_format)` 绑定读计划、目标格式、可选 `QuantSpec`、有序 `steps` 和每个输出的 `TensorOutput` 契约。 | `execute_weight_conversion(root, job)` 加载张量，按 `steps` 执行，按契约强校验输出键、dtype 和形状。 |

`WeightFormat` 描述元素编码、块形状、scale 编码、打包方式与缩放语义；执行器读取数据后构造 `WeightPayload`，每条转换边仅接收载荷与元信息，不感知模型名与分片。[数据结构定义](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_types.py) · [源计划生成](../../../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py) · [规划与执行](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion.py)

## `shard_writer` 两阶段透传与 0 跳切片边界

整模写出由 [source_checkpoint.py](../../../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py)、[weight_conversion.py](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion.py) 与 [shard_writer.py](../../../../amct_pytorch/common/models/llm/common/deployment/shard_writer.py) 协同完成，采用**两阶段透传**机制，Layout 作者必须明确四类张量分流边界：

1. **已消费物理键绝不透传**：`unconsumed_tensors()` / `derive_passthrough_map()` / `build_logical_weight_map()` 会把所有被 `WeightReadPlan` 消费的主权重及辅助张量（`SCALE_SUFFIXES`、`*_amax` 等）从透传集合剔除，且逻辑键与透传键碰撞时直接报错。
2. **阶段 1 透传（非目标物理张量 + 三层看护）**：Layout 未产出的 1-D Norm、Bias、3-D Conv、非 Linear Embedding、非浮点 buffer（`BOOL`/`I16`/`I32`/`I64`）及无配对权重的自有浮点参数（如 `q_l2_clip.scale`），经三层看护校验后保留源文件头进入 `SourceCheckpointPlan.passthrough_tensors`；孤儿量化辅助张量或未消费低精度张量在规划期直接报诊断阻断。
3. **阶段 2 透传 vs 0 跳切片边界**：对已被 Layout 消费但未被 `quant_layers` 选中的逻辑权重，`attach_weight_conversion_jobs()` 通过 `_can_passthrough_weight()` 精细分流：
   - **恒等权重（2-D 整张 `BF16` / `FP32`、无 `selection`、无改名、无辅助依赖）**：直接并入 `ResolvedDeployPlan.passthrough_tensors` 原样透传写出，**消除无意义的 0 跳 `WeightConversionJob`**；
   - **需切片或改名的 `BF16` 权重（如未选中的 3-D Packed Gated-MoE 切片）**：保留 `steps == ()` 0 跳 `WeightConversionJob`，切片改名写出独立 2-D `BF16`（原 3-D 物理键被消费不残留）；
   - **未选中的低精度权重（`Block FP8` / `MXFP4` / `MXFP8` / `NVFP4`）**：绑定 `("to_bf16",)` 反解写出 `BF16`，绝不透传原低精度键。
4. **分片写出、源文件头校验与配置清理**：单分片写盘维持 `MAX_OPEN_SHARDS = 16` 受界句柄缓存，纯 scale 分片无输出时不写空文件，采用 `.tmp` + `os.replace()` 原子写盘；`validate_artifacts()` 会对照 `ResolvedDeployPlan.passthrough_tensors` 的源文件头精确核对每个透传张量的存在性、dtype 与 shape；通用路径自动跳过拷贝源 `hf_quant_config.json`，并统一调用 `strip_source_quantization_config()` 清理顶层及 `text_config` 中的源 `quantization_config` 与 `expert_dtype`。

## 准备独立预期映射与下游契约核对

1. **固定源快照与独立证据**：固定源快照或 revision。依据同版本官方 `modeling` / 下游推理框架（vLLM / vLLM-Ascend）加载定义确定投影用途、专家轴与融合顺序，再对照 `config.json`、量化 sidecar、原始索引与 SafeTensors 文件头落实物理键与格式。**仓内无旧 Adapter 时，严禁用待测 Layout 的输出生成预期映射自证正确**。
2. **前置核对下游命名与成组约束**：确定 `LogicalProjection.logical_name` 前，先核对下游加载器期望的逻辑键名（例如展开后的 `experts.{e}.gate_proj` vs `experts.{e}.w1`）、融合/专家成组约束以及需清理的源 `config.json` 字段（详见 [下游推理加载器契约前置核对](references/new-model-onboarding.md#下游推理加载器契约前置核对)）。
3. **独立填写预期集合与代表映射**：在查看待测计划前，先依据源证据写出全量预期逻辑键集合，再为代表投影填写独立预期映射（用于对照 `WeightReadPlan` 的主辅引用与切片）：

| 逻辑投影 | 主权重及每个辅助角色（如 `block_scale`、`amax`） | 期望源格式 |
| --- | --- | --- |
| 规范逻辑键、模块角色、解包后形状 `[out, in]` | 物理键、分片、存储 dtype、完整存储形状、各自的 `selection`（整张为 `()`） | 元素编码、打包方式、块形状、scale 编码与缩放规则 |

## Linear 投影、完整计划与扫描范围

从模型计算用途确认 Linear，再按配置展开层号、专家号和其他分支得到独立预期逻辑键集合；后缀、维数和 dtype 只用于定位候选。例如 Inkling-2-Mini 的控制器 `down_weight` 仍用于线性投影；GLM-5.3 / GLM-5.3-Flash 的 `embed_tokens.weight` 为词嵌入查表应排除、`lm_head.weight` 为线性投影应保留；DeepSeek V4.1 的 `vision.patch_embed.proj.weight` 仍为线性投影。

对完整 checkpoint 显式传入 `ConfigSourceLayout.from_json(source_config_path)` 核对全量逻辑键集合与诊断：

```python
layout = ConfigSourceLayout.from_json(source_config_path)
source = inspect_source_checkpoint(root, layout_adapter=layout)
actual = set(source.weights)
missing, extra = expected - actual, actual - expected
assert not (missing or extra or source.diagnostics), (missing, extra, source.diagnostics)
```

调用 `inspect_source_checkpoint(root, weight_map=...)` 抽样时，显式传入的 `weight_map` 是 SafeTensors 扫描的严格白名单：只打开映射列出的分片，只登记列出的物理键（所需的 scale 等辅助键必须一并列出）。空映射 `{}` 不打开任何分片，但仍读取 `config.json` 与存在的 `hf_quant_config.json`。省略或传入 `None` 时，默认扫描自动纳入 Layout 声明且存在的 `supplemental_shards`。报告必须注明实际扫描范围。

## 物理切片与元素打包

- **取哪个投影**：根据官方加载/导出定义判断整张读取、连续分段、交错行或索引切片，对主权重和每个辅助角色分别确认 `selection` 与共享范围。MoE 堆叠/融合权重必须抽测**相邻专家（如 `expert 0` vs `expert 1`）**与**相邻分段（`gate_proj` vs `up_proj`）**且源值可区分，防止“形状对、数值串位”。
- **元素如何解码**：对 FP4 等打包格式，区分完整存储形状、切片后仍打包的形状与解包后的逻辑形状。当前公共读计划对 `low_nibble_first` 将切片后的存储列数翻倍，用逻辑形状和 `block_shape` 推导 scale 网格。

按物理排布查阅实例：
- 标准 3-D 连续 Packed Gated Expert（`ConfigSourceLayout`）：参见 [标准 Packed Gated Expert](references/moe-packing.md#标准-packed-gated-expertconfigsourcelayout)
- `.weight_packed` + `.weight_scale`（compressed-tensors / Kimi-K3 形态）：参见 [`.weight_packed` 与 `.weight_scale` 低精度打包](references/moe-packing.md#weight_packed-与-weight_scale-低精度打包)
- 独立物理键 + `.scale`（DeepSeek V4.1 Flash）：参见 [DeepSeek V4.1 Flash](references/moe-packing.md#deepseek-v41-flash)
- 3-D 专家轴 + 交错行切片 + 多级辅助（Inkling-2-Mini）：参见 [Inkling-2-Mini](references/moe-packing.md#inkling-2-mini)

## `Generic Conversion Graph` 与 `HiFP8` 验收口径

转换图定义于 [weight_conversion_graph.py](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py)，通过 `shortest_weight_path()` 做 BFS 规划（完整可达矩阵见 [格式转换路径说明](../../../../examples/weight_conversion/format_conversion_paths.md)）：

- **当前注册边（9 条）**：
  - 快速无损直转：`block_fp8_to_mxfp8`、`mxfp4_to_mxfp8`、`mxfp4_to_fp32`
  - 反量化回中枢：`to_bf16`（覆盖 `block_fp8` / `mxfp4` / `mxfp8` / `nvfp4`）
  - 标准目标量化：`bf16_to_mxfp4`、`bf16_to_mxfp8`、`bf16_to_int8`、`bf16_to_int4`、`bf16_to_hifp8`
- **规划期全局约束**：`MXFP8`/`MXFP4` 要求 `cols % 32 == 0`；`INT4` 要求 `rows % 2 == 0`；同格式走 `steps == ()` 0 跳原码透传；`FP32` 无出边仅支持 0 跳保留；`INT8`/`INT4`/`HiFP8` 仅作目标输出。注意 `INT4` 当前仅单权重图支持，`QUANT_SCHEMES` 暂未注册整模 `int/W4`。
- **解码与数值验收口径**：
  - E2M1 统一将 `0x0` 解为 `+0.0`、`0x8` 解为 `-0.0`；精确比对 `BF16` 或直转重建 `FP32` 时，形状与 dtype 须一致，`+0` 与 `-0` 视为相等，其余逐位核对（[E2M1 解码](../../../../amct_pytorch/quantization/dtypes/fp_impl.py)）。
  - 0 跳原码透传（`steps == ()`）与 SafeTensors 写回检查均为逐字节比较，保留零的符号位；MXFP `UE8M0` scale 同步校验不含保留码 `0xff`。
- **`HiFP8`（`W8A8_HIFP8`）验收口径**：
  - 契约（见 [schemes.py](../../../../amct_pytorch/common/models/llm/common/deployment/schemes.py) 与 [weight_conversion.py](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion.py)）：`QuantSpec("hifp", 8, 8)`、`model_quant_type="W8A8_HIFP8"`、`group_size=0`，输出 `.weight`（`U8`，`(R, C)`）+ `.weight_scale`（`F32`，`(R, 1)`）。
  - 环境边界：`bf16_to_hifp8` 调用 [hif8_pack()](../../../../amct_pytorch/quantization/dtypes/hifp_impl.py)，依赖原生 `torch_npu.hifloat8`。纯 CPU 环境仅验收规划 `steps`（`BF16 → ("bf16_to_hifp8",)`，低精度源 → `("to_bf16", "bf16_to_hifp8")`）与输出契约；真实数值导出、反解余弦相似度与 `validate_artifacts()` 需在支持 `torch_npu.hifloat8` 的 Ascend950 环境执行。

## 硬性禁止事项

1. **禁止**在没有真实分片头或官方加载定义的情况下凭模型名猜字段、猜轴序或默认等同前代模型。
2. **禁止**在 Layout 中加载权重张量本体（规划期只读元数据）或硬编码目标量化格式/位宽。
3. **禁止**把需要切片、改名或反解的权重（如 Packed Expert、`.weight_packed`）放入 `passthrough_map`。
4. **禁止**混淆验收里程碑——不得把“离线 Layout 扫描通过”表述为“整模 deploy 已支持”。

## 端到端验收闭环清单（L1 → L4）

报告必须明确源快照、扫描范围、样本及达到的里程碑等级，严格区分 **① 离线 Layout 验证通过**、**② 整模 CLI 导出 + `deployment_validation.json=passed`**、**③ 下游推理加载通过**：

| 层级 | 必验内容 | 工具 / 入口 | 通过硬判据 |
| --- | --- | --- | --- |
| **L1 · Skill 静态契约** | 文档链接/锚点、源码路径与符号一致性、`.agents` 登记、`routing.json` 结构 | `scripts/check_skill.py`（主检 + `--self-test`） | 退出码为 `0`，无断链/坏锚点/符号漂移 |
| **L2 · 合成单测（CPU）** | 显式 `ConfigSourceLayout` 注入、独立映射与错位反例（换层/scale 换行/专家或分段串位）、`shard_writer` 透传与 0 跳切片边界、转换图步骤与输出契约 | `pytest`（如 [test_weight_conversion_job.py](../../../../tests/unit_test/common/models/llm/common/test_weight_conversion_job.py)、[test_config_source_layout.py](../../../../tests/unit_test/common/models/llm/common/test_config_source_layout.py)、[test_shard_writer.py](../../../../tests/unit_test/common/models/llm/common/test_shard_writer.py)） | 全部正反例通过，无误放行 |
| **L3 · 离线真实快照验收** | 全量 `inspect_source_checkpoint(root, layout_adapter=ConfigSourceLayout.from_json(path))` 核对独立预期逻辑键全集 + 代表权重 `plan_weight_conversion()` / `execute_weight_conversion()` 抽样转换与 SafeTensors roundtrip | [source_checkpoint.py](../../../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py) / [weight_conversion.py](../../../../amct_pytorch/common/models/llm/common/deployment/weight_conversion.py) | `missing == 0`、`extra == 0`、`diagnostics == {}`；代表投影主辅切片、数值与字节比对全过 |
| **L4 · 整模接入与产物验收** | 必传 `--source_config`（`ConfigSourceLayout` + Generic Conversion），保留最小 Deploy-Only 注册；整模 CLI 导出并校验索引、描述文件、源配置清理与静态产物 | [llm_deploy.py](../../../../amct_pytorch/workflows/llm_deploy.py) / [deploy_validation.py](../../../../amct_pytorch/common/models/llm/common/deployment/deploy_validation.py) | `deployment_validation.json` 中 `status == "passed"`；源量化配置与 sidecar 清理符合预期；`HiFP8` 另在 NPU 复验 |

完成一次新模型 7 项勘探或里程碑推进后，应同步在 [model-profiles.md](references/model-profiles.md) 登记或更新对应档案卡片（记录快照指纹、决策档位、Layout 类、当前里程碑与失效条件），并运行 `scripts/check_skill.py` 校验契约一致性。

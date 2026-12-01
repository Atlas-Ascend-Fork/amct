# 量化方案

> 本文说明 AMCT LLM 量化方案中数据类型、位宽、量化统计粒度和 `bit_config` 的关系，并给出选择与检查方法。本文描述的是当前 `amct_pytorch` LLM 工作流已经实现的配置能力；具体模型、量化目标和部署平台可能进一步限制可用组合。

## 1. 先区分四类配置

运行 LLM 量化时，下面四类参数分别回答不同问题：

| 配置 | 作用 | 常用取值或入口 |
|---|---|---|
| `quant_target` | 指定量化对象 | `mlp`、`moe`、`attn-linear`、`attn-cache` |
| `quant_dtype` | 指定量化数据类型和对应实现 | `int`、`mxfp`、`hifp`、`fp` |
| `bit_config` | 指定权重、激活和 Attention 缓存相关数据的位宽策略 | YAML 文件，包含 `w_bits`、`a_bits` 或 `attn-cache` 配置 |
| `granularity` | 指定工作流的处理单元 | `block`、`model`、`tensor`，由子命令分别限制 |

这几类参数不能互相替代。例如，`w_bits: 4` 只表示位宽策略，不会自动选择 `int` 或 `mxfp`；`quant_dtype: int` 也不会自动决定哪些模块要量化，仍需要通过 `quant_target` 或 tensorwise 部署配置选择对象。

常规量化方案还需要结合 `algos`、PTQ 参数目录和部署格式。算法如何作用于权重、激活或结构，请参阅 [量化算法](03_algorithms.md)；命令之间如何衔接，请参阅 [量化工作流总览](../03_workflow/01_overview.md)。

## 2. 量化数据类型

`quant_dtype` 选择量化模块使用的数值表示和 fake quant/deploy 实现。当前 CLI 注册以下四种类型：

| `quant_dtype` | 当前实现特点 | 配置位宽 | 使用时注意 |
|---|---|---|---|
| `int` | 对称整数 fake quant；常规权重路径按输出通道计算权重 scale，激活路径按 token 动态计算 scale | 4、8、16 | 可配置 W8A8、W4A8 和 W4A4 等组合；具体部署格式仍需适配器支持 |
| `mxfp` | Microscaling 浮点路径，按固定块共享 scale，并按元素格式量化 | 4、8、16 | 4/8 bit 的块结构和 scale 输出由实现决定；量化维度必须满足对应块大小 |
| `hifp` | HiFloat fake quant；4 bit 使用 AMCT 的 HiF4 实现，8 bit 依赖 `torch_npu` 原生能力或 `amct_ops` | 4、8、16 | HiFloat8 需要可用后端；通用权重导出对不同位宽的支持取决于部署适配器 |
| `fp` | Block FP 路径，使用块级 scale；`block_size_col` 和 `scale_dtype` 控制块布局和 scale 表示 | 通常为 8、16；特定 `scale_dtype` 可支持 4 | 主要用于实现了 Block FP 格式的模型或部署路径，不能仅凭 dtype 名称判断下游兼容性 |

位宽为 16 时，量化模块在前向中直接返回输入，通常用于高精度路径或通路等价性检查。`eval_mode=bf16` 使用原始 BF16 模型；`eval_mode=quant` 在不配置低于 16 bit 的 `bit_config` 时会重建量化模块，但关闭量化器。两种模式的用途不同，不能把 `quant_dtype` 和 BF16 基线混为同一条路径。

### 2.1 `int` 的默认统计方式

当前 `int` 实现采用对称量化：

- 权重通常按输出通道计算绝对值最大值和 scale，对每个输出通道独立量化；
- 激活默认按最后一维执行 dynamic per-token quant，每个 token 使用自己的 scale；
- 位宽为 16 时跳过 fake quant；
- 部署导出会额外保存量化权重和 scale，必要时还会保存 bias/offset 等附加张量。

`is_per_tensor` 是激活裁剪算法的统计选项，影响例如 LAC 的裁剪统计方式，不等于把所有激活量化器都改成 per-tensor 量化。不要仅通过这个参数推断最终部署格式。

### 2.2 浮点数的块约束

不同浮点格式的“块”不是工作流中的 `granularity=block`。前者是量化统计和 scale 共享的数值布局，后者是模型处理范围。

- `mxfp` 实现以固定元素块共享 scale，当前实现使用 32 元素块；
- `fp` 实现按二维权重块计算 scale，`block_size_col` 当前可配置为 `1` 或 `128`，行方向使用 128 的块结构；
- `hifp` 的 HiF4 编解码要求量化维长度满足 64 的倍数，HiFloat8 则由 NPU 或 `amct_ops` 后端提供支持。

模型适配器可能对权重形状、转置方式、scale 类型和部署文件名增加约束。配置能够被 YAML 解析，不代表对应模型一定可以完成 fake quant 或部署导出。

## 3. W/A 位宽方案

`bit_config` 中的 `w_bits` 和 `a_bits` 分别表示权重和激活位宽。下面是常见方案的含义：

| 方案 | 权重 | 激活 | 典型用途 | 主要关注点 |
|---|---:|---:|---|---|
| W16A16 | 16 | 16 | 高精度基线、通路等价性检查 | 不代表实际低 bit 压缩；数据类型和模型默认精度仍由工作流决定 |
| W8A8 | 8 | 8 | 通用低 bit 量化、常见部署方案 | 需要同时检查权重和激活误差，以及目标平台的 W8A8 格式 |
| W4A8 | 4 | 8 | 重点压缩权重、保留较高激活精度 | 权重误差通常更敏感，常需要 PTQ 或算法优化 |
| W4A4 | 4 | 4 | 进一步降低权重和激活数据量 | 对模型适配、校准数据和部署算子的要求更高 |

这些名称只是位宽组合的简写，不是对所有 `quant_dtype` 的格式承诺。例如同样是 W8A8，`int`、`mxfp` 和 `fp` 的编码、scale 组织和下游加载方式可能不同。最终方案应写明 `quant_target`、`quant_dtype`、`bit_config`、算法和部署格式。

指定`quant_target`下，权重和激活的全局配置示例：

```yaml
# W8A8：所有线性层默认使用 8 bit 权重和 8 bit 激活
w_bits: 8
a_bits: 8
```

```yaml
# W4A8：所有线性层默认使用 4 bit 权重和 8 bit 激活
w_bits: 4
a_bits: 8
```

未配置的线性层回退到顶层默认值；未配置的 Attention 缓存相关项回退到 16 bit。`attn-cache` 不使用顶层的 `w_bits`/`a_bits` 作为隐式替代，必须分别设置需要量化的 `q`、`k`、`p`、`v` 项。其中 `q` 为 Query、`k` 为 Key、`p` 为 Attention 概率、`v` 为 Value，这些配置覆盖注意力计算中的数据，不应全部等同于推理阶段持久保存的 KV Cache。

## 4. bit_config 文件

### 4.1 基本结构

`bit_config` 是 YAML 文件，通过 `--bit_config /path/to/config.yaml` 传入。文件顶层可以包含：

- `w_bits`、`a_bits`：线性层的全局默认位宽，必须同时出现；
- `attn-linear`、`mlp`、`moe`：按量化目标覆盖线性层位宽；
- `attn-cache`：按 `q`、`k`、`p`、`v` 分别配置 Attention 缓存相关位宽。

一个包含分组和具体投影覆盖的例子：

```yaml
# 顶层默认：W4A8
w_bits: 4
a_bits: 8

attn-linear:
  # 提高输出投影的权重和激活位宽
  o_proj:
    w_bits: 8
    a_bits: 16

mlp:
  # 只覆盖 down_proj；其他 MLP 投影仍使用顶层 W4A8
  down_proj:
    w_bits: 4
    a_bits: 16

moe:
  routed:
    w_bits: 4
    a_bits: 8
  shared:
    w_bits: 8
    a_bits: 8

attn-cache:
  k: 8
  v: 8
  # q、p 未配置，保持 16 bit
```

MoE 配置可以进一步使用 `moe.routed` 和 `moe.shared`，分别覆盖 routed experts 和 shared experts。具体投影名必须以模型适配器实际创建的名称为准，例如 `gate_proj`、`up_proj`、`down_proj`、`q_proj` 或 `o_proj`；写入不存在的投影名不会使该投影自动出现在模型中。

### 4.2 覆盖优先级

线性层位宽按照“具体投影 → 目标分组 → 顶层默认值”解析：

1. 如果目标分组下存在具体投影的完整 `w_bits`/`a_bits`，使用该配置；
2. 否则，如果目标分组本身存在完整 `w_bits`/`a_bits`，使用分组配置；
3. 否则使用顶层 `w_bits`/`a_bits`；
4. 顶层也未配置时，线性层默认为 16 bit。

例如：

```yaml
w_bits: 4
a_bits: 8

mlp:
  w_bits: 8
  a_bits: 8
  down_proj:
    w_bits: 4
    a_bits: 16
```

在上例中，`mlp.gate_proj` 和 `mlp.up_proj` 使用 W8A8，`mlp.down_proj` 使用 W4A16，其他没有分组配置的线性层使用顶层 W4A8。

分组名和投影名由模型适配器消费，不是任意 checkpoint 路径或 glob 匹配规则，也不会自动按 Transformer 层编号生成不同配置。如果多个投影共享同一个输入量化器，其激活位宽也由共享量化器决定。例如通用 gated MLP 的 `gate_proj` 与 `up_proj` 共用输入激活量化器，使用 `gate_proj` 对应的 `a_bits`；不要假定分别填写两个投影的 `a_bits` 就能得到两条独立激活量化路径。

`attn-cache` 的解析方式不同：`q`、`k`、`p`、`v` 分别读取各自的整数值，未出现的项默认为 16。线性层的顶层 W/A 设置不会覆盖这些缓存项。

### 4.3 配置完整性和位宽校验

当前 `BitPolicy` 对 YAML 执行以下校验：

- 所有位宽值必须是整数，并且只能是 4、8 或 16；
- 顶层 `w_bits` 和 `a_bits` 必须同时出现或同时省略；
- 线性层任意嵌套节点只要配置了 `w_bits` 或 `a_bits`，就必须同时配置另一个字段；
- `attn-cache` 中的 `q`、`k`、`p`、`v` 每项单独校验，未配置项使用 16。

以下写法会被拒绝：

```yaml
w_bits: 4
# 缺少 a_bits
```

```yaml
mlp:
  down_proj:
    w_bits: 4
    # 缺少 a_bits
```

应改为完整的成对配置：

```yaml
w_bits: 4
a_bits: 8

mlp:
  down_proj:
    w_bits: 4
    a_bits: 16
```

通过校验只说明配置结构合法，不能说明当前模型支持该目标、投影名、数据类型或部署格式。

## 5. 量化统计粒度

量化统计粒度描述 scale、裁剪范围或共享指数如何从张量统计得到，与 [量化概览中的工作流粒度](01_overview.md#4-工作流粒度) 不同。

| 统计粒度 | 含义 | 当前代码中的典型路径 |
|---|---|---|
| per-tensor | 整个张量共享统计值 | 可由部分激活裁剪算法选择；不是所有量化器的默认方式 |
| per-channel | 每个输出通道或指定通道独立统计 | `int` 权重默认按输出通道计算 scale |
| per-token | 每个 token 独立统计激活范围 | `int` 激活默认按最后一维执行 dynamic per-token quant |
| per-group / block | 固定大小的元素块共享 scale 或指数 | `mxfp`、`fp` 以及部分 HiFloat 编解码路径 |

实际统计粒度由 `quant_dtype`、量化模块、算法和模型适配器共同决定。`bit_config` 只描述位宽，不会把 per-channel 自动改成 per-tensor，也不会把 `granularity=block` 自动解释成 per-block 统计。

### 5.1 与硬件部署格式的关系

统计粒度决定导出的 scale 数量、形状和排列方式，部署平台还会进一步规定权重 dtype、scale dtype、打包方式和文件字段名。因此：

- fake quant 评估通过，不等于导出的权重布局已经满足下游算子要求；
- 同一位宽和同一 `quant_dtype`，不同模型适配器也可能使用不同的 scale 或张量排列；
- `block_size_col`、`scale_dtype` 等参数只有在对应 Block FP 或部署路径读取时才有效；
- 应使用与目标模型和平台匹配的部署配置，并完成最小加载或推理验证。

## 6. 不同命令对方案配置的要求

### 6.1 `eval`

- `eval_mode=bf16` 使用原始 BF16 通路；`bit_config` 不应包含低于 16 bit 的线性层或缓存配置。
- `eval_mode=quant` 会重建量化模块。若配置中没有低于 16 bit 的相关项，量化模块会被构建但量化器关闭，适合进行通路等价性检查。
- `eval_mode=quant` 需要显式指定与模型适配器匹配的 `quant_dtype`；需要验证的 `quant_target` 也应显式指定。
- 使用 `--dump` 时必须使用 `granularity=block`，并保持模型、目标、数据、位宽和 dtype 等配置一致。

### 6.2 `extract_ptq_data` 与 `ptq`

- 两个命令当前都只支持 `granularity=block`，并且一次只处理一个 `quant_target`。
- 数据提取按原始模型前向捕获目标输入，本身不执行低 bit 量化。模型、目标、序列长度和样本条件决定校准数据是否匹配；仅调整位宽或量化算法时，通常可以复用已有数据，但如果改变了模型前向、目标模块或数据采集逻辑，应重新提取。
- `ptq` 读取的数据目录必须对应本次 `extract_ptq_data` 的输出；更换 `quant_target` 后应分别提取并优化。
- `ptq` 的位宽、`quant_dtype` 和算法应与后续加载 PTQ 参数的量化评估、部署导出保持一致。修改这些配置后，需要重新确认已有 PTQ 参数是否适用。

### 6.3 `deploy`

`deploy` 的配置要求取决于工作流粒度：

| 部署粒度 | 方案输入 | 说明 |
|---|---|---|
| `block` | `quant_target`、`quant_dtype`、`bit_config`，以及需要时的 PTQ 参数目录 | 构建量化 block 并导出 blockwise 权重；当前命令要求显式指定 `quant_target` 和 `quant_dtype` |
| `tensor` | `quant_layers_config`、`quant_dtype`，具体由模型适配器校验 | 直接对 checkpoint tensor 进行转换；JSON 选择的模块替代 `quant_target` |

tensorwise 直转量化路径的通用校验目前以 INT W8A8 为主，部分模型适配器提供额外的源格式反量化或部署平台路径。某些适配器的 tensorwise 纯反量化只负责将源权重转换为高精度权重，可以不使用量化选择配置；具体以该适配器的校验为准。不要把 blockwise 的 `quant_target` 配置直接复制到 tensorwise 流程；应同时检查 `quant_layers_config`、`deploy_platform` 和模型适配器要求。

## 7. 配置选择和检查流程

建议按以下顺序确定量化方案：

1. **先确定目标**：明确要量化 MLP、MoE、Attention 线性层还是 Attention Cache，并确认模型适配器支持该目标。
2. **再确定数据类型**：根据目标平台和模型示例选择 `int`、`mxfp`、`hifp` 或 `fp`，不要仅按位宽命名选择。
3. **建立高精度基线**：运行 `eval_mode=bf16`；新模型适配或修改量化通路时，再用无低 bit 配置的 `eval_mode=quant` 做通路等价性检查。
4. **编写最小配置**：先使用全局 `w_bits`/`a_bits` 验证路径，再增加目标分组或具体投影覆盖，便于定位配置问题。
5. **检查命令约束**：确认 `granularity`、`quant_target` 数量、`data_dir`、PTQ 参数目录和部署配置与子命令要求一致。
6. **验证产物**：检查 fake quant 评估结果、PTQ 参数目录、导出权重、scale/offset 等附加张量以及下游加载结果。

执行前可以人工检查以下项目：

- `bit_config` 是否为 YAML mapping，所有位宽是否为 4、8 或 16；
- 线性层每个覆盖节点是否同时包含 `w_bits` 和 `a_bits`；
- `attn-cache` 是否只配置需要量化的 `q/k/p/v` 项；
- `quant_dtype` 是否被目标模型和目标平台支持；
- `quant_target` 是否与模型实际创建的模块名称对应；
- PTQ 数据是否对应本次模型和目标；PTQ 参数、量化评估和部署是否使用一致的位宽、dtype 和算法；
- tensorwise 流程是否误用了 blockwise 的参数目录或模块选择方式。

## 8. 仓库中的参考配置

当前仓库 `amct_pytorch/configs/` 中提供以下 LLM 配置样例：

| 文件 | 用途 | 说明 |
|---|---|---|
| [bf16.yaml](../../../../amct_pytorch/configs/bf16.yaml) | 高精度或默认 16 bit 配置 | 空配置，使用 `BitPolicy` 的 16 bit 默认值 |
| [w8a8.yaml](../../../../amct_pytorch/configs/w8a8.yaml) | 全局 W8A8 | 所有线性层默认 W8A8，未覆盖的缓存项保持 16 bit |
| [w4a8.yaml](../../../../amct_pytorch/configs/w4a8.yaml) | 默认 W4A8，MoE shared 为 W8A8 | routed experts 显式设置 W4A8，shared experts 显式覆盖为 W8A8，并非所有目标统一为 W4A8 |
| [w4a4.yaml](../../../../amct_pytorch/configs/w4a4.yaml) | 全局 W4A4 | 适合用作位宽配置示例，实际可用性仍需模型验证 |
| [example_w4a8.yaml](../../../../amct_pytorch/configs/example_w4a8.yaml) | 分组和具体投影覆盖示例 | 展示 Attention、MLP、MoE 和 KV Cache 的覆盖写法 |
| [qwen3_4b_w8a8_int.json](../../../../amct_pytorch/configs/deploy/qwen/qwen3/qwen3_4b_w8a8_int.json) | tensorwise W8A8 参考 | Qwen3-4B 的 `quant_layers_config` JSON 示例 |

这些文件是仓库样例，不等于对所有模型、设备和部署框架的兼容性承诺。正式使用前，应结合对应模型示例、适配器校验和实际部署验证结果确定方案。

继续阅读：

- [量化概览](01_overview.md)：工作流、目标和处理粒度；
- [量化算法](03_algorithms.md)：PTQ 算法和适用目标；
- [量化工作流总览](../03_workflow/01_overview.md)：命令阶段和输入输出；
- [模型适配说明](../04_model_adaptation/01_overview.md)：模型注册、目标和验证要求；
- [配置参数参考](../06_reference/04_config.md)：CLI 参数和配置字段。

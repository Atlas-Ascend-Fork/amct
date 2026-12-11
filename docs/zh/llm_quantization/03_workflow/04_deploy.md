# 部署导出与验证

> 本文介绍如何将 AMCT LLM checkpoint 导出为部署目录，以及如何检查导出结果和记录精度。Deploy 负责权重转换与文件校验；模型加载、实际推理和下游精度评测需要在目标运行时完成。

## 1. 部署前准备

### 1.1 Deploy 在量化流程中的位置

Deploy 通常位于量化评估之后：

```text
准备 BF16 模型
  ↓
评估 BF16 基线
  ↓
（可选）提取校准数据并执行 PTQ
  ↓
评估量化结果
  ↓
Deploy 导出部署权重
  ↓
下游运行时加载并评测
```

Deploy 命令使用模型 checkpoint、模型名称、部署平台和模块选择 JSON 生成部署目录。Blockwise 工作流的 PTQ 参数及入口限制见第 2 节。模型精度在导出后使用 EvalScope `math_500` 单独评测。

### 1.2 基本命令

```bash
python3 -m amct_pytorch.deploy \
  --model /data/qwen3_6-bf16 \
  --model_name qwen3_6 \
  --granularity tensor \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6/qwen3_6_w8a8_int.json \
  --deploy_platform A3 \
  --output_dir /data/qwen3_6-a3-w8a8
```

常用参数如下：

| 参数 | 说明 |
|---|---|
| `--model` | 本地模型目录。目录中应包含 `config.json` 和 safetensors 权重；通常还需要 tokenizer 文件。 |
| `--model_name` | AMCT 已注册的模型名称，例如 `qwen3_6`、`qwen3_6_moe`、`glm5_2`、`deepseek_v4`、`deepseek_v4_1`。 |
| `--granularity tensor` | Deploy 命令使用 tensor 粒度，必须显式传入。 |
| `--quant_layers_config` | 模块选择 JSON，必须提供。JSON 同时声明待量化模块、dtype 和位宽。 |
| `--deploy_platform` | `A3` 或 `ascend950`。不填写时公共路径默认按 A3 检查，DeepSeek 部署建议显式填写。 |
| `--output_dir` | 导出目录，必须是新目录或空目录，不能与源目录重叠。 |
| `--trust_remote_code` | 是否允许 Transformers 加载远程模型代码，默认关闭；需要自定义模型代码时再开启。 |

结构化 tensor JSON 同时定义模块选择和位宽配置，因此通常不需要同时传入 `--quant_target`、`--bit_config` 或 `--quant_dtype`。

### 1.3 模型和目录要求

使用前确认：

- 源目录是未量化、未旋转的 BF16 checkpoint；普通路径不接受已经带有量化声明或旋转权重的目录。
- 权重使用 safetensors 格式，可以是单文件 `model.safetensors`，也可以带 `model.safetensors.index.json` 的多分片 checkpoint。
- 输出目录与源目录分离，并且为空。
- JSON 中的模块名称与 checkpoint 的真实 tensor key 一致，包括模型前缀和大小写。

DeepSeek V4/V4.1 有专属的源权重处理逻辑，可以处理特定的官方 FP8 来源；这不代表任意低比特 checkpoint 都能直接作为 Deploy 输入。

## 2. Blockwise 导出

Blockwise 按 Transformer block 逐层处理模型，适合回载 PTQ 参数后导出量化权重的场景。其工作流粒度为 `--granularity block`；这里的 block 指模型层的处理单位，与量化数据格式中的分组大小不同。

> **入口限制**：当前 Deploy 命令入口仅接受 tensor 粒度，直接传入 block 会在参数检查阶段报错。以下介绍 Blockwise 工作流的配置和处理流程；命令行导出请使用第 3 节的 Tensorwise 路径。

### 2.1 配置说明

准备源模型、模型名称和独立输出目录，并根据模型支持范围选择以下配置：

| 参数 | 说明 |
|---|---|
| `--granularity block` | Blockwise 工作流的粒度设置。 |
| `--quant_target` | 必须指定量化目标，可选 `mlp`、`moe`、`attn-linear`、`attn-cache`；实际可用目标由模型适配范围决定。 |
| `--quant_dtype` | 必须指定量化数据类型，例如 `int`、`mxfp`、`hifp`；导出能力需与模型和目标运行时匹配。 |
| `--bit_config` | YAML 位宽配置，与量化评估或 PTQ 使用的配置保持一致。未配置低 bit 位宽的部分默认保持高精度。 |
| `--moe_mlp_param_dir` | `mlp` 或 `moe` 对应的 PTQ 参数目录。 |
| `--attn_linear_param_dir` | `attn-linear` 对应的 PTQ 参数目录。 |
| `--attn_cache_param_dir` | `attn-cache` 对应的 PTQ 参数目录。 |

Blockwise 使用量化目标和位宽配置组织导出。PTQ 参数目录应与源模型、量化目标、数据类型和位宽一致；未提供目录或缺少对应参数文件的部分使用直接量化配置。需要导出 PTQ 优化结果时，应确认参数文件完整，避免遗漏优化参数。

### 2.2 处理流程

1. **准备配置**：选定模型、量化目标、数据类型和位宽；完成 PTQ 时，同时准备对应的参数目录。
2. **逐层处理**：加载每个 block 的源权重，构建量化模块，并回载可用的 PTQ 参数。导出阶段使用已有参数，不执行 PTQ 优化。
3. **保存权重**：各 block 的导出数据写入 `layer_*.safetensors`；没有被替换的源权重写入 `rest_*.safetensors`。
4. **完成目录**：更新 `model.safetensors.index.json` 和 `config.json`，复制 tokenizer 等支持文件，供目标运行时加载和评测。

Blockwise 处理全部模型层，输出包含量化结果和其余模型权重。`deployment_validation.json` 的自动校验属于 Tensorwise 路径；Blockwise 产物仍需检查索引、分片和配置，并在目标运行时验证加载及精度。

## 3. Tensorwise 导出

### 3.1 导出流程

Tensorwise Deploy 使用 `--granularity tensor`，按照模型适配关系和选择配置，将 checkpoint 转换为可供下游运行时加载的部署目录。整体流程如下：

```text
model_name + checkpoint + quant_layers_config
                         ↓
                 解析并校验 Deploy 配置
                         ↓
                 模型注册表 → 模型适配器
                         ↓
                 校验源模型并准备部署计划
                         ↓
                 加载 checkpoint 与权重索引
                         ↓
                 按部署计划转换 tensor 权重
                         ↓
                 生成部署权重和配套配置
                         ↓
                 校验部署产物
                         ↓
                 下游运行时加载与评测
```

Deploy 先解析并校验选择配置，再通过模型注册表构建对应的模型适配器。适配器确认源模型和可用部署模块后，Deploy 读取 checkpoint 索引，按部署计划转换目标 tensor，生成权重、索引、配置和量化说明，并对部署目录进行校验。

### 3.2 配置 JSON

示例：

```json
{
  "quant_layers": [
    {
      "pattern": "model.language_model.layers.*.mlp.gate_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    },
    {
      "pattern": "model.language_model.layers.*.mlp.up_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    },
    {
      "pattern": "model.language_model.layers.*.mlp.down_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    }
  ],
  "ignore_layers": [
    "model.language_model.embed_tokens",
    "model.language_model.norm",
    "lm_head",
    "mtp.layers.*"
  ]
}
```

字段说明：

| 字段 | 说明 |
|---|---|
| `quant_layers` | 待量化模块规则，不能为空。tensor Deploy 使用结构化对象规则。 |
| `pattern` | 大小写敏感的模块 glob，例如 `model.layers.*.mlp.gate_proj`。不要添加 `.weight` 后缀。 |
| `quant_dtype` | 支持 `int`、`mxfp`、`hifp`，最终是否可用还取决于平台和模型适配器。 |
| `w_bits` | 权重位宽，支持 4 或 8。 |
| `a_bits` | 激活位宽，支持 4 或 8。 |
| `ignore_layers` | 明确排除的模块，优先级高于 `quant_layers`。可用于排除 embedding、`lm_head` 和 MTP 模块。 |

配置规则：

- 所有量化规则必须使用同一套完整方案，不能在同一次导出中混用 dtype 或位宽方案。
- 每条量化规则都应至少命中一个真实模块；零命中会报错。零命中的 ignore 规则只产生警告。
- 一个模块不能同时被多条未忽略的量化规则命中。
- ignore 后不能一个模块都不剩。
- 模型适配器可能要求成组选择，例如完整的 QKV、QKVO、MLP projection 或全部 MoE expert。
- MTP 模块不能被通用 Deploy 量化，通常应加入 `ignore_layers`。

### 3.3 常用部署方案

| 方案 | 平台 | 主要输出 | 适用说明 |
|---|---|---|---|
| `int/W8A8` | A3、`ascend950` | INT8 weight、BF16 scale 和 zero offset | 通用的整型方案。 |
| `int/W4A8` | A3、`ascend950` | INT4 packed weight、BF16 scale 和 zero offset | 权重压缩方案。 |
| `mxfp/W8A8` | `ascend950` | FP8 E4M3 weight、E8M0 分组 scale | 输入维度需要满足 32 列分组。 |
| `hifp/W8A8` | `ascend950` | UINT8 HiFloat8 weight、FP32 scale | 华为自研 HiFloat 格式。 |

一次导出只选择一套方案。平台支持方案不等于每个模型都支持该方案：例如 GLM5.2 当前校验要求 W8A8，DeepSeek V4/V4.1 对可用 dtype 还有额外限制。

MXFP 的逻辑输入维度必须能被 32 整除。INT 的 scale 必须为有限正数，offset 为全零；MXFP 和 HiFloat8 不生成 offset。

**模型适配范围**：已支持 Tensorwise 导出可部署模型，具体支持范围及矩阵详情请参见[支持矩阵](../04_model_adaptation/03_support_matrix.md)。

### 3.4 MoE 和特殊来源

标准 packed MoE 权重可以展开为逐 expert 的 `gate_proj`、`up_proj`、`down_proj`，前提是 checkpoint 的布局和 config 中的 expert 数量符合约定。其他 MoE 布局需要模型适配器专门处理。

对于普通 BF16 checkpoint，通用路径要求选中的 weight 是非空二维 BF16 tensor。DeepSeek V4/V4.1 可以读取特定源格式的 scale，先还原源权重，再写出目标量化格式；缺少配套 scale 或 shape 不匹配时会失败。

HiFloat8 需要 native `torch_npu` 支持。通用 `hifp` dtype 当前没有通用的 8-bit `export_deploy()` 实现，不能仅因为 JSON 和平台检查通过，就认为所有模型都支持 HiFloat8。

## 4. 输出产物

### 4.1 目录示例

```text
<output_dir>/
├── config.json
├── model.safetensors 或多个源分片
├── model.safetensors.index.json
├── quant_model_description.json                 # 量化 tensor 描述文件，BF16 纯反量化不生成
├── deployment_validation.json                      # 专用导出自检报告
├── tokenizer.json / tokenizer_config.json
└── 其他支持文件
```

Tensorwise 导出通常复用源分片文件名。多分片 checkpoint 使用具体的 `model.safetensors.index.json` 记录 tensor 到分片的映射；单文件 checkpoint 可以没有 index 文件。`layer_*.safetensors` 和 `rest_*.safetensors` 用于 blockwise 导出，tensorwise 目录通常不包含这两类文件。纯反量化为 BF16 时不生成 `quant_model_description.json`，因为该文件只描述量化 tensor 的部署类型。

### 4.2 文件作用

| 文件 | 作用 |
|---|---|
| `*.safetensors` | 保存实际部署 tensor。选中模块会包含量化 weight 和所需 scale；未选中模块通常保持浮点。 |
| `model.safetensors.index.json` | 记录每个 tensor 属于哪个 shard，并更新 `metadata.total_size`。 |
| `config.json` | 保存模型结构和下游运行时需要的配置。不同 adapter 的刷新方式可能不同。 |
| `quant_model_description.json` | 量化导出的 tensor 描述文件，说明每个 tensor 是 `FLOAT` 还是哪种量化类型，例如 `W8A8_DYNAMIC`、`W8A8_MXFP8`、`W8A8_HIFP8`。BF16 纯反量化不生成该文件。 |
| `deployment_validation.json` | 保存 Deploy 侧的静态校验结果、统计信息和错误明细。 |
| tokenizer 等支持文件 | 由源目录复制，供下游加载和推理使用。 |

### 4.3 `config.json` 的注意事项

不同模型的配置刷新方式可能不同：

- 部分 Qwen/GLM tensor 导出会保留源 `config.json`，量化描述主要记录在 `quant_model_description.json`。
- DeepSeek 适配器会根据 INT 或 HiFloat8 路径更新配置。
- Transformers、vLLM 或其他下游框架能否加载，取决于运行时版本和对应插件，需要在目标环境中验证。

## 5. 部署验证

### 5.1 自动校验

Tensorwise 导出完成后会生成 `deployment_validation.json`。量化导出重点检查：

- `quant_model_description.json`、`model.safetensors.index.json` 和 `*.safetensors` 文件是否存在且可读取；
- `model.safetensors.index.json` 是否覆盖所有 tensor，是否引用了不存在或未使用的 shard；
- tensor 名称是否重复、缺失或多余；
- 量化 weight、scale、offset 的 dtype 和 shape 是否符合方案；
- INT scale 是否有限且为正、offset 是否全零；
- MXFP 分组维度是否满足 32；
- `quant_model_description.json`、`config.json`、`model.safetensors.index.json` 和真实 tensor 是否一致；
- MTP 是否保持浮点；
- `model.safetensors.index.json` 的 `metadata.total_size` 是否正确。

BF16 纯反量化会跳过量化描述文件检查，并使用专用报告记录 `mode`、`errors`、`tensor_count`、`total_tensor_bytes` 和 `shards`。

量化报告中最重要的字段是：

```text
status                  passed 或 failed
selected_modules        选中的模块数
tensor_count            输出 tensor 总数
dynamic_tensor_count    量化相关 tensor 数
float_tensor_count      浮点 tensor 数
contract                当前 dtype、位宽、量化类型和 group size
error_counts            各类错误数量
errors                  错误明细
```

`status` 为 `passed` 表示 AMCT 侧的部署产物校验通过。下游运行时加载和模型精度需要分别验证。

### 5.2 交付前检查

建议按以下顺序检查：

1. 确认模型名称、checkpoint 前缀、JSON 和平台相互匹配。
2. 确认 `deployment_validation.json` 的 `status` 为 `passed`。
3. 检查 index 中的 shard 都存在，输出目录中没有未被引用的权重文件。
4. 抽查一个量化模块的 weight、scale 和 offset（如果方案需要）。
5. 在目标推理框架中实际加载并运行短文本生成。
6. 在相同评估协议下比较 BF16 和 Deploy 模型的精度。

目标运行时的启动方式取决于硬件、框架和插件版本。确认短文本生成正常后，再按第 5.3 节运行 EvalScope `math_500` 评测。

### 5.3 模型评测结果

本节汇总两组模型评测结果，分别对应 HY3 与 DeepSeek V4.1 Flash 的量化评测。两组评测采用不同的评测环境和评测模式，表中数值统一以百分比表示。

**第一组：HY3**

第一组基于 A3 平台和 BF16 开源权重，以 No-thinking 模式评测，使用官方推荐超参 top_p=1.0、temperature=0.9、top_k=-1，基线为 BF16。

| 模型格式及量化算法       | MMLU-Pro | CMMLU | MATH500 | GPQA-Diamond | Humaneval+ | LiveCodeBench | LongBench v2 (short) |
|-----------------|---:|---:|---:|---:|---:|---:|---:|
| BF16（基线）        | 82.46% | 89.87% | 96.4% | 75.25% | 86.59% | 60% | 61.11% |
| MOE W4A4@MXFP4 FlatQuant| 81.57% | 89.61% | 95.8% | 74.75% | 86.59% | 60.19% | 61.67% |

**第二组：DeepSeek V4.1 Flash**

第二组使用 VLLM 单机框架，采样参数为 temperature=0.95、topp=1.0、max_tokens=32768；以 Baseline 为基线，Baseline 和量化方案均采用 thinking 模式。

| 模型格式及量化算法 | MMLU-Pro | CMMLU | MATH500 | GPQA-Diamond | Humaneval+ | LiveCodeBench | LongBench v2 (short) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline（基线） | 87.81% | 92.1% | 97.8% | 88.38% | 95.12% | 88.34% | 68.33% |
| Attn-Linear W8A8@MXFP8<br/>MoE W4A4@MXFP4 | 87.6% | 92.19% | 96.8% | 87.88% | 94.51% | 88.53% | 68.33% |

## 6. 常见限制

| 问题 | 处理建议 |
|---|---|
| Deploy 命令报粒度错误 | 当前命令入口仅接受 tensor 粒度；Blockwise 配置及入口限制见第 2 节。 |
| 找不到 `quant_layers_config` | 检查路径，并确认 JSON 使用结构化规则。 |
| pattern 零命中 | 根据 `model.safetensors.index.json` 检查真实 tensor 前缀、大小写和是否误写 `.weight`。 |
| 选中模块不支持 | 查看对应模型的候选模块和成组要求。 |
| 混用 dtype 或位宽 | 一次导出只能使用一套完整方案。 |
| A3 使用 MXFP 或 HiFloat | A3 公共方案只支持 INT；MXFP/HiFloat 选择 `ascend950`，并确认模型适配器支持。 |
| MXFP 维度错误 | 检查逻辑输入维度是否能被 32 整除。 |
| MTP 被量化 | 在 `ignore_layers` 中排除 MTP 模块。 |
| 缺少 source scale | 对于 DeepSeek 等特殊来源，检查 weight 与 `.scale` 是否同时存在且 shape 匹配。 |
| HiFloat8 导出失败 | 确认使用了提供 HiFloat8 专属 converter 的模型，并具备 native `torch_npu` 支持。 |
| 输出目录已存在文件 | 使用新的空目录；失败后的残留目录不要直接复用。 |
| validation 失败 | 先查看 `error_counts` 和 `errors`，修正输入或配置后重新导出。 |

### 6.1 当前边界

- `deployment_validation.json=passed` 只表示 AMCT 侧文件和 tensor contract 通过。
- Deploy 不自动执行下游 benchmark，也不自动输出性能数据；精度需要在目标运行时中使用 EvalScope `math_500` 单独评测。
- 不同模型的模块名称、成组约束、特殊源格式和 HiFloat8 能力不同，应以对应 adapter 和配置样例为准。
- Blockwise 工作流按 block 处理并回载 PTQ 参数；当前 Deploy 命令入口支持 Tensorwise，Blockwise 的入口限制见第 2 节。
- 下游 runtime 的具体版本、算子支持和实际性能需要单独验证。

关键实现位置供复核：

```text
amct_pytorch/cli/llm/args.py                                      # 命令行参数定义与校验
amct_pytorch/workflows/llm_deploy.py                              # Deploy 工作流编排
amct_pytorch/common/models/llm/common/deployment/deploy_selection.py # 量化模块选择与匹配校验
amct_pytorch/common/models/llm/common/deployment/schemes.py       # dtype、位宽和部署方案约束
amct_pytorch/common/models/llm/common/deployment/deploy_export.py # tensorwise 权重转换与产物写出
amct_pytorch/common/models/llm/common/deployment/deploy_validation.py # 导出目录和 tensor contract 校验
amct_pytorch/common/models/llm/common/deployment/packed_expert_export.py # packed MoE expert 权重展开与导出
```

这些路径用于复核实现，日常使用 Deploy 时通常只需要关注命令参数、选择 JSON、导出目录和验证报告。

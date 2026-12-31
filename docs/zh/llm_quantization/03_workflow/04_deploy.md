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

Deploy 默认使用 Blockwise 逐层导出，PTQ 参数及命令见第 2 节；Tensorwise 使用 `--granularity tensor`、源布局配置（`--source_config`）和模块选择 JSON（`--quant_layers_config`），详见第 3 节。模型精度在导出后使用 EvalScope `math_500` 单独评测。

> 深入了解声明式源权重解析与通用格式转换引擎原理，可参阅 [AMCT 通用权重格式转换与 Tensorwise 部署总览](../../../../examples/weight_conversion/generic_weight_conversion_and_tensorwise_deploy.md)、[`source_config.json` 与 `ConfigSourceLayout` 编写指南](../../../../examples/weight_conversion/source_config_guide.md) 与 [格式转换路径说明](../../../../examples/weight_conversion/format_conversion_paths.md)。

### 1.2 基本命令

```bash
python3 -m amct_pytorch.deploy \
  --model /data/qwen3_6-bf16 \
  --model_name qwen3_6 \
  --device cpu \
  --granularity tensor \
  --source_config amct_pytorch/configs/deploy/common/source_standard_bf16.json \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6/qwen3_6_w8a8_int.json \
  --deploy_platform A3 \
  --output_dir /data/qwen3_6-a3-w8a8
```

Tensorwise 常用参数如下：

| 参数 | 说明 |
|---|---|
| `--model` | 本地模型目录。目录中应包含 `config.json` 和 safetensors 权重；通常还需要 tokenizer 文件。 |
| `--model_name` | AMCT 已注册的模型名称，例如 `qwen3_6`、`qwen3_6_moe`、`hy_v3`、`glm5_2`、`glm5_3`、`deepseek_v4`、`deepseek_v4_1`、`inkling2_mini`、`kimi_k3`。 |
| `--device` | 执行设备；INT8 / MXFP / BF16 导出推荐使用 `cpu`（零 NPU 显存占用），HiFP8 需在支持原生 `torch_npu.hifloat8` 的 Ascend950 环境执行。 |
| `--granularity tensor` | Deploy 命令使用 tensor 粒度，必须显式传入。 |
| `--source_config` | 源权重物理布局与数值格式声明 JSON，**Tensorwise 部署必填**。标准 BF16 模型可直接复用 `amct_pytorch/configs/deploy/common/source_standard_bf16.json`（含 2-D 独立专家 MoE）或 `common/source_standard_bf16_packed_moe.json`（3-D 连续打包 MoE）；原生低精度源模型使用各自目录下的 `source_config.json`。 |
| `--quant_layers_config` | 模块选择 JSON，必须提供。JSON 同时声明待量化模块、dtype 和位宽（或纯 BF16 反量化模式）。 |
| `--deploy_platform` | `A3` 或 `ascend950`。不填写时公共路径默认按 A3 检查，DeepSeek 部署建议显式填写。 |
| `--output_dir` | 导出目录，必须是新目录或空目录，不能与源目录重叠。 |
| `--trust_remote_code` | 是否允许 Transformers 加载远程模型代码，默认关闭；需要自定义模型代码时再开启。 |

`--source_config` 与 `--quant_layers_config` 职责正交：前者描述源 checkpoint 中的物理键、格式、scale 与专家切片规则，后者描述逻辑模块选层与目标量化方案。结构化 tensor JSON 同时定义模块选择和位宽配置，因此通常不需要同时传入 `--quant_target`、`--bit_config` 或 `--quant_dtype`。

### 1.3 模型和目录要求

使用前确认：

- 源目录未经过旋转处理且不是已部署产物（不含 `is_rot_used` / `rot.safetensors` / `quant_model_description.json`）；
- 权重使用 safetensors 格式，可以是单文件 `model.safetensors`，也可以带 `model.safetensors.index.json` 的多分片 checkpoint；
- 已为源权重准备匹配的 `--source_config` JSON（标准 BF16 复用 `common/source_standard_bf16*.json`，DeepSeek V4/V4.1、GLM-5.3-Flash、Kimi-K3、Inkling-2-Mini 等官方低比特源格式使用各自模型目录下的 `source_config.json`）；
- 输出目录与源目录分离，并且为空；
- JSON 中的模块名称与逻辑投影名（含模型前缀和大小写）一致。

## 2. Blockwise 导出

Blockwise 按 Transformer block 逐层处理模型，适合回载 PTQ 参数后导出量化权重的场景。其工作流粒度为 `--granularity block`；这里的 block 指模型层的处理单位，与量化数据格式中的分组大小不同。

以下命令沿用 [Qwen3 PTQ 示例](../../AMCT_Pytorch_LLM.md#ptq)的位宽配置和算法。请将模型和 PTQ 参数路径替换为实际目录。

```bash
python -m amct_pytorch.deploy \
  --trust_remote_code \
  --model /path/to/model \
  --model_name qwen3 \
  --granularity block \
  --quant_target mlp \
  --quant_dtype int \
  --bit_config amct_pytorch/configs/example_w4a8.yaml \
  --algos lwc lac \
  --moe_mlp_param_dir ./outputs/qwen3_ptq/ptq_params/qwen3/mlp \
  --output_dir ./outputs/qwen3_deploy
```

### 2.1 配置说明

准备源模型、模型名称和独立输出目录，并根据模型支持范围选择以下配置：

| 参数 | 说明 |
|---|---|
| `--granularity block` | Blockwise 工作流的粒度设置。 |
| `--quant_target` | 必须指定量化目标，可选 `mlp`、`moe`、`attn-linear`、`attn-cache`；实际可用目标由模型适配范围决定。 |
| `--quant_dtype` | 必须指定量化数据类型，例如 `int`、`mxfp`、`hifp`；导出能力需与模型和目标运行时匹配。 |
| `--bit_config` | YAML 位宽配置，与量化评估或 PTQ 使用的配置保持一致。未配置低 bit 位宽的部分默认保持高精度。 |
| `--algos` | 与 PTQ 使用的算法保持一致，例如 `lwc lac`。 |
| `--moe_mlp_param_dir` | `mlp` 或 `moe` 对应的 PTQ 参数目录。 |
| `--attn_linear_param_dir` | `attn-linear` 对应的 PTQ 参数目录。 |
| `--attn_cache_param_dir` | `attn-cache` 对应的 PTQ 参数目录。 |

Blockwise 使用量化目标和位宽配置组织导出。PTQ 参数目录应与源模型、量化目标、数据类型和位宽一致；未提供目录或缺少对应参数文件的部分使用直接量化配置。需要导出 PTQ 优化结果时，应确认参数文件完整，避免遗漏优化参数。

Blockwise 不使用 `--quant_layers_config`。传入时完全忽略：不校验路径是否存在、不告警、不清空。

### 2.2 处理流程

1. **准备配置**：选定模型、量化目标、数据类型和位宽；完成 PTQ 时，同时准备对应的参数目录。
2. **逐层处理**：加载每个 block 的源权重，构建量化模块，并回载可用的 PTQ 参数。导出阶段使用已有参数，不执行 PTQ 优化。
3. **保存权重**：各 block 的导出数据写入 `layer_*.safetensors`；没有被替换的源权重写入 `rest_*.safetensors`。
4. **完成目录**：更新 `model.safetensors.index.json`，生成 `quant_model_description.json`，原样复制 `config.json`、tokenizer 等支持文件，供目标运行时加载和评测。

Blockwise 处理全部模型层，输出包含量化结果和其余模型权重。`deployment_validation.json` 的自动校验属于 Tensorwise 路径；Blockwise 产物仍需检查索引、分片和配置，并在目标运行时验证加载及精度。

## 3. Tensorwise 导出

### 3.1 导出流程（声明式源解析 + 通用权重格式转换）

Tensorwise Deploy 使用 `--granularity tensor` 与必传 `--source_config`，统一通过 **`ConfigSourceLayout` + 通用权重格式转换（Generic Conversion）** 四阶段流水线完成导出，不再按模型维护独立 Python Layout 或私有格式转换分支：

```text
model_name + checkpoint + --source_config + --quant_layers_config
                         ↓
  阶段 1 · 零权重加载源扫描（ConfigSourceLayout + 三层透传守卫）
                         ↓
  阶段 2 · 统一选层与模型约束校验（模型注册表 → 适配器能力/成组校验）
                         ↓
  阶段 3 · 通用格式转换图规划与两阶段透传分流（0 跳透传 / 1 跳直转 / BF16 中转）
                         ↓
  阶段 4 · 逐分片流式写出（shard_writer）+ 元数据刷新与静态契约闭环校验
                         ↓
                 下游运行时加载与评测
```

核心阶段职责：

1. **源扫描（零权重内存）**：`ConfigSourceLayout` 仅读取 `source_config.json`、`config.json`、权重索引和 SafeTensors 文件头，解析物理键、源数值格式、辅助 scale 绑定及 3-D 专家切片，并通过三层守卫拦截孤儿辅助张量或未消费低精度张量。
2. **统一选层与约束校验**：将 `quant_layers_config` 作用到解析出的逻辑模块集合，由对应模型适配器执行平台能力、候选范围、融合组/专家组成组完整性及混精一致性校验。
3. **通用格式转换图规划**：通过 `weight_conversion_graph` 自动规划单权重最短路径——同格式走 0 跳原码透传，兼容格式走 1 跳无损直转（如 `Block FP8 (32×32 UE8M0) → MXFP8`、`MXFP4 → MXFP8`），跨格式走经 `BF16` 中转的 2 跳路径（`to_bf16` → 目标量化）；未选中的 2-D 恒等 BF16/FP32 权重并入透传集合，未选中的低精度权重自动反解为 BF16。
4. **流式写片与闭环自检**：`shard_writer` 按源分片顺序流式写出部署权重（有界句柄缓存、原子写盘），刷新 `model.safetensors.index.json`、`quant_model_description.json` 与清理后的 `config.json`，最后执行 `deployment_validation.json` 静态契约校验。

### 3.2 源布局配置（`--source_config`）与选层配置（`--quant_layers_config`）

`--source_config` 与 `--quant_layers_config` 必须配套传入：

- **`--source_config` 选型**：
  - 全部 2-D `.weight` 为 BF16（含 Dense 模型与 `Hy3` 等独立 2-D 专家 MoE）：直接复用 `amct_pytorch/configs/deploy/common/source_standard_bf16.json`。
  - BF16 + 标准 3-D 连续堆叠专家（`gate_up_proj` 前半 gate / 后半 up + `down_proj`，如 `Qwen3.5/3.6 MoE`）：直接复用 `amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json`。
  - 原生低精度或特殊排布模型：使用各自模型目录下的 `source_config.json`（如 `deepseek/deepseekv4/source_config.json`、`deepseek/deepseek4_1/source_config.json`、`glm/glm5_3/source_config.json`、`inkling/inkling2_mini/source_config.json`、`kimi/kimi_k3/source_config.json`）。完整 v1 协议规范与编写方法见 [`source_config_guide.md`](../../../../examples/weight_conversion/source_config_guide.md)。
- **`--quant_layers_config` 示例**：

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

- 标准单方案导出应保持同一套 dtype 和位宽；支持混精的模型（如 GLM-5.3-Flash、DeepSeek V4.1 的 MXFP 混精）允许不同层选用不同位宽，但融合组和同层路由专家须满足模型适配器的一致性约束。
- 每条量化规则都应至少命中一个真实模块；零命中会报错。零命中的 ignore 规则只产生警告。
- 一个模块不能同时被多条未忽略的量化规则命中。
- ignore 后不能一个模块都不剩。
- 模型适配器可能要求成组选择，例如完整的 QKV、QKVO、MLP projection 或全部 MoE expert。
- MTP 模块不能被通用 Deploy 量化，通常应加入 `ignore_layers`。

### 3.3 常用部署方案

| 方案 | 平台 | 主要输出 | 适用说明 |
|---|---|---|---|
| `int/W8A8` | A3、`ascend950` | INT8 weight、BF16 scale 和 zero offset | 通用的整型方案。 |
| `mxfp/W8A8` | `ascend950` | FP8 E4M3 weight、E8M0 分组 scale | 输入维度需要满足 32 列分组。 |
| `mxfp/W4A8` / `mxfp/W4A4` | `ascend950` | E2M1 packed weight、E8M0 分组 scale | 常见于 MoE 专家权重压缩及与 `mxfp/W8A8` 混精部署。 |
| `hifp/W8A8` | `ascend950` | UINT8 HiFloat8 weight、FP32 scale | 华为自研 HiFloat8 格式，需原生 `torch_npu` 环境。 |

平台支持方案不等于每个模型都支持该方案：单方案模型一次导出只使用一套 dtype/位宽，支持混精的模型（如 Qwen3.5/3.6 MoE、GLM-5.3-Flash、DeepSeek V4/V4.1、Inkling-2-Mini、Kimi-K3）需满足模型适配器对融合组与专家组的一致性校验。

MXFP 的逻辑输入维度必须能被 32 整除。INT 的 scale 必须为有限正数，offset 为全零；MXFP 和 HiFloat8 不生成 offset。

**模型适配范围**：已支持 Tensorwise 导出可部署模型，具体支持范围及矩阵详情请参见[支持矩阵](../04_model_adaptation/03_support_matrix.md)及[已验证源配置矩阵](../../../../examples/weight_conversion/source_config_guide.md#已验证可用模型与配套-source_configjson-矩阵)。

### 3.4 MoE 声明式展开与多源格式特例

- **3-D 堆叠 MoE 声明式展开**：在 `--source_config` 中通过 `layout.expert_axis=0` 与 `layout.split`（`mode: "contiguous"` 或 `"interleaved"`）声明专家堆叠与门控切分后，`ConfigSourceLayout` 自动展开为独立 2-D 逻辑投影并按目标格式转换，无需编写模型专属展开代码（未选中的 3-D 专家同样走 0 跳切片写出独立 2-D BF16）。
- **多源低精度格式支持**：通用格式转换引擎统一支持 `BF16`、`FP32`、`Block FP8`（`UE8M0` / `float` scale）、`MXFP4`（含 `.weight_packed`）、`MXFP8` 与 `NVFP4` 源权重，按转换图自动选择 0 跳透传、1 跳直转或 `to_bf16` 中转；缺少配套 scale 或网格形状不匹配会在扫描规划期立即阻断。导出后统一由 `strip_source_quantization_config()` 清理源 `quantization_config` 与 `expert_dtype`，并跳过拷贝源 `hf_quant_config.json`。
- **已知特例**：
  - **Inkling-2-Mini 整模 BF16 反量化**：当 `--quant_layers_config` 为 `{"mode": "dequantize", "output_dtype": "bf16"}`（如 `amct_pytorch/configs/deploy/inkling/inkling2_mini/inkling2_mini_bf16.json`）时，走专用整模反量化计划与 `validate_bf16_export()` 校验，不生成 `quant_model_description.json`。
  - **HiFloat8（`hifp/W8A8`）**：通用转换图已支持 `bf16_to_hifp8`，但运行依赖原生 `torch_npu.hifloat8`（`ascend950` 平台）且受模型适配器 `get_deploy_capabilities()` 与分组策略约束，不能仅因 JSON 语法正确就假定所有模型或纯 CPU 环境均支持。

## 4. 输出产物

### 4.1 目录示例

#### Blockwise

```text
<output_dir>/
├── config.json                       # 原样复制
├── layer_000.safetensors             # 逐层导出的权重、缓存及 structure / activation 参数
├── layer_001.safetensors
├── rest_00000.safetensors            # 未被替换的源权重
├── model.safetensors.index.json
├── quant_model_description.json
├── tokenizer.json / tokenizer_config.json
└── 其他支持文件
```

#### Tensorwise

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

Tensorwise 导出通常复用源分片文件名。多分片 checkpoint 使用具体的 `model.safetensors.index.json` 记录 tensor 到分片的映射；单文件 checkpoint 可以没有 index 文件。纯反量化为 BF16 时不生成 `quant_model_description.json`，因为该文件只描述量化 tensor 的部署类型。

### 4.2 文件作用

| 文件 | 作用 |
|---|---|
| `*.safetensors` | 保存实际部署 tensor。tensorwise 选中模块会包含量化 weight 和所需 scale，未选中模块通常保持浮点；blockwise 还会导出 structure / activation 参数（如 `let_scale`、`left_trans`、`transform_weight`、`lac_*`）和 cache 参数（如 `q_cache.*`）。 |
| `model.safetensors.index.json` | 记录每个 tensor 属于哪个 shard，并更新 `metadata.total_size`。 |
| `config.json` | 保存模型结构和下游运行时需要的配置。blockwise 原样复制；tensorwise 由 adapter 刷新或保留源文件。 |
| `quant_model_description.json` | 量化导出的 tensor 描述文件，说明每个 tensor 是 `FLOAT` 还是哪种量化类型，例如 `W8A8_DYNAMIC`、`W8A8_MXFP8`、`W8A8_HIFP8`。BF16 纯反量化不生成该文件。 |
| `deployment_validation.json` | tensorwise 导出生成，保存 Deploy 侧的静态校验结果、统计信息和错误明细；blockwise 不生成。 |
| tokenizer 等支持文件 | 由源目录复制，供下游加载和推理使用。 |

### 4.3 `config.json` 的注意事项

Blockwise 原样复制 `config.json`，不写入 `quantization_config` 或 `cache_format`。Tensorwise 导出时，不同模型的配置刷新方式可能不同：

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

1. Blockwise 检查量化目标、位宽和 PTQ 参数目录。Tensorwise 确认模型名称、checkpoint 前缀、JSON 和平台相互匹配。
2. Tensorwise 确认 `deployment_validation.json` 的 `status` 为 `passed`。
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
| 缺少 `--quant_target` 或 `--quant_dtype` | 默认使用 Blockwise，需同时指定这两个参数。若要按 JSON 规则导出，请传入 `--granularity tensor`。 |
| 缺少 `--source_config` 或源规则校验失败 | Tensorwise Deploy 必须显式传入匹配的 `--source_config` JSON；标准 BF16 复用 `common/source_standard_bf16.json`（或 `common/source_standard_bf16_packed_moe.json`），原生低精度模型使用各自目录下的 `source_config.json`，详见 [`source_config_guide.md`](../../../../examples/weight_conversion/source_config_guide.md)。 |
| 找不到 `quant_layers_config` | 检查路径，并确认 JSON 使用结构化规则。 |
| pattern 零命中 | 根据 `model.safetensors.index.json` 检查真实 tensor 前缀、大小写和是否误写 `.weight`。 |
| 选中模块不支持 | 查看对应模型的候选模块和成组要求。 |
| 混用 dtype 或位宽 | 确认模型适配器是否允许混精；不支持混精的模型一次导出只能使用一套方案，支持混精的模型仍需满足融合组与专家组规格一致。 |
| A3 使用 MXFP 或 HiFloat | A3 公共方案只支持 INT；MXFP/HiFloat 选择 `ascend950`，并确认模型适配器支持。 |
| MXFP 维度错误 | 检查逻辑输入维度是否能被 32 整除。 |
| MTP 被量化 | 在 `ignore_layers` 中排除 MTP 模块。 |
| 缺少 source scale | 对于 DeepSeek 等特殊来源，检查 weight 与 `.scale` 是否同时存在且 shape 匹配。 |
| HiFloat8 导出失败 | 确认平台为 `ascend950`、对应模型适配器能力声明支持 `hifp`，且运行环境具备 native `torch_npu` HiFloat8 支持。 |
| 输出目录已存在文件 | 使用新的空目录；失败后的残留目录不要直接复用。 |
| validation 失败 | 先查看 `error_counts` 和 `errors`，修正输入或配置后重新导出。 |

### 6.1 当前边界

- `deployment_validation.json=passed` 只表示 AMCT 侧文件和 tensor contract 通过。
- Deploy 不自动执行下游 benchmark，也不自动输出性能数据；精度需要在目标运行时中使用 EvalScope `math_500` 单独评测。
- 不同模型的模块名称、成组约束、特殊源格式和 HiFloat8 能力不同，应以对应 adapter 和配置样例为准。

- 下游 runtime 的具体版本、算子支持和实际性能需要单独验证。

关键实现位置供复核：

```text
amct_pytorch/cli/llm/args.py                                               # 命令行参数定义与校验（含 --source_config）
amct_pytorch/workflows/llm_deploy.py                                       # Deploy 工作流编排（含 blockwise / tensorwise 路径）
amct_pytorch/common/models/llm/common/deploy_contracts.py                  # DeployNode 声明与节点导出契约
amct_pytorch/common/models/llm/common/deployment/blockwise/executor.py     # blockwise 节点执行与 description 数据生成
amct_pytorch/common/models/llm/common/deployment/vllm_adapter.py           # vLLM-Ascend 类型命名与 blockwise payload 适配
amct_pytorch/common/models/llm/common/deployment/config_source_layout.py   # 声明式 source_config.json 解析与规则展开
amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py      # 零权重加载源扫描、读计划构建与三层透传守卫
amct_pytorch/common/models/llm/common/deployment/deploy_selection.py       # 量化模块选择、MTP 守门与匹配校验
amct_pytorch/common/models/llm/common/deployment/schemes.py                # dtype、位宽和部署方案契约
amct_pytorch/common/models/llm/common/deployment/weight_conversion_types.py # 源/目标格式与规划数据结构定义
amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py # 通用格式转换图与 BFS 最短路径求解
amct_pytorch/common/models/llm/common/deployment/weight_dequantization.py  # 低精度源权重反解至 BF16（Block FP8 / MXFP / NVFP4）
amct_pytorch/common/models/llm/common/deployment/weight_direct_conversion.py # 无损快速直转（Block FP8→MXFP8、MXFP4→MXFP8 等）
amct_pytorch/common/models/llm/common/deployment/weight_conversion.py      # 逐权重转换任务规划、两阶段透传分流与执行
amct_pytorch/common/models/llm/common/deployment/shard_writer.py           # 统一分片流式写出与非目标张量透传
amct_pytorch/common/models/llm/common/deployment/deploy_export.py          # blockwise / tensorwise 导出入口与产物辅助
amct_pytorch/common/models/llm/common/deployment/deploy_validation.py      # 导出目录和 tensor contract 闭环校验
```

这些路径用于复核实现，日常使用 Deploy 时通常只需要关注命令参数、选择 JSON、导出目录和验证报告。

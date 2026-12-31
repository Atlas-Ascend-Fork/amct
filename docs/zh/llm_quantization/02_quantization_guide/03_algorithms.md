# 量化算法

> 本文说明当前 `amct_pytorch` LLM 工作流中的算法、作用位置、组合规则和使用边界。算法通过 `--algos` 选择，量化数据类型通过 `--quant_dtype` 选择，位宽通过 `bit_config` 选择。三者职责不同，不能只根据算法名称推断模型、格式或部署平台一定支持。

## 1. 算法在 LLM 工作流中的位置

LLM 量化模块将算法按作用位置分为三类：

| 作用位置 | 注册目标 | 算法处理的内容 | 当前典型算法 |
|---|---|---|---|
| 权重 | `weight` | 权重裁剪、舍入或基于校准数据的权重重构 | `lwc`、`autoround`、`gptq` |
| 激活 | `activation` | 激活范围观察和可学习裁剪 | `lac` |
| 结构 | `structure` | 对激活和对应权重施加等价变换，改变量化前的数值分布 | `let`、`flatquant`、`learnable_had` |

在 `eval_mode=quant` 中，算法用于构建量化模块；如果加载了 PTQ 参数，量化模块会恢复算法生成的参数。在 `ptq` 中，工作流按 block 和 PTQ unit 读取校准数据，算法通过观察数据、提供可训练参数或实现自定义权重量化钩子参与求解。`extract_ptq_data` 本身只提取原始模型前向数据，不执行算法优化。

算法不会改变量化目标。要量化 MLP、MoE、Attention 线性层或 Attention Cache，仍需通过 `--quant_target` 指定目标；结构算法是否会作用于某个目标，则由模型适配器创建的结构变换模块决定。

## 2. 当前算法注册表

当前 LLM CLI 通过 `register_algorithms()` 注册以下 7 个算法：

| 算法 | 注册目标 | 作用 | 使用说明 |
|---|---|---|---|
| `lwc` | `weight` | Learnable Weight Clipping，学习权重裁剪范围 | 作用于权重量化器；裁剪参数的组织方式与 dtype 有关 |
| `lac` | `activation` | Learnable Activation Clipping，学习激活裁剪范围 | 作用于激活量化器；`is_per_tensor` 控制裁剪统计方式 |
| `autoround` | `weight` | 学习舍入偏移和裁剪参数 | 不同 dtype 和位宽使用不同分组约束 |
| `gptq` | `weight` | 根据校准输入 Hessian 执行二阶误差补偿的单次权重量化 | 当前支持 INT4/INT8 和 HiFloat4；通用部署导出尚未打通 |
| `let` | `structure` | Learnable Equivalent Transformation，学习等价缩放变换 | 作用于模型适配器提供的结构变换位置 |
| `flatquant` | `structure` | 学习仿射结构变换，并对权重使用逆变换 | 作用于结构变换位置；每个结构目标只能选择一个结构算法 |
| `learnable_had` | `structure` | 学习块正交变换，保持配对 Linear 的浮点等价性 | 适用于支持配对变换的线性层。`QuantizedMatmul` 拒绝将它用于 `attn-cache`。 |

算法通过统一的量化模块和 PTQ 接口接入模型，完成这些接口适配的模型可复用相应算法。使用时仍需满足算法的 dtype、位宽、张量形状和部署约束；模型注册本身不代表其所有量化目标和算法组合均已接入。

不传 `--algos` 时，低 bit 配置仍会调用对应 dtype 的基础量化器，只是不增加这些可选优化算法。基础 min/max 统计由量化器实现，无需传入 `--algos minmax`。

算法源码可在 [`amct_pytorch/algorithms/quant/`](../../../../amct_pytorch/algorithms/quant) 目录中查看。

### 2.1 不属于当前 LLM `--algos` 注册表的算法

仓库中还存在 AWQ、SmoothQuant 以及部分 classic 量化实现和算法示例。这些代码属于 classic API 或独立示例，不会因为文件位于 `amct_pytorch/algorithms/` 目录下就自动成为 LLM CLI 算法。

当前 LLM CLI 的可用名称应以 `register_algorithms()` 和 `ALGO_REGISTRY` 为准。不要直接将 `awq` 或 `smoothquant` 传给当前 LLM `--algos`，除非对应版本已经把它们加入注册表并提供了匹配的模型适配器。

## 3. 算法说明

### 3.1 `lwc`：权重裁剪

`lwc` 在权重量化前学习每个权重通道或数据块的裁剪范围，减少极端值对量化 scale 的影响。它的注册目标是 `weight`，通常与激活裁剪算法组合使用。

使用特点：

- 作用于权重量化器，不单独负责选择 `quant_target` 或 `quant_dtype`；
- 对 `mxfp` 权重会按当前实现的 32 元素块组织裁剪参数；其他 dtype 按权重行组织参数；
- PTQ 阶段会保存裁剪参数，后续 `eval` 和 `deploy` 需要从匹配的参数目录加载；
- 适合先固定位宽和 dtype，再通过校准数据优化权重范围。

### 3.2 `lac`：激活裁剪

`lac` 在激活量化前观察校准数据的范围，并学习激活裁剪因子。它的注册目标是 `activation`，不直接修改权重。

`--is_per_tensor` 的含义是选择 LAC 的统计方式：

- 未设置时，LAC 将输入按最后一维整理后，对每个输入行使用局部范围；
- 设置后，使用观察阶段记录的全局范围执行裁剪。

这个参数只影响 LAC 的裁剪统计，不会自动改变 `int`、`mxfp` 或其他 dtype 的底层量化统计粒度。LAC 的 PTQ 参数包括裁剪因子和观察到的范围，必须与后续量化评估使用的模型、目标和配置匹配。

### 3.3 `autoround`：学习舍入

`autoround` 通过可训练的舍入偏移和裁剪参数优化权重量化误差，注册目标为 `weight`。它由 blockwise solver 训练，INT/MXFP/FP 路径保存 `value`、`min_scale`、`max_scale` 等参数；HiFloat4 路径保存 `value` 和 `k` 补偿参数。

当前实现按 `quant_dtype` 选择权重分组方式：

| `quant_dtype` | AutoRound 分组方式 | 约束 |
|---|---|---|
| `int` | 按权重行处理 | 使用当前 `bit_config` 的权重位宽 |
| `mxfp` | 32 列一组 | 权重列维度需要满足实现的分组要求 |
| `fp` | 128 列一组 | 舍入参数按 128 列分组；FP 量化器的块布局另由 `block_size_col` 控制 |
| `hifp` | 64 列一组 | 当前 AutoRound 只支持 HiFloat4，即 `w_bits=4` |

AutoRound 不是通用的“任何 dtype、任何位宽”算法。修改 `quant_dtype` 或 `w_bits` 后，应先确认构造器约束和权重形状，再运行 PTQ。

### 3.4 `gptq`：Hessian 权重优化

`gptq` 在校准阶段累积线性层输入的 Hessian 近似矩阵，在量化时按列执行二阶误差补偿。它注册目标为 `weight`，不依赖可训练参数；PTQ solver 会先观察输入，再导出 Hessian 和样本数等参数。

当前实现明确支持：

- `quant_dtype=int` 且 `w_bits` 为 4 或 8；
- `quant_dtype=hifp` 且 `w_bits=4`，即 HiFloat4；
- 二维权重 tensor；HiFloat4 的输入列数必须是 64 的倍数。

当前实现不支持：

- `quant_dtype=mxfp` 或 `quant_dtype=fp`；
- `quant_dtype=hifp` 且 `w_bits=8`；
- `w_bits=16` 的 GPTQ 优化。

当前仓库提供 GPTQ 的算法单元测试，但没有通用 LLM 的完整命令示例。没有采集或加载 Hessian 时，GPTQ 的量化钩子会退回基础量化器；因此，只在 `eval` 中传入 `--algos gptq` 不能代替校准。

此外，GPTQ 当前没有实现自定义 `export_deploy()`，通用 `WeightQuantizer` 导出路径会报不支持。现阶段不能将其描述为已经打通 `ptq → eval → deploy` 的通用方案。GPTQ 的 Hessian 状态按输入维度的平方增长，也可能占用较多内存和磁盘空间。

### 3.5 `let`：等价缩放变换

`let` 学习输入激活的等价缩放，并在权重侧应用对应逆变换，注册目标为 `structure`。该类变换不直接产生权重 bit 配置，而是改变量化前的数值分布。

源码说明中将 `let` 与 `lwc` 组合视为 OmniQuant 风格路径：

```text
--algos let lwc
```

这里指本仓 LET 和 LWC 两个组件的组合，不等同于完整复现论文配方；使用前应确认模型适配器在目标 block 中创建了结构变换，并验证激活与权重配对的前向行为以及导出、加载路径。

### 3.6 `flatquant`：仿射结构变换

`flatquant` 学习结构级仿射变换，并在激活和对应线性权重之间使用等价的逆变换，注册目标为 `structure`。

当前实现会根据 hidden/intermediate dimension 和 `matrix_size` 选择单矩阵或分解变换；默认结构上下文由模型适配器提供。`flatquant` 的 PTQ 参数属于结构变换参数，部署时必须加载与模型、目标、dtype 和位宽匹配的参数。

该实现保留 FlatQuant 的核心变换思路，没有移植原项目完整的模型工具、训练栈和部署运行时；不能直接套用原论文的精度或性能结论。

同一个结构目标不能同时启用多个结构算法。在模型构建对应结构路径时，下面的组合会被拒绝：

```text
--algos let flatquant
```

如果需要同时使用结构变换和权重/激活优化，可以组合一个结构算法与一个或多个权重/激活算法，但仍需以目标模型的适配和实际验证结果为准。

### 3.7 `learnable_had`：可学习正交变换

LHT 使用 Cayley 参数化学习块正交矩阵，在线性层的激活和配对权重上应用同一矩阵。使用 `--algos learnable_had` 时，`--k_size` 指定矩阵边长，默认为 128。参与变换的最后一维长度须为该边长的整数倍。观察态直通，PTQ 保存有效的正交矩阵 `transform_weight`，回载时校验正交性并冻结该矩阵。

可在模型适配器接入了配对变换的 `mlp` 或 `attn-linear` 路径验证 LHT。`QuantizedMatmul` 分别构造左右变换，会拒绝在 `attn-cache` 路径使用 LHT。实现见[LearnableHadamard](../../../../amct_pytorch/algorithms/quant/learnable_hadamard.py)。

## 4. 算法与量化配置的关系

### 4.1 `--algos` 与 `quant_dtype`

`--algos` 只选择算法，`--quant_dtype` 选择底层量化模块。例如：

```text
--algos lwc lac --quant_dtype int
--algos lwc lac --quant_dtype mxfp
```

两条命令使用相同的算法组合，但权重和激活的量化实现、scale 组织和可用位宽不同。不能把算法名称中的论文格式当成 CLI 的 `quant_dtype` 值。

需要特别注意：

- `gptq` 对 dtype 和权重位宽有硬编码约束，见第 3.4 节；
- `autoround` 对 mxfp、fp、HiFloat4 使用不同分组；
- `lwc` 在 mxfp 路径按 32 元素块组织裁剪参数；
- `lac` 的 `is_per_tensor` 只影响激活裁剪统计；
- `let`、`flatquant` 和 `learnable_had` 是结构变换，不能代替 `bit_config`。

### 4.2 `--algos` 与 `bit_config`

`bit_config` 决定位宽和覆盖范围，算法在这些位宽上执行优化。算法不会自动修改全局或分组的 `w_bits`/`a_bits`。

例如：

```yaml
w_bits: 4
a_bits: 8
```

配合：

```text
--quant_dtype int --algos lwc lac
```

表示使用 INT W4A8 的量化模块，并让 LWC 优化权重裁剪、LAC 优化激活裁剪。将 `--quant_dtype` 换成 `mxfp` 后，仍然是 W4A8 位宽组合，但底层数值格式和算法约束已经改变。

如果没有低于 16 bit 的 `bit_config`，`eval_mode=quant` 会关闭量化器。通路等价性检查应按 [量化概览](01_overview.md) 执行，不传 `bit_config`，也不启用待优化算法或加载已有 PTQ 参数。部分算法在构建阶段就限制位宽，例如 GPTQ 不接受 16 bit 权重，不能把所有低 bit 算法直接带入高精度通路检查。

### 4.3 `--algos` 与 `quant_target`

算法注册目标和 LLM 量化目标是两层概念。前者说明处理权重、激活还是结构，后者说明处理模型的哪个部分：

- `quant_target=mlp`、`moe` 或 `attn-linear` 时，权重和激活算法通常构建在线性层或其输入激活路径上；
- `quant_target=attn-cache` 时，激活量化器用于注意力矩阵乘法的相关输入，结构算法是否参与由模型适配器决定；
- `quant_target` 未覆盖的模块不会因为传入了算法名称就自动量化。

`ptq` 和 `extract_ptq_data` 当前一次只能指定一个 `quant_target`，因此需要为 Attention、MLP、MoE 或 Cache 分别提取数据并执行 PTQ。`eval` 可以同时指定多个目标，但加载 PTQ 参数时仍要为每个目标提供对应的参数目录。

## 5. 多算法组合规则

算法构建器会按注册目标把 `--algos` 中的名称分配给权重、激活和结构路径。

| 组合位置 | 规则 |
|---|---|
| 权重 `weight` | 普通算法先按列表顺序处理权重，再调用自定义 `quantize()` 钩子或基础量化器。最多允许一个自定义钩子，例如 `autoround` 与 `gptq` 不能同时选择。 |
| 激活 `activation` | 按 `--algos` 列表中该类算法的出现顺序执行；应确认多个算法的输入输出语义兼容。 |
| 结构 `structure` | 当前每个结构目标只允许一个结构算法；同时传入 `let` 和 `flatquant` 会报错。 |
| 不匹配目标 | 算法不会应用到未声明的目标；例如 `lac` 不会被当作权重算法使用。 |

当前常见组合及其含义：

| 组合 | 作用 | 适用说明 |
|---|---|---|
| `lwc lac` | 同时优化权重裁剪和激活裁剪 | 同一 unit 的参数文件包含对应的权重和激活算法状态 |
| `autoround` | 只优化权重舍入和裁剪 | MoE 全专家 PTQ 可能耗时很长 |
| `flatquant` | 使用结构级仿射变换 | 每个结构目标只能一个结构算法 |
| `let lwc` | 结构等价缩放加权重裁剪 | 源码支持的组合；使用前需要目标模型示例或单独验证 |
| `gptq` | Hessian 权重优化 | 适合满足 GPTQ dtype/位宽约束的路径；当前没有通用 LLM 示例 |

同一名称不要重复传入。算法在每个量化模块内按名称保存，多次传入同一名称不表示重复优化。`--algos` 是本次命令的统一列表，当前 CLI 没有按目标分别指定算法列表的参数；不同目标采用不同算法时，应分次执行并检查后续联合加载能力。

模型适配器也可能主动跳过某些算法。例如通用 MoE 包装路径为 shared experts 清空 `algos`，但仍按 `bit_config` 处理位宽，不能将“MoE 使用了算法”解释为所有 routed/shared experts 都经过了相同 PTQ。

## 6. PTQ 中的算法执行与产物

### 6.1 数据提取和算法观察

标准流程为：

```text
BF16 eval
  → extract_ptq_data
  → ptq（观察校准输入并优化算法参数）
  → quant eval（加载 PTQ 参数）
  → deploy
```

`extract_ptq_data` 使用 Pileval 样本执行原始模型前向，按目标保存 block/unit 输入和必要 kwargs。`ptq` 读取这些输入，并在每个 block 的 PTQ unit 上生成目标输出，作为重构损失或算法观察数据。

当前 blockwise solver 冻结原始模型权重，使用 unit 输出与高精度目标输出之间的 MSE 重构损失优化算法参数。它不等同于重新训练整个 LLM。`epochs`、`base_lr` 和 `cali_bsz` 影响可训练算法的迭代；GPTQ 没有可训练参数，单独使用时不会执行同样的梯度优化，增加 epoch 也不会增加其校准样本。

算法在 PTQ 中的行为不同：

- LWC、LAC、AutoRound、LET、FlatQuant 和 LHT 提供可训练参数，由 blockwise solver 使用优化器和学习率调度器更新；
- GPTQ 在观察阶段累积 Hessian，没有需要梯度更新的参数，最终导出 Hessian 相关状态；
- 量化 dtype 和 bit_config 决定算法最终调用的 fake quant 或部署量化对象。

### 6.2 参数目录

切换算法、dtype 或位宽时，应使用独立的输出和参数目录。当前 PTQ 按 unit 的参数文件是否存在决定是否跳过该 unit，不会自动判断已有文件是否来自相同方案；复用旧目录可能使新任务直接跳过优化。

如果没有显式指定参数目录，`ptq` 会在 `output_dir/ptq_params/` 下按模型和目标自动创建目录，目录结构类似：

```text
<output_dir>/ptq_params/<model_name>/<quant_target>/
├── layer_0_<unit>.pt
├── layer_1_<unit>.pt
└── ...
```

`eval` 或 `deploy` 加载 PTQ 参数时，必须使用与 `quant_target` 对应的参数目录：

- `attn-linear` → `--attn_linear_param_dir`；
- `attn-cache` → `--attn_cache_param_dir`；
- `mlp`、`moe` → `--moe_mlp_param_dir`。

参数文件只保存算法状态，不包含完整模型权重，也不能跨模型、跨目标或随意跨 dtype 复用。修改算法、位宽、量化 dtype、模型适配器或结构变换后，应重新确认参数是否适用。

### 6.3 量化评估与部署

量化评估时，应保持以下配置与 PTQ 阶段一致：

- `model_name` 和模型权重；
- `quant_target`；
- `quant_dtype` 和 `bit_config`；
- 结构算法、权重/激活算法组合；
- PTQ 参数目录；
- 相关序列长度、设备和输入条件。

blockwise `deploy` 根据 adapter 声明的导出节点确定导出的量化模块，并读取 PTQ 参数；structure / activation 参数通过 `export_deploy_params()` 导出，structure 变换在导出时折叠进权重。AutoRound 已提供权重导出钩子，GPTQ 当前缺少该钩子。不能只因权重文件生成成功就认为运行时已经执行了相同算法。

tensorwise 部署直接处理 checkpoint 权重，不会自动消费这些 PTQ 算法和参数；当前通用 Ascend tensorwise 路径还会拒绝非空 `algos` 或 PTQ 参数目录。部署能力应以对应适配器和最小加载验证为准。

## 7. 算法选择建议

| 目标 | 优先考虑 | 选择依据 |
|---|---|---|
| 先验证基础量化路径 | 不传算法，或使用无低 bit 配置进行通路检查 | 先排除模型适配和模块替换问题 |
| 改善权重裁剪误差 | `lwc` | 适合在固定 dtype/位宽上学习权重裁剪范围 |
| 改善激活裁剪误差 | `lac` | 需要校准输入；根据激活统计选择裁剪方式 |
| 同时优化权重和激活 | `lwc lac` | 需要同时配置权重和激活算法，并分别检查对应参数 |
| 学习权重舍入 | `autoround` | 适合满足其 dtype 和分组约束的权重 PTQ |
| 使用 Hessian 二阶补偿 | `gptq` | 仅选择当前支持的 INT4/INT8 或 HiFloat4 路径 |
| 使用等价结构变换 | `flatquant`、`let` 或 `learnable_had` | 需要模型适配器提供结构变换，且每个结构目标只能选一个 |
| 仅转换部署权重 | 通常不传 PTQ 算法 | tensorwise 直转量化由部署选择配置和适配器决定，不能把 PTQ 算法自动带入 |

算法选择应以模型适配、注册目标、dtype/位宽约束和实际 PPL 结果为依据。算法名称本身不能证明精度、速度、显存或部署收益。

具体的校准数据提取、PTQ 命令、参数目录、量化评估和部署步骤请参阅 [量化工作流总览](../03_workflow/01_overview.md)及 [量化 CLI 示例](../03_workflow/03_ptq.md)。算法文档中的组合名称只表示配置关系，不代表可以跳过 workflow 中的前置步骤。

## 8. 常见问题

### 8.1 `Algorithm not found`

检查：

- 算法名称是否为当前注册表中的 `lwc`、`lac`、`autoround`、`gptq`、`let`、`flatquant` 或 `learnable_had`；
- 是否将 classic API 的 `awq`、`smoothquant` 或旧示例名称传给了 LLM CLI；
- 当前安装的 `amct_pytorch` 是否与源码版本一致。

### 8.2 算法没有生效

常见原因包括：

- `quant_target` 没有覆盖算法所在的模块；
- `eval_mode=quant` 使用了全 16 bit 配置，量化器被有意关闭；
- `eval` 没有指定对应的 PTQ 参数目录；
- PTQ 参数目录来自其他模型、目标、dtype 或算法组合；
- 模型适配器没有为该目标创建相应的量化模块。

### 8.3 多算法组合报错

如果错误提示涉及多个 `quantize()` 钩子，说明同一权重量化器收到了多个自定义权重量化算法；当前实现只允许一个此类钩子。若错误提示涉及多个 `structure` 算法，说明同一结构目标同时配置了 `let` 和 `flatquant` 等结构算法。应保留一个结构算法，并按算法目标重新组合。

### 8.4 PTQ 运行很慢

PTQ 的耗时与 block 数量、MoE 专家数量、校准样本数、epoch、算法和设备数量有关。MoE 按专家逐单元优化时，计算量可能远高于普通 MLP 或 Attention。可以先在少量 block 上验证配置，再决定是否分 block 或分目标运行。少量 block 测试结束只说明选定范围已处理，应检查全部目标和 block 的参数覆盖后，再判断完整 PTQ 是否完成。

继续阅读：

- [量化方案](02_scheme.md)：数据类型、位宽和 `bit_config`；
- [量化工作流总览](../03_workflow/01_overview.md)：命令阶段和输入输出；
- [PTQ 工作流](../03_workflow/03_ptq.md)：校准数据、参数目录和执行流程；
- [算法开发](../05_algorithm_development/01_overview.md)：扩展算法注册和验证；
- [配置参数参考](../06_reference/04_config.md)：`--algos` 和相关 CLI 参数。

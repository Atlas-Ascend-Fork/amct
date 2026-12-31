# 量化组件

本文介绍 `amct_pytorch.cli.llm` 的量化组件、调用关系和使用边界。

相关文档见 [量化扩展开发指南](02_extension.md) 和 [量化算子](03_operators.md)。

## 1. 量化组件概览

量化算法通过裁剪、舍入优化或等价变换，减小低位宽表示带来的误差。dtype 定义目标数值格式的编码，以及分组、scale 和量化／反量化规则。

| 组件 | 职责 | 源码入口 |
| --- | --- | --- |
| 模型 wrapper | 保留模型部位的计算顺序，决定结构变换和激活量化的位置。通用示例是 `QuantGatedMLP`。 | `amct_pytorch/common/models/llm/common/quant_apply.py` |
| `QuantLinear` | 包装线性投影。前向按自身记录的 `algo_refs` 对输入依次执行可选结构变换和激活量化，权重侧复用同一结构变换折叠并量化，再执行 `F.linear`。 | `amct_pytorch/quantization/modules/quant_linear.py` |
| `ActivationQuantizer / WeightQuantizer` | 分别组装激活算法和权重算法，并调用相应的 dtype 模块。 | `amct_pytorch/quantization/modules/quant_base.py` |
| `QuantAlgorithmBase` | 定义算法前向、校准及 PTQ 状态接口。 | `amct_pytorch/algorithms/quant/base.py` |
| dtype 模块 | 实现目标格式的量化与反量化。模型前向使用浮点 fake quant 结果，支持导出的格式还提供真实权重 payload。 | `amct_pytorch/quantization/dtypes/` |

模型适配器按 CLI 目标构建量化 block。PTQ 在相应的量化模块中采集所需统计，并对可训练参数执行优化。block 量化评估按配置调用各量化点，可以先回载 PTQ 参数。流程见 [组件调用关系](#4-组件调用关系)。

`deploy` 在离线阶段把 checkpoint 权重转换为部署格式，并写入 scale 等配套字段。推理框架加载产物，根据量化描述和硬件选择实际运行的低比特算子。可用方案见 [使用边界](#5-使用边界)。

## 2. 算法组件

### 2.1 算法基类与注册

`QuantAlgorithmBase` 继承 `nn.Module` 和 `ABC`，统一定义算法状态、前向入口和 PTQ 参数接口。源码入口为 `amct_pytorch/algorithms/quant/base.py`。

| 接口或属性 | 基类行为 |
| --- | --- |
| `is_observe` | 在 `__init__()` 中初始化为 `False`。观察态通过 `set_model_to_observe()` 随模型子树同步。 |
| `calib_forward(x, ...)` | 默认返回输入对象 `x`。需要校准的实现可以更新内部统计，并原样返回同一个张量。 |
| `forward(x, ...)` | 由 `@abstractmethod` 声明为抽象方法，具体算法必须提供实现才能实例化。结构算法在此入口按观察状态选择校准或结构变换。 |
| `trainable_params()` | 默认返回 `list(self.parameters())`，供 PTQ 求解器收集。 |
| `export_ptq_params()` | 按 `named_parameters()` 导出参数值，将其从计算图分离并移到 CPU。 |
| `load_ptq_params(params)` | 按名称查找目标参数，将值转换为目标参数的 device 和 dtype 后复制。未知名称会被跳过。 |
| `algo_name` | 算法类属性，声明该算法在部署量化类型名中的 token，例如 `LET` / `FLATQUANT` / `LHT` / `LAC`。blockwise deploy 读取该字段拼接 `quant_type`。 |
| `export_deploy_params()` | blockwise deploy 使用的导出钩子，默认抛出 `NotImplementedError`。structure / activation 算法需返回部署参数字典（CPU 张量）。 |

`register_algorithms()` 导入算法子类并注册到 `ALGO_REGISTRY`。注册时校验基类，组装时按注册项的 `targets` 区分权重、激活和结构算法。注册入口为 `amct_pytorch/algorithms/quant/__init__.py`。

```mermaid
classDiagram
    direction LR

    class QuantAlgorithmBase {
        <<abstract>>
        +bool is_observe
        +\_\_init\_\_()
        +calib_forward(x, *args, **kwargs)
        +forward(x, *args, **kwargs)*
        +trainable_params()
        +export_ptq_params()
        +load_ptq_params(params)
    }

    class LWC {
        <<weight>>
        +forward(x)
        +apply_clip(x)
    }

    class AutoRound {
        <<weight>>
        +forward(weight)
        +quantize(weight, quant_obj)
        +export_deploy(weight, quant_obj)
        +prepare_deploy_weight(weight)
    }

    class GPTQ {
        <<weight>>
        +forward(x)
        +trainable_params()
        +export_ptq_params()
        +load_ptq_params(params)
        +observe_input(inp, weight=None)
        +quantize(weight, quant_obj)
    }

    class LAC {
        <<activation>>
        +forward(x)
        +calib_forward(x, *args, **kwargs)
        +export_ptq_params()
        +load_ptq_params(params)
        +apply_clip(x)
    }

    class LET {
        <<structure>>
        +forward(x, inv_t=False, name=None)
        +calib_forward(x, inv_t=False, name=None)
    }

    class FlatQuant {
        <<structure>>
        +transform
        +forward(x, inv_t=False, name=None)
    }

    class LearnableHadamard {
        <<structure>>
        +forward(x, inv_t=False, name=None)
        +trainable_params()
        +export_ptq_params()
        +load_ptq_params(params)
    }

    QuantAlgorithmBase <|-- LWC
    QuantAlgorithmBase <|-- AutoRound
    QuantAlgorithmBase <|-- GPTQ
    QuantAlgorithmBase <|-- LAC
    QuantAlgorithmBase <|-- LET
    QuantAlgorithmBase <|-- FlatQuant
    QuantAlgorithmBase <|-- LearnableHadamard
```

图中斜体的 `forward()` 表示抽象方法。子类框的分类标记对应注册时的 `targets`。基类方法在子类框中再次出现时，表示该方法已重写。`WeightQuantizer` 按需调用 `quantize()`、`export_deploy()` 和 `observe_input()` 这三个扩展 hook。AutoRound 和 GPTQ 的 `forward()` 原样返回输入，权重量化由各自的 `quantize()` 执行。校准与量化行为见 [已注册的算法](#22-已注册的算法)。

### 2.2 已注册的算法

下表的源码文件位于 `amct_pytorch/algorithms/quant/`。

| 注册名 | 算法分类 | 观察态行为与校准状态 | 量化路径 | 源码 |
| --- | --- | --- | --- | --- |
| `lwc` | `weight` | 沿用基类校准接口，直接返回权重。 | `forward()` 用可学习系数裁剪权重，再由 `WeightQuantizer` 调用 dtype。MXFP 每 32 个元素一组，其余路径按权重行裁剪。 | [auto_clip.py](../../../../amct_pytorch/algorithms/quant/auto_clip.py) |
| `autoround` | `weight` | 沿用基类校准接口，直接返回权重。 | 由自定义 `quantize()` 接管权重量化。普通路径学习裁剪范围和舍入偏移，HiFloat4 路径学习尾数和指数补偿。量化模块的权重导出可调用其 `export_deploy()` hook。 | [auto_round.py](../../../../amct_pytorch/algorithms/quant/auto_round.py) |
| `gptq` | `weight` | `calib_forward()` 直接返回权重。`observe_input()` 累积输入激活的 Hessian 和样本数，已有统计时保存 `H` 和 `nsamples`。 | `trainable_params()` 返回空列表。自定义 `quantize()` 用 Hessian 求解 INT4、INT8 或 HiFloat4 权重，缺少统计时调用 dtype。 | [gptq.py](../../../../amct_pytorch/algorithms/quant/gptq.py) |
| `lac` | `activation` | `calib_forward()` 更新 `maxval` 和 `minval`，随裁剪参数一起保存和回载。 | `ActivationQuantizer` 在 dtype 量化前执行裁剪。`--is_per_tensor` 使用校准得到的全局极值，默认使用当前 token 的范围。 | [auto_clip.py](../../../../amct_pytorch/algorithms/quant/auto_clip.py) |
| `let` | `structure` | `calib_forward()` 用激活的逐通道绝对值最大值更新 `log_scale`，权重侧 `inv_t=True` 时直通。 | 以 `QuantGatedMLP` 为例，激活除以 scale，配对权重通过 `inv_t=True` 乘回相同 scale。 | [let.py](../../../../amct_pytorch/algorithms/quant/let.py) |
| `flatquant` | `structure` | 在 `forward()` 中选择基类的校准路径，直接返回输入。 | 学习激活变换矩阵，在配对线性投影的权重侧应用逆转置。按 `AlgoBuildContext.dim_size` 和 `matrix_size` 选择单矩阵或分解形式。 | [flatquant.py](../../../../amct_pytorch/algorithms/quant/flatquant.py) |
| `learnable_had` | `structure` | 沿用基类校准接口，直接返回输入。 | 以 Cayley 参数化学习块正交矩阵，在激活和配对权重上使用同一矩阵。PTQ 导出 `transform_weight`，回载时验证正交性并冻结。 | [learnable_hadamard.py](../../../../amct_pytorch/algorithms/quant/learnable_hadamard.py) |

使用 LAC 的 `--is_per_tensor` 模式时，先在观察阶段采集激活范围，再关闭观察并执行量化前向。`minval` 和 `maxval` 是形状为 `[1]` 的缓冲区，校准前后应保持形状不变，以便将 `state_dict` 严格加载到同配置的量化器。

每个结构变换位置最多组装一个结构算法。每个 `WeightQuantizer` 在量化前向中最多执行一个自定义 `quantize()`。这两个限制由 `amct_pytorch/quantization/modules/quant_base.py` 实现。

仓内 `examples/models/qwen3/README.md` 提供 LWC／LAC、AutoRound 和 FlatQuant 的 CLI 样例。GPTQ 和 LET 的构造与调用可对照 `tests/unit_test/algorithms/test_gptq.py` 和 `tests/unit_test/algorithms/test_let.py`。LHT 的构造与调用可对照 [LHT 测试](../../../../tests/unit_test/algorithms/test_learnable_hadamard.py)。

### 2.3 算法与 CLI 配置

| 配置 | 对算法和量化模块的影响 |
| --- | --- |
| `--quant_target` | 选择要组装量化模块的模型部位。CLI 可选 `mlp`、`moe`、`attn-linear`、`attn-cache`，具体可用目标由模型适配器决定。 |
| `--algos` | 选择算法注册名。`build_algorithms_by_target()` 根据注册项的 `targets`，把算法组装到权重、激活或结构变换位置。 |
| `--quant_dtype` | 从 `DTYPE_REGISTRY` 选择数值格式。算法也可以读取该配置，例如 LWC 根据 dtype 选择按权重行或按 32 个元素分组裁剪。 |
| `--bit_config` | `BitPolicy` 从 YAML 解析 4、8、16 bit。Linear 按投影、所属分组、全局配置的顺序查找完整的 `w_bits`／`a_bits`，缺省为 W16A16。Attention 的 `q`、`k`、`p`、`v` 从 `attn-cache` 各取位宽，缺省为 16。 |
| `--k_size` | 设置 LHT 块正交矩阵的边长，默认为 128。参与变换的特征维度须为该边长的整数倍。 |

#### Qwen3 INT W4A8 样例

下图使用 Qwen3 样例的 MLP PTQ 配置，展示 `gate_proj` 在量化态的前向路径。图中 `w4a8.yaml` 对应 `amct_pytorch/configs/w4a8.yaml`。[Qwen3 量化样例](../../../../examples/models/qwen3/README.md)

```mermaid
flowchart TD
    target["--quant_target mlp"] --> wrapper["Qwen3 封装 QuantQwen3MLP"]
    algos["--algos lwc lac"] --> registry["LWC：weight / LAC：activation"]
    format["--quant_dtype int"] --> dtype["QuantDequantInt"]
    bits["--bit_config w4a8.yaml"] --> policy["BitPolicy：w_bits=4，a_bits=8"]
    wrapper --> gate["gate_proj 的 QuantLinear（绑定 input_quant）"]
    registry --> gate
    dtype --> gate
    policy --> gate
    gate --> weight["权重侧 LWC → INT4 fake quant"]
    gate --> activation["激活侧 LAC → INT8 fake quant"]
    weight -->|"浮点权重"| linear["F.linear(x_q, w_q, bias)"]
    activation -->|"浮点激活"| linear
```

图中的激活量化由 `gate_proj` 的 `QuantLinear` 按 `algo_refs` 绑定的量化器执行，权重量化由 `QuantLinear` 自带的 `WeightQuantizer` 执行；启用结构算法时，绑定到该 `QuantLinear` 的结构变换在输入侧执行并在权重侧折叠。

参数、位宽与组装的源码入口分别为 `amct_pytorch/cli/llm/args.py`、`amct_pytorch/quantization/bit_policy.py` 和 `amct_pytorch/quantization/modules/quant_base.py`。

权重算法的构造函数可以接收当前投影解析出的 `w_bits`。例如 GPTQ 在构造时根据该位宽和 `quant_dtype` 检查支持组合。两侧 dtype 模块的前向见 [QuantGatedMLP 的权重和激活路径](#quantgatedmlp-的权重和激活路径)。

## 3. 数据类型组件

`register_dtype()` 将 dtype 模块注册到 `DTYPE_REGISTRY`，两个 quantizer 按 `--quant_dtype` 和当前位置的位宽构造模块。下表的文件位于 `amct_pytorch/quantization/dtypes/`。

| 注册名 | 模块入口 | 数值实现 |
| --- | --- | --- |
| `int` | `int.py` 中的 `QuantDequantInt` | 支持 INT4／INT8。`int_impl.py` 实现动态 per-token 激活量化、逐输出通道权重量化和 INT4 权重打包。 |
| `mxfp` | `mxfp.py` 中的 `QuantDequantMx` | 支持 MXFP4／MXFP8，默认沿最后一维每 32 个元素共享一个指数。`fp_impl.py` 提供共享指数、元素舍入和 FP4 打包函数。 |
| `fp` | `fp.py` 中的 `QuantDequantFP` | 支持分块 FP8 和使用 `--scale_dtype e8m0` 的 FP4。模块负责分块与 scale 计算，`fp_impl.py` 提供元素舍入和反量化函数。 |
| `hifp` | `hifp.py` 中的 `QuantDequantHifp` | `hifp_impl.py` 提供 HiFloat4／HiFloat8 的 fake quant 后端及 HiFloat4 的编解码和打包。|

### 3.1 INT 的前向和权重导出

在 `QuantGatedMLP` 的 `gate_proj` 路径中，两个 Quantizer 为同一数值格式分别创建 dtype 模块。激活侧传入 `a_bits` 和 `is_act=True`，权重侧传入 `w_bits` 和 `is_act=False`。这两个实例在前向中处理各自的张量。[QuantGatedMLP 的权重和激活路径](#quantgatedmlp-的权重和激活路径)

以 INT W8A8 配置为例，BF16 激活为 `[batch, seq, in]`，BF16 权重为 `[out, in]`。两侧的 `QuantDequantInt` 均使用 8 bit。

- **`forward()`。** `int.py` 在观察态或 `bits == 16` 时返回输入。其余情况进入 `fake_quant()`，按 `is_act` 调用 `int_impl.py` 的 `dynamic_per_token_quant()` 或 `weight_quant()`。激活沿最后一维按 token 求 scale，二维权重按输出通道求 scale。两条路径都使用绝对值最大值计算 scale，zero point 为 0。舍入、限幅后的值乘回 scale，得到保持输入 shape 和 dtype 的浮点张量，供 `F.linear` 使用。
- **`export_deploy()`。** `int.py` 调用 `weight_quant(real_quant=True)`，以 `qweight` 和 `weight_scale` 返回 `int8` 权重及 FP32 scale。INT8 的 `weight_bias` 为 `None`。当前 tensorwise CLI 调用 `adapt_payload()` 将 scale 转成 BF16，并生成全零 `weight_offset`，然后写入 checkpoint。INT4 打包和各字段布局见 [量化算子的输入输出](03_operators.md#2-输入输出)。

## 4. 组件调用关系

`python3 -m amct_pytorch.<command>` 转发到 `amct_pytorch.cli.llm` 的命令入口。`parser_gen()` 解析参数，各命令由 `amct_pytorch/workflows/` 中的 workflow 调度。PTQ 和 block 量化评估按 `--model_name` 选择模型适配器，由适配器的 `build_quant_block()` 构建 wrapper。参数见 [算法与 CLI 配置](#23-算法与-cli-配置)。

### 4.1 模块组装与前向

#### QuantGatedMLP 的权重和激活路径

`QuantGatedMLP` 用 `gate_proj` 的激活位宽构造输入量化器，并把同一个结构变换对象和输入量化器绑定到 `gate_proj`、`up_proj` 的 `QuantLinear`；各投影前向时分别执行输入侧结构变换和激活量化，权重侧按自己的权重位宽处理权重。`down_proj` 绑定 `hidden_transform` 和 `hidden_quant`。启用结构算法时，激活和配对权重使用同一个变换对象。fan-out 投影共享同一算法对象，但各自执行输入变换与激活量化。下图以 `gate_proj` 为例。

```text
QuantGatedMLP（gate_proj）
└─ QuantLinear（绑定 input_transform / input_quant）
   ├─ 激活 x → 可选结构变换 → ActivationQuantizer
   │                          └─ 可选激活算法 → dtype(a_bits, is_act=True) → x_q
   ├─ 权重 w → 可选配对变换 → WeightQuantizer
   │                          └─ 可选权重算法 → dtype(w_bits, is_act=False) → w_q
   └─ F.linear(x_q, w_q, bias)
```

Attention 的 QK／PV 可以由 `QuantizedMatmul` 调用操作数两侧的激活量化器。调用点见 [Qwen3 Attention 封装示例](03_operators.md#42-qwen3-attention-封装示例)。

#### Quantizer 状态控制

`set_model_to_observe(model, flag)` 遍历 `model.modules()`，把具有 `is_observe` 属性的两个 Quantizer、各类算法和 dtype 模块的状态设为 `flag`。下图的虚线表示状态同步，前向分支从各模块自己的状态判定开始。

```mermaid
flowchart TD
    setObserve["set_model_to_observe(model, flag)"] --> syncState["统一设置子树中的 is_observe"]
    syncState -.-> quantizerState{"Quantizer.is_observe"}
    syncState -.-> algorithmAndDtype["权重／激活算法和 dtype"]
    syncState -.-> structureState{"结构算法.is_observe"}
    quantizerState -->|"True"| calibrate["calib_forward() 按需统计校准数据信息"]
    calibrate --> passthrough["跳过 fake quant，返回浮点输入"]
    quantizerState -->|"False"| forwardAlgorithms["普通算法 forward()"]
    forwardAlgorithms --> hasHook{"有自定义权重 quantize()？"}
    hasHook -->|"是"| weightHook["quantize(weight, quant_obj)"]
    hasHook -->|"否"| dtypeForward["dtype.forward()"]
    structureState -->|"True"| calibrateStructure["calib_forward() 按需更新统计并直通"]
    structureState -->|"False"| transform["执行结构变换"]
```

自定义权重 hook 接收普通算法处理后的权重和 dtype 对象。dtype 的 `forward()` 还会按自身的 `is_observe` 和位宽判断是否直通。[INT 的前向和权重导出](#31-int-的前向和权重导出)

GPTQ 的统计通过额外的输入观察入口采集。`QuantLinear` 在非 `eval_mode` 前向调用 `WeightQuantizer.observe_input()`，GPTQ 在观察态累积 Hessian。PTQ 在生成 unit 的参考输出前设为 `True`，并在 `finally` 中设回 `False`。状态同步和 PTQ 调用点分别位于 `amct_pytorch/common/models/llm/common/quant_apply.py` 和 `amct_pytorch/workflows/llm_ptq.py`。

### 4.2 PTQ 参数回载流程

1. **`extract_ptq_data` 采集输入。** 按 block 运行浮点模型，用 hook 捕获目标部位的校准输入，并写入 `data_dir`。源码入口为 `amct_pytorch/workflows/llm_extract_ptq_data.py`。
2. **`ptq` 优化并保存 unit 状态。** 读取校准数据，由适配器枚举 `PtqUnit`。观察态前向采集所需统计并生成浮点参考输出。`BlockwiseSolver` 收集 `trainable_params()`，用量化前向与参考输出之间的均方误差计算重建损失并更新参数。unit 没有可训练参数时跳过梯度优化，workflow 仍按 unit 保存导出的状态。源码入口为 `amct_pytorch/workflows/llm_ptq.py` 和 `amct_pytorch/common/optimization/blockwise_solver.py`。
3. **block 量化 `eval` 重建并回载。** 对需要回载的目标使用匹配的模型、算法和位宽配置。`BaseModel._build_block_for_forward()` 构建量化 block 后，调用 `load_selected_layer_ptq_params(..., strict=False)` 按目标和 unit 查找参数。缺少参数文件时，对应模块以当前状态继续评估。源码入口为 `amct_pytorch/common/models/llm/common/base.py` 和 `amct_pytorch/common/models/llm/common/ptq_params.py`。

block 量化评估按目标组检查低位宽配置。选中任一 Linear 目标时，`BitPolicy.has_quant_linear()` 检查全局配置及 `mlp`、`moe`、`attn-linear` 三组。`attn-cache` 单独检查缓存位宽。两类检查均未命中时，量化 block 在观察态运行。源码入口为 `amct_pytorch/workflows/llm_eval.py`。

### 4.3 DeepSeek-V4-Flash INT W4A8 示例

样例使用反量化后的 BF16 权重，模型注册名为 `deepseek_v4`，dtype 为 `int`，位宽读取 `amct_pytorch/configs/w4a8.yaml`。路由专家为 W4A8，共享专家为 W8A8。

PTQ 选择 `attn-linear`，用 `lwc lac` 优化每个 block 的 Attention unit，并保存 `layer_<idx>_attn.pt`。评估选择 `attn-linear moe`，通过 `--attn_linear_param_dir` 回载 Attention 参数。未提供专家参数时，路由专家先使用 LWC／LAC 的初始参数裁剪，再执行 dtype fake quant。共享专家直接使用 dtype。环境、校准数据和完整命令见 [AMCT DeepSeek-V4-Flash W4A8 样例](../../../../examples/models/deepseek-v4-flash-w4a8/README.md)。

## 5. 使用边界

### 5.1 CLI 与平台约束

| CLI 路径 | 当前可用范围与结果 |
| --- | --- |
| `extract_ptq_data`、`ptq` | 使用 `--granularity block`，每次通过 `--quant_target` 指定一个目标，通过 `--data_dir` 指定校准数据目录。提取命令保存校准数据，PTQ 命令保存 unit 参数。 |
| `eval --granularity block` | `--eval_mode bf16` 使用浮点 block 计算 PPL，要求 Linear 和 `attn-cache` 的位宽配置无低于 16 bit 的项。`--eval_mode quant` 构建量化 block，可按目标回载 PTQ 参数后计算 PPL。 |
| `eval --granularity model` | 调用适配器的 `float_model()` 运行全模型浮点评估。 |
| `deploy --granularity block` | 默认部署路径。按 block 逐层导出，需指定 `--quant_target` 和 `--quant_dtype`，可通过 `*_param_dir` 加载 PTQ 参数。输出 layer / rest 分片、`quant_model_description.json`、权重索引，并原样复制 `config.json`。 |
| `deploy --granularity tensor` | 读取模型 checkpoint 和结构化 `--quant_layers_config`，按模块转换选中的权重。输出 safetensors 分片、权重索引、量化描述和校验报告。 |

在 `deploy --granularity tensor` 场景中，`--quant_layers_config` 的 JSON 规则指定待转换的模块，同一次导出的所有规则须使用同一组 `(quant_dtype, w_bits, a_bits)`。`prepare_deploy_args()` 会拒绝非空的 `--algos` 和 PTQ 参数目录。`amct_pytorch/workflows/llm_deploy.py` 调度通用的 dtype 权重导出或模型适配器提供的分片转换，并校验产物。

部署方案表位于 `amct_pytorch/common/models/llm/common/deployment/schemes.py`。通用平台校验在 `A3` 允许 INT W8A8，在 `ascend950` 允许 INT W8A8、MXFP W8A8、MXFP W4A8 和 HiFloat8 W8A8 权重导出。实际模块选择还需通过模型适配器校验。DeepSeek-V4.1 适配器要求显式指定 `--deploy_platform A3` 或 `--deploy_platform ascend950`，校验入口为 `amct_pytorch/common/models/llm/deepseek/deepseek_v4_1/deepseekv4_1.py`。输入、配置与产物示例见 [INT W8A8 tensorwise 示例](03_operators.md#61-int-w8a8-tensorwise-示例)。

量化前向也有后端要求。HiFloat8 fake quant 需要可用的 `torch_npu` 原生 cast 或 `amct_ops.hifloat8_cast`，后端检测和回退逻辑见 [HiFloat 后端选择](03_operators.md#31-hifloat-后端选择)。

### 5.2 实验组件与 CLI 边界

实验组件通过各自的脚本或 Python 接口使用。下表目录相对于 `amct_pytorch/experimental/`。

| 实验目录 | 用途与入口 |
| --- | --- |
| `deepseek-v4/` | `convert_model.py` 转换 DeepSeek-V4 的 FP8／MXFP4 checkpoint，脚本的 `--quant_type` 支持 `bfloat16`、`w8a8-int` 和 `w4a8-mx`。导出的 BF16 权重可用于 [DeepSeek-V4-Flash 量化样例](#43-deepseek-v4-flash-int-w4a8-示例)。 |
| `quantization/DeepSeekV3.2/` | 模型专用量化样例，提供 `extract_calib_data.py`、`main.py`、`eval.py` 和 `deploy.py`。 |
| `quantization/MiniMax-M2.7/` | OSPlus SmoothQuant 样例，由 `scripts/` 下的脚本分别完成等价缩放搜索、BF16 权重融合和 MXFP4 转换。 |
| `fakequant/mxfp4_ascendc/` | MXFP4 Ascend C 伪量化算子及其 PyTorch 参考实现。LLM CLI 的 `--quant_dtype mxfp` 使用 §3 中的 `QuantDequantMx`。 |
| `fakequant/mxfp4_qat/` | 供训练代码使用的 MXFP4 QAT 模块，入口为 `MXFP4QATLinear` 和 `convert_to_mxfp4_qat()`。 |
| `hifloat8/` | 使用 CPU C++ 转换扩展的 HiFloat8 伪量化 Linear。LLM CLI 的 `--quant_dtype hifp` 由 `amct_pytorch/quantization/dtypes/hifp.py` 注册。 |
| `flatquant/` | FlatQuant 实验版模型封装和校准实现，独立样例见 `examples/algorithms/flatquant/README.md`。LLM CLI 的 `--algos flatquant` 由 `amct_pytorch/algorithms/quant/flatquant.py` 注册。 |

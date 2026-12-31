# 量化扩展开发指南

本文面向为 AMCT LLM CLI 新增量化算法或量化数据类型的开发者。源码和测试路径相对于 AMCT 仓库根目录。组件接口见 [量化组件](01_overview.md)。

## 1. 扩展前判断

先核对已有算法和 dtype 能否覆盖所需的输入和位宽，再根据要改变的行为确定扩展位置。组件职责和可复用实现见 [量化组件 §1 量化组件概览](01_overview.md#1-量化组件概览)、[§2.2 已注册的算法](01_overview.md#22-已注册的算法) 和 [§3 数据类型组件](01_overview.md#3-数据类型组件)。

| 要改变的行为 | 扩展位置 |
| --- | --- |
| 校准、裁剪、舍入优化或结构变换 | 新增算法，优先复用已支持目标位宽的 dtype。按第 2 节选择算法类别。 |
| 数值编码、量化轴、分组粒度或 scale 编码 | 新增 dtype，按现有 Quantizer 的接口接入。 |
| 模型中张量进入算法或 Quantizer 的位置 | 修改对应模型的 wrapper。先确认新位置的张量 shape 和调用顺序。 |
| 导出 checkpoint 的字段或目标运行时的布局 | 检查部署方案、payload 适配和目标平台支持。 |

先选定一个要验证的模型部位和位宽组合。若还要支持权重导出，明确目标平台和运行时的 checkpoint 契约。当前 CLI 路径与平台约束见 [量化组件 §5.1 CLI 与平台约束](01_overview.md#51-cli-与平台约束)。

## 2. 新增量化算法

### 2.1 确定算法类别与构造参数

写算法前，先明确算法作用在哪条路径，并在注册项的 `targets` 中声明类别。`--quant_target` 选择模型部位，例如 `mlp`，该部位可以同时组装权重和激活算法。参数如何决定调用位置见 [量化组件 §2.3 算法与 CLI 配置](01_overview.md#23-算法与-cli-配置)。

| 算法类别 | 选择依据 | 推荐构造签名 |
| --- | --- | --- |
| `weight` | 输入是投影的权重，需要裁剪权重或自定义权重量化策略。 | `__init__(self, args, w_bits)`，由 `WeightQuantizer` 传入当前投影的权重位宽。 |
| `activation` | 在激活进入 dtype 前处理激活，并按需采集统计。 | `__init__(self, args)`，由 `ActivationQuantizer` 传入共享配置。 |
| `structure` | 需要在 Quantizer 上游变换张量，例如对 Linear 的激活和权重应用配对变换。 | `__init__(self, args, ctx)`，由 wrapper 或 `QuantizedMatmul` 传入 `AlgoBuildContext`，可读取 `dim_size` 和 `matrix_size`。 |

权重算法用构造时传入的 `w_bits` 判断支持位宽。它反映 `BitPolicy` 应用局部覆盖后的结果。需要权重形状时，可在构造时读取 `QuantLinear` 写入的 `args.w_size` 并保存在算法实例上。构造参数分发见 `amct_pytorch/quantization/modules/quant_base.py` 中的 `_build_algorithm()`。

### 2.2 实现前向、校准和 PTQ 状态

继承 `QuantAlgorithmBase`，在构造时调用 `super().__init__()` 并实现 `forward()`。基类的状态、参数接口与继承图见 [量化组件 §2.1 算法基类与注册](01_overview.md#21-算法基类与注册)。

- **复用 dtype。** 普通权重与激活算法在 `forward()` 返回处理后的浮点张量，由对应 Quantizer 调用 dtype。实现权重裁剪时，参考 `auto_clip.py` 中 LWC 的 `forward()` 和参数初始化。验证裁剪粒度及 16 bit 模块上的行为。
- **采集校准统计。** 需要激活统计时，参考 `auto_clip.py` 中 LAC 的 `calib_forward()` 和状态存取。校准时更新内部统计并原样返回输入对象。权重算法若需要额外的 Linear 输入，参考 `gptq.py` 的 `observe_input(inp, weight)`，在 hook 内按 `is_observe` 控制采集，并核对 `QuantLinear` 的调用条件。
- **自定义权重量化。** 需要在 dtype 数值表示上实现新的权重量化策略时，参考 `auto_round.py` 的 `quantize(weight, quant_obj)`。该 hook 接收普通算法处理后的权重和 dtype 对象。明确支持的 dtype、位宽和 shape，每个 `WeightQuantizer` 最多启用一个此类 hook。
- **配对结构变换。** 参考 `let.py` 中的变换及 `inv_t=True` 权重分支。接入 Linear 时，核对变换轴及激活和权重是否使用同一变换实例；wrapper 构造 `QuantLinear` 时通过 `structure=` / `activation=` 传入结构变换和激活量化器，由 `QuantLinear.forward()` 在输入侧执行变换、在权重侧折叠。每个变换位置最多组装一个结构算法。结构算法在自身 `forward()` 根据 `is_observe` 分发，观察时可采集统计并直通。调用位置见 [量化组件 §4.1 QuantGatedMLP 的权重和激活路径](01_overview.md#quantgatedmlp-的权重和激活路径)。
- **blockwise 部署导出。** 参与 `deploy --granularity block` 的 structure / activation 算法必须实现 `export_deploy_params()`，返回部署参数字典；基类默认实现抛出 `NotImplementedError`。算法类同时用 `algo_name` 声明部署类型名中的 token（如 `LET`、`FLATQUANT`、`LHT`、`LAC`），blockwise 导出会读取该字段。

上述算法文件在 `amct_pytorch/algorithms/quant/` 下。算法分类与状态分发可对照 [量化组件 §2.2 已注册的算法](01_overview.md#22-已注册的算法) 和 [§4.1 Quantizer 状态控制](01_overview.md#quantizer-状态控制)。

把参与求解的参数交给 `trainable_params()`。仅依赖统计或独立求解的算法可以返回空列表。普通命名参数可复用基类的 PTQ 接口。如果回载还需要 buffer 或其他统计状态，显式实现 `export_ptq_params()` 和 `load_ptq_params()`，并确认目标模型的 unit wrapper 能调用这两个接口。调用链见 [量化组件 §4.2 PTQ 参数回载流程](01_overview.md#42-ptq-参数回载流程)。

### 2.3 注册并接入 CLI

1. 在 `amct_pytorch/algorithms/quant/` 新建算法文件，用 `@ALGO_REGISTRY.register(name="...", targets=(...))` 声明唯一注册名和非空类别。例如单个权重类别写作 `targets=("weight",)`。
2. 在该目录的 `__init__.py` 中通过 `register_algorithms()` 导入算法类。用 `--algos` 传入注册名，验证 `build_algorithms_by_target()` 能在第 2.1 节选择的类别下构造该类。
3. 若算法需要公开新参数，在 `amct_pytorch/cli/llm/args.py` 中定义默认值和取值范围，验证所选 workflow 和 wrapper 能把参数传到算法构造处。

### 2.4 按需接入模块导出

调用 `WeightQuantizer.export_deploy()` 导出低比特权重时，自定义 `quantize()` 的算法还需提供 `export_deploy(weight, quant_obj)`，可参考 `auto_round.py` 的实现。当前 `deploy --granularity tensor` 从 checkpoint 转换选中的权重，遵循单独的 dtype 与部署方案契约。CLI 对算法和 PTQ 参数的限制见 [量化组件 §5.1 CLI 与平台约束](01_overview.md#51-cli-与平台约束)。

## 3. 新增量化数据类型

### 3.1 定义数值契约

- 分别列出权重和激活支持的位宽、浮点输入 dtype、shape、量化轴和分组要求。明确遇到不支持的位宽或不能整除的维度时如何处理。
- 定义新数据格式值域范围和舍入方式，以及 scale、zero point 的计算、形状和精度。覆盖全零组与端点值。
- 定义反量化输出。fake quant 按目标位宽量化再反量化，结果保持输入的浮点 dtype、设备和 shape，以供后续模型计算。
- 使用可学习算法做 PTQ 时，明确 fake quant 的梯度处理。INT 的 `round_ste(x)` 使用直通估计器（STE），实现为 `(torch.round(x) - x).detach() + x`。前向使用舍入后的值，使量化误差反映在 PTQ 损失中。反向沿 `+ x` 将上游梯度原样传回舍入输入。参考 `amct_pytorch/quantization/dtypes/int_impl.py`。

### 3.2 实现模块并注册

1. 在 `amct_pytorch/quantization/dtypes/` 实现 `nn.Module`。构造函数按顺序接收 `bits`、`is_act`、`block_size_col`、`scale_dtype`，并初始化 `self.is_observe = False`。在 `forward()` 中，观察态或 16 bit 时直接返回输入对象，其余情况按 `is_act` 调用对应的数值实现。
2. 参照 `int.py` 与 `int_impl.py` 的拆分，将状态和形状分发保留在模块中，将 scale 计算、舍入、反量化及所需的打包函数放在配套的 `*_impl.py` 中。现有的输入、输出与导出示例见 [量化组件 §3.1 INT 的前向和权重导出](01_overview.md#31-int-的前向和权重导出)。
3. 用 `@DTYPE_REGISTRY.register(name="...")` 注册，在同目录的 `__init__.py` 中通过 `register_dtype()` 导入。接入 CLI 时将名称加入 `amct_pytorch/cli/llm/args.py` 的 `--quant_dtype` 选项，并按模型部位逐一核对实际传入的位宽、shape 以及配套算法的兼容范围。

### 3.3 按需接入 tensorwise 部署

1. 为需要导出的组合实现 `export_deploy(weight)`。定义 `qweight` 的编码、打包轴和 shape，以及 scale 和其他必要字段的 dtype、shape 与含义。字段定义可对照 [量化算子 §2 输入输出](03_operators.md#2-输入输出)。
2. 接入 `deploy --granularity tensor` 时，在 `amct_pytorch/common/models/llm/common/deployment/` 同步 `schemes.py` 的方案和平台、`deploy_selection.py` 的 JSON 校验、`deploy_export.py` 的 payload 适配，以及 `deploy_validation.py` 的产物校验。单次导出的 JSON 规则使用同一方案，模型特化逻辑由对应适配器处理。已有约束和样例见 [量化组件 §5.1 CLI 与平台约束](01_overview.md#51-cli-与平台约束) 和 [量化算子 §6.1 INT W8A8 tensorwise 示例](03_operators.md#61-int-w8a8-tensorwise-示例)。

## 4. 扩展后的验证

### 4.1 单元与模块测试

| 检查项 | 验收条件 | 仓内测试参考 |
| --- | --- | --- |
| 算法注册与校准 | 检查注册名、继承关系和 `targets`。断言校准结果满足 `out is x` 且输入值未变化。需要统计时，同时断言统计值更新正确。 | `tests/unit_test/algorithms/test_quant_algorithm_base.py` |
| Quantizer 处理校验 | 观察前向调用 `calib_forward()` 并跳过 fake quant。关闭观察后验证普通 `forward()`、dtype 或自定义 `quantize()` 的实际调用。 | `tests/unit_test/quantization/modules/test_quant_base.py` |
| 结构变换与 PTQ 状态 | 验证激活与权重配对变换的数值等价性。对可学习参数检查梯度，对参数和统计状态检查导出、回载前后的一致性。 | `tests/unit_test/algorithms/test_let.py`、`tests/unit_test/algorithms/test_auto_clip.py` |
| dtype 数值与前向 | 用独立参考结果检查舍入、scale、限幅和反量化，覆盖全零组、分组边界及非法输入。断言观察态和 16 bit 原样返回输入，低比特前向保持 shape 和 dtype。涉及打包时验证编解码往返。 | `tests/unit_test/quantization/test_dtypes.py`、`tests/unit_test/quantization/test_fp.py` |

新增算法时更新 `test_quant_algorithm_base.py` 的预期注册名集合，按需为新算法补充构造 fixture。在已安装 AMCT 测试依赖的环境中，可以先运行以下契约测试，再执行与变更相关的数值测试。

```bash
python3 -m pytest \
  tests/unit_test/algorithms/test_quant_algorithm_base.py \
  tests/unit_test/algorithms/test_algorithms_registry_factory.py \
  tests/unit_test/quantization/modules/test_quant_base.py
```

结构变换可参考 [LHT 测试](../../../../tests/unit_test/algorithms/test_learnable_hadamard.py)中的维度整除、正交性和参数回载用例。

### 4.2 工作流与部署验证

1. **PTQ 产物。** 在训练 PTQ 量化参数前，先用 `extract_ptq_data` 为目标部位采集校准数据。采集完成后，通过 `--data_dir` 指定校准数据目录并运行 `ptq`。建议为本次训练指定新的参数落盘目录，以免已有文件导致跳过对应 unit。检查产物是否包含算法参数和所需统计。

   对可学习算法，逐项核对 `trainable_params()` 返回的参数与设计一致。例如 LWC 的可训练参数包含 `clip_factor_min` 和 `clip_factor_max`。`BlockwiseSolver` 先冻结 unit 参数，再收集并按对象去重，将入选参数设为 `requires_grad=True`。优化器初始化后，检查 `optimizer.param_groups` 中的参数集合与设计一致，入选参数均已启用梯度，其余参数保持冻结。通过一次反向传播和优化器步进验证入选参数实际参与训练。[PTQ 量化误差传导](03_operators.md#ptq-量化误差传导)

2. **block eval 回载。** 以匹配的模型、目标、算法、dtype 和位宽运行 `eval --granularity block --eval_mode quant`，传入正确的 PTQ 参数目录。评估以 `strict=False` 回载，文件缺失时也可能继续运行。回归用例应检查 `load_selected_layer_ptq_params()` 返回的 `loaded` 和 `missing`，并断言重建模块实际收到保存的参数与统计。流程见 [量化组件 §4.2 PTQ 参数回载流程](01_overview.md#42-ptq-参数回载流程)。
3. **部署与设备。** 涉及部署时，对照目标方案验证 payload、权重索引、量化描述和校验报告，并在指定平台加载，检查所选模块和数值结果。涉及自定义算子时，覆盖目标设备的编译、安装和运行。参考 [量化算子 §3.2 配套算子的编译与安装](03_operators.md#32-配套算子的编译与安装) 和 [§5 验证方法](03_operators.md#5-验证方法)。

工作流用例参考 `tests/unit_test/workflows/` 下的 `test_llm_ptq.py`、`test_llm_eval.py`。参数回载及部署产物用例参考 `tests/unit_test/common/models/llm/common/` 下的 `test_ptq_params.py`、`test_deploy_selection.py`、`test_ascend_deploy_export.py` 和 `test_deploy_validation.py`。

### 4.3 开发检查清单

- [ ] 算法已声明类别并在目标模块构造成功， dtype 已按目标位宽在两侧 Quantizer 构造成功。
- [ ] 观察态(`is_observe=True`)保持输入张量对象和数值不变，所需统计正确更新。量化态执行预期的算法与 dtype 分支。
- [ ] 已验证新增数值行为、边界输入及支持范围。依赖 PTQ 状态时，已确认保存的 unit 参数在 block eval 被回载。
- [ ] 接入部署或新增设备后端时，已核对方案、导出字段和目标环境的运行结果。

## 5. 文档和示例

新增组件后，同步增加配套注册名、CLI 配置参考和支持范围的配置文件和说明文档。位宽配置放在 `amct_pytorch/configs/`，模型部署 JSON 放在 `amct_pytorch/configs/deploy/`，复现命令和预期产物放在对应的 `examples/models/` 样例中。更新 `docs/zh/AMCT_Pytorch_LLM.md` 时，列明已验证的模型部位、位宽、平台和工作流阶段。

第 5.1 和 5.2 节为扩展开发的演示参考。完成对应组件的实现和注册后，可使用示例中的 `per_tensor_clip` 或 `grouped_int` 运行 CLI 验证。

### 5.1 新增权重裁剪算法，复用 INT dtype

1. 在算法目录新增 `per_tensor_clip.py` 并注册为 `per_tensor_clip`，类别为 `weight`。参照 LWC 的注册与 `forward()`，为每个权重矩阵学习一个裁剪系数，将其经 sigmoid 映射后乘以矩阵的绝对值最大值作为对称裁剪阈值。低比特权重裁剪后交给 INT dtype，16 bit 原样返回。沿用基类的校准和裁剪参数存取接口。
2. 从 Qwen3 MLP W4A8 配置出发，使用 `--quant_target mlp`、`--quant_dtype int` 和 `--bit_config amct_pytorch/configs/w4a8.yaml`。把 PTQ 与 block eval 的 `--algos lwc lac` 改为 `--algos per_tensor_clip lac`。新算法进入图中的权重裁剪位置。复用 [量化组件 §2.3 Qwen3 INT W4A8 样例图](01_overview.md#qwen3-int-w4a8-样例)。
3. 核对 `gate_proj` 的权重侧调用新裁剪算法后执行 INT4 fake quant。检查 `layer_<idx>_mlp.pt` 中的裁剪参数，通过 `--moe_mlp_param_dir` 将该目录传给 block eval，确认裁剪参数回载到对应算法实例。

### 5.2 新增分组 dtype，复用现有 Quantizer

1. 在 dtype 目录新增 `grouped_int.py` 和 `grouped_int_impl.py`。让 4 bit 权重与 8 bit 激活都沿最后一维每 32 个元素一组。令 `qmax = 2**(bits - 1) - 1`，zero point 为 0。用组内绝对值最大值除以 `qmax` 得到 FP32 scale，全零组的 scale 为 1。除以 scale 后用 `round()` 舍入并限幅到 `[-qmax, qmax]`，再乘回 scale。低比特分支校验最后一维可被 32 整除。
2. 注册 `grouped_int` 并加入 CLI 选项。用 `eval --granularity block --eval_mode quant` 评估 Qwen3，配置 `--quant_target mlp`、`--bit_config amct_pytorch/configs/w4a8.yaml` 和 `--quant_dtype grouped_int`，`--algos` 使用默认空列表。新 dtype 在权重侧和激活侧分别实例化，对应图中的两条 fake quant 分支。复用 [量化组件 §2.3 Qwen3 INT W4A8 样例图](01_overview.md#qwen3-int-w4a8-样例)。
3. 向两个 Quantizer 传入可手算的分组张量，验证权重侧读到 `bits=4, is_act=False`，激活侧读到 `bits=8, is_act=True`，逐组结果和输出 shape 符合预期。用 block eval 确认 Qwen3 wrapper 的两侧均能调用新 dtype。

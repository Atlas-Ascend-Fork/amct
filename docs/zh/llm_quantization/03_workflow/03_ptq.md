# PTQ数据准备、优化与评估

AMCT的LLM PTQ工作流支持按层提取校准输入、按Attention / MLP / expert单元校准和优化、保存算法参数，再回载参数评估量化模型的PPL。本文通过一个连续示例说明如何完成这个闭环，并介绍更换算法、控制量化范围和复用中间数据的方法。

> 本文说明如何提取PTQ校准数据、执行blockwise PTQ优化，并保存可供评估和部署使用的参数。

## 1. 工作流程与阶段产物

```text
确定模型、量化目标和采样配置
    ↓
extract_ptq_data：原始模型前向，捕获各层目标模块的输入
    ↓
校准中间数据：输入 .pkl + 必要的forward kwargs
    ↓
确定完整量化方案（dtype、位宽）和算法
    ↓
ptq：构建量化单元 → 生成浮点参考输出GT → 校准 / 优化
    ↓
PTQ参数：按层、按unit保存 .pt
    ↓
eval：按相同配置重建量化模型，回载PTQ参数，计算WikiText2 PPL
```

完整方案和算法也可以在数据提取前选好；但 **`quant_target` 必须在提取前确定**，因为它决定捕获哪个模块的输入。在模型、tokenizer、adapter、目标和采样配置一致时，同一份离线输入可以用于不同位宽、dtype或算法实验，无需每次重新提取。

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 数据提取 | 原始checkpoint、Pileval文本、目标与采样配置 | `data_dir` 下的各层输入和必要kwargs |
| PTQ校准 / 优化 | 原始checkpoint、离线输入、量化方案、算法 | 算法参数或统计状态，以及PTQ日志 |
| 量化评估 | 原始checkpoint、相同量化配置、PTQ参数、WikiText2 test | PPL和评估日志 |

这三个CLI可以分别运行。BF16和直转量化评估不依赖extract或PTQ。建议先获得这两组基线，再运行PTQ，以便区分“量化方案的损失”和“算法带来的改善”。

## 2. 选择量化目标、方案和算法

### 2.1 量化目标与处理单元

`--quant_target` 选择模块类别；模型adapter决定实际替换哪些模块，以及如何拆分 `PtqUnit`。一个unit是独立校准/优化和保存参数的单元，不一定等于整个Transformer block。

| `quant_target` | 目标 | 通用路径中的PTQ unit | 评估回载参数 |
| --- | --- | --- | --- |
| `attn-linear` | Attention线性投影 | 每层Attention模块 | `--attn_linear_param_dir` |
| `attn-cache` | Attention的Q/K/P/V等量化路径，具体由adapter实现 | 每层Attention模块 | `--attn_cache_param_dir` |
| `mlp` | Dense MLP | 每层一个MLP | `--moe_mlp_param_dir` |
| `moe` | MoE experts | 通常按expert拆分 | `--moe_mlp_param_dir` |

**当前extract和PTQ只支持 `--granularity block`，且每次只接受一个 `quant_target`。** 多目标任务需要分别提取和优化；量化评估可以同时指定多个目标并加载各自的参数目录。某模型是否支持某目标、shared expert是否参与PTQ，以其adapter为准。

### 2.2 量化方案

| 配置 | 含义 |
| --- | --- |
| `--quant_dtype` | 数值格式：`int`、`mxfp`、`hifp` 或 `fp` |
| `--bit_config` | YAML位宽策略；支持全局、模块分组和具体投影的覆盖 |
| `--algos` | 降低量化误差的算法，可按支持的组合传入多个名字 |

例如W4A8指权重4 bit、激活8 bit；LWC/LAC指学习权重和激活裁剪范围。它们是不同维度。`quant_target` 决定替换范围，bit policy决定所选模块的位宽，算法决定如何校准或优化。

以下YAML表示默认W4A8，并将Attention的 `o_proj` 覆盖为W8A8；实际生效范围取决于adapter对这些角色的使用：

```yaml
w_bits: 4
a_bits: 8
attn-linear:
  o_proj:
    w_bits: 8
    a_bits: 8
```

位宽条目需要成对提供 `w_bits` 和 `a_bits`。当前YAML接受4、8、16，具体dtype、硬件和模块仍有各自限制。未提供bit_config时默认位宽为16；因此仅写 `--eval_mode quant` 并不意味着已经启用低比特量化。

### 2.3 支持的数据格式

当前LLM CLI和dtype registry中可选的数据格式如下：

| `--quant_dtype` | 格式与代码行为 | 常见位宽 / 方案 | 使用时需要注意 |
| --- | --- | --- | --- |
| `int` | 对称整数格式；权重采用per-channel量化，激活采用dynamic per-token量化 | W8A8、W4A8、W4A4；16 bit表示保持浮点 | 通用blockwise PTQ/eval路径最成熟；实际可导出的位宽仍由模型适配器和部署平台决定 |
| `mxfp` | Microscaling浮点；每32个元素共享一个E8M0缩放指数，元素使用MXFP8（E4M3）或MXFP4（E2M1） | 通常为W8A8或W4A8；16 bit表示保持浮点 | 部署时权重输入维度通常需要满足32对齐；缩放粒度由MXFP的32-element group固定 |
| `hifp` | HiFloat浮点；代码提供HiFloat8和HiFloat4的fake quant实现 | 通常为W8A8；也可在支持的路径中使用4 bit | HiFloat8需要 `torch_npu` 原生支持；部署导出由模型适配器决定，不能只根据dtype名称判断通用导出能力 |
| `fp` | Block floating point；8 bit使用FP8 E4M3，4 bit使用FP4，并按block计算缩放因子 | 8/16 bit默认支持；4 bit需要 `--scale_dtype e8m0` | `--block_size_col` 当前支持 `1` 或 `128`；该dtype已注册到量化模块，但当前通用blockwise deploy白名单不包含 `fp`，不能直接当作通用部署格式使用 |

`scale_dtype` 只影响需要显式保存block scale的格式：当前CLI支持 `fp32` 和 `e8m0`。`block_size_col` 主要用于 `fp` 的block形状；`mxfp` 的32-element分组由实现固定。格式、位宽和部署平台必须一起检查，不能仅凭 `W4A8` 判断所有dtype或模型都支持同一种导出方式。

在当前公共部署契约中，已明确列出的组合是 `int/W8A8`、`mxfp/W8A8`、`mxfp/W4A8` 和 `hifp/W8A8`；`hifp` 的部分模型使用adapter-specific exporter，`fp` 则主要用于量化模块的fake quant / PTQ / eval验证。进入 `deploy` 前应以对应模型adapter和部署平台的校验结果为准。

### 2.4 当前LLM CLI已注册的算法

当前LLM CLI支持的算法、注册目标、适用范围和组合规则请参见[量化算法指南](../02_quantization_guide/03_algorithms.md)。

## 3. 模型实践：Qwen3.5-9B W4A4-MXFP

可参考[快速实践指导文档](../01_getting_started/02_quick_start.md)快速上手amct仓的模型实践。

以下结果来自Qwen3.5-9B的W4A4-MXFP实测。其中，MMLU-pro、MATH-500、Livecodebench三个数据集的精度结果是在vLLM-Ascend上使用Evalscope测评框架得到的，PPL列括号内为相对BF16基准的PPL变化。

统一PTQ训练口径为：`--epochs 15`、`--base_lr 1e-3`、`--cali_bsz 4`、`--nsamples 128`、`--optimizer adamw`。PTQ CLI每次只接受一个 `quant_target`，因此表中 `mlp+attn-linear` 行表示分别对 `mlp` 和 `attn-linear` 执行PTQ，评估时再同时加载两类参数；直转不需要传 `--algos`。

### learnable_had

| 量化模块 | 量化方法 | `--quant_target` 参数 | `--algos` 参数 | PPL | MMLU-pro | MATH-500 | Livecodebench |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **基准** | bf16 | — | — | 8.171 | 78.7 | 94 | 58.39 |
| **mlp** | 直转 | `mlp` | 不传 | 8.5094 (+0.3384) | 76.13 | 92 | 50.05 |
| **attn-linear** | 直转 | `attn-linear` | 不传 | 9.2901 (+1.1191) | 73.43 | 86.4 | 40.19 |
| **mlp+attn-linear** | 直转 | `mlp`、`attn-linear`（分别执行） | 不传 | 9.5269 (+1.3559) | 68.36 | 79 | 31 |
| **mlp** | learnable_had | `mlp` | `learnable_had` | 8.3457 (+0.1747) | 78.13 | 93.2 | 54.31 |
| **attn-linear** | learnable_had | `attn-linear` | `learnable_had` | 7.636 (-0.535) | 75.4 | 88.4 | 45.4 |
| **mlp+attn-linear** | learnable_had | `mlp`、`attn-linear`（分别执行） | `learnable_had` | 8.0504 (-0.1206) | 73.94 | 88 | 42.84 |

其中，`learnable_had` 的 `attn-linear`、`mlp+attn-linear` 以及 `flatquant` 的 `attn-linear` 的PPL低于BF16基线，均为已核对过的实测结果。PPL只反映当前模型在WikiText2 test和指定序列长度下的表现，PTQ优化与量化扰动可能在该评估集上产生有利变化；这不代表量化模型在所有任务上的能力都超过BF16，仍需结合下游评测结果判断。

### flatquant

| 量化模块 | 量化方法 | `--quant_target` 参数 | `--algos` 参数 | PPL | MMLU-pro | MATH-500 | Livecodebench |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **基准** | bf16 | — | — | 8.171 | 78.7 | 94 | 58.39 |
| **mlp** | 直转 | `mlp` | 不传 | 8.5094 (+0.3384) | 76.13 | 92 | 50.05 |
| **attn-linear** | 直转 | `attn-linear` | 不传 | 9.2901 (+1.1191) | 73.43 | 86.4 | 40.19 |
| **mlp+attn-linear** | 直转 | `mlp`、`attn-linear`（分别执行） | 不传 | 9.5269 (+1.3559) | 68.36 | 79 | 31 |
| **mlp** | flatquant | `mlp` | `flatquant` | 8.4084 (+0.2374) | 78.42 | 94 | 57.35 |
| **attn-linear** | flatquant | `attn-linear` | `flatquant` | 8.006 (-0.165) | 76.95 | 92.4 | 52.7 |
| **mlp+attn-linear** | flatquant | `mlp`、`attn-linear`（分别执行） | `flatquant` | 8.2118 (+0.0408) | 76.33 | 91 | 53.18 |

## 4. 调参、复用与续跑

| 参数 / 操作 | 使用说明 |
| --- | --- |
| `--nsamples`、`--seq_len`、`--seed` | 决定extract的校准样本。通用PTQ provider读取已保存输入；仅改变ptq命令中的采样参数不会重新采样或重切离线数据 |
| `--cali_bsz` | unit的batch size，默认4；显存不足时可减小，但仍需考虑该unit的输入和GT驻留开销 |
| `--epochs` | 梯度优化轮数，默认15；不代表GPTQ等无梯度算法也会训练这些轮次 |
| `--base_lr` | 基础学习率，默认 `1e-5`；此版本blockwise solver的实际参数组学习率为 `base_lr × 10` |
| `--optimizer`、`--lr_scheduler` | 默认 `adamw`、`cosine`，修改前核对当前optimizer/scheduler factory支持项；`--min_lr` 当前为保留参数，不生效 |
| `--start_block_idx`、`--end_block_idx` | PTQ处理范围 `[start, end)`；extract当前仍遍历全部模型层，不通过这两个参数限制提取范围 |
| `*_param_dir` | 可覆盖PTQ参数输出目录；eval需要明确传入对应目录，不会根据output_dir自动寻找之前的参数 |
| 更换算法、位宽、dtype | 可复用匹配的校准输入，但应使用新的PTQ参数目录，并同步修改eval配置 |
| 同配置中断续跑 | 使用原数据和参数目录重跑；workflow会按文件存在性跳过已保存unit，或显式缩小待处理层范围 |

自动跳过只检查文件是否存在，不验证文件内容、配置或完整性。发现空文件、损坏文件或旧实验残留时，应核对并单独处理对应产物，再续跑。不要跨方案共用参数目录。

原始输入与PTQ参数的复用条件不同：输入来自浮点模型，通常可以跨算法使用；参数则与模型、adapter、算法、dtype、位宽和校准配置绑定。FlatQuant等算法即使不同配置下参数形状相同，也不能据此认为优化结果通用。

## 5. 如何判断PTQ是否有收益

三组评估均使用WikiText2 test，保持模型、tokenizer、AMCT版本、`seq_len` 和量化覆盖范围一致。PPL越低通常越好，建议记录：

| 结果 | 说明 |
| --- | --- |
| `PPL_bf16` | 原始模型基线 |
| `PPL_direct` | 相同量化方案，不使用算法和PTQ参数 |
| `PPL_ptq` | 相同量化方案，使用算法并回载完整PTQ参数 |

```text
ptq_gain = PPL_direct - PPL_ptq
```

`ptq_gain > 0` 表示这次算法及其校准/优化状态相对直转改善了PPL；是否满足交付要求，还要看目标模型和业务要求。局部MSE下降不保证整网PPL一定改善，也不应给所有模型和位宽套用统一的绝对PPL阈值。

若量化PPL异常优于BF16，优先核对评估模式、数据和实际量化范围。

PTQ输出是算法参数或统计状态，不是完整的部署权重。进入 [部署导出](04_deploy.md) 时还需确认对应模型、算法和导出路径能够消费这些状态。

## 6. 常见问题

| 现象 | 优先检查 |
| --- | --- |
| `PTQ input file not found` 或data_dir为空 | extract是否成功；extract与ptq是否使用同一data_dir |
| 提示只支持单个quant_target | 将Attention、MLP/MoE分成不同extract/PTQ调用，评估时再合并目标 |
| 不足以生成指定数量的校准样本 | 检查Pileval可达性和有效token数；调整nsamples/seq_len后重新提取，不能只修改ptq参数 |
| PTQ没有epoch日志 | 检查是否选了有可训练参数的算法、adapter是否枚举到unit，以及参数文件是否已存在导致跳过；GPTQ无梯度循环属于预期 |
| `.pt` 缺层或缺expert | 检查实际层范围、unit数量、失败日志和中断位置；文件数量按adapter的unit枚举核对 |
| PTQ完成但评估没改善或回载失败 | 检查相同模型、dtype、bit_config、algos和目标目录；核对文件覆盖及实际回载，不要只看参数目录存在 |
| BF16模式拒绝bit_config | BF16配置不能含低于16 bit的条目，使用 `configs/bf16.yaml` |
| 量化评估仍等于浮点结果 | 检查是否使用 `granularity=block`、正确quant_target，以及bit_config是否真的启用低比特 |

## 7. 相关参考

- [上游Qwen3.5完整示例与结果记录](https://gitcode.com/cann/amct/tree/master/examples/models/qwen3.5-9B)
- [模型评估](02_eval.md)
- [量化方案](../02_quantization_guide/02_scheme.md)与[量化算法](../02_quantization_guide/03_algorithms.md)
- [配置参考](../06_reference/04_config.md)与[输出产物参考](../06_reference/05_artifacts.md)
- [故障排查](../07_troubleshooting/01_troubleshooting.md)

# 量化算子

本文说明 LLM CLI 所用算子的计算形式、输入输出、后端选择和误差验证。组件调用关系见 [量化组件](01_overview.md)。源码和测试路径相对于 AMCT 仓库根目录。

## 1. 各阶段的计算形式

fake quant 将浮点输入量化后反量化，保留低比特格式带来的数值误差，并把浮点结果交给后续的 `F.linear` 或 `torch.matmul`。实际张量 dtype 表示计算中传递的类型，INT4 等量化格式决定模拟的数值表示。原生 cast 或配套算子可以承担 fake quant 中的编码与还原。

| 阶段 | 算子行为 | 是否执行 fake quant | 实际张量 dtype 或编码 |
| --- | --- | --- | --- |
| 校准数据采集 | `extract_ptq_data` 运行浮点前向，保存目标部位的输入。 | 否。 | 沿用模型的浮点 dtype，例如 BF16。 |
| PTQ 参考前向 | 打开观察态，按需采集算法统计并生成参考输出。 | 否。 | 当前 `llm_ptq.py` 将 unit 和浮点输入转为 FP32。 |
| PTQ 求解 | 关闭观察态，按低比特格式模拟量化。可学习参数用 unit 输出的重构误差求解。 | 对启用量化的低比特路径执行。 | 常规路径返回 FP32 张量参与前向。HiFloat 可能在内部使用其他工作 dtype，见第 3 节。 |
| block eval | `bf16` 使用原始浮点 block，`quant` 重建量化 block。 | `bf16` 关闭。`quant` 按目标和位宽启用。 | fake quant 后恢复模型的浮点 dtype。以 BF16 模型的 Qwen3 W4A8 为例，`F.linear` 接收的权重和激活仍为 BF16。 |
| tensorwise 导出 | `deploy --granularity tensor` 将选中的权重转换为部署方案要求的表示。 | 否。执行真实权重编码。 | 低比特权重和 scale 等配套数据，例如 INT W8A8 的 `int8` 权重。 |
| 部署推理 | 推理框架加载导出产物，按部署方案和设备选择运行时算子。 | 由推理框架的执行路径决定。 | 权重与元数据使用部署方案的存储类型，算子计算 dtype 由运行时决定。 |

观察态的调用和 PTQ 的参数存取见 [量化组件 §4.1 Quantizer 状态控制](01_overview.md#quantizer-状态控制) 和 [§4.2 PTQ 参数回载流程](01_overview.md#42-ptq-参数回载流程)。扩展时的校准契约见 [量化扩展开发指南 §4.3 开发检查清单](02_extension.md#43-开发检查清单)。

### 1.1 模型中的算子职责

| 路径 | 仓内模型示例与算子作用 |
| --- | --- |
| 权重量化 | Qwen3 MLP W4A8 的 `gate_proj` 对权重按输出通道计算 scale，模拟 INT4 舍入和反量化，再将浮点权重交给 `F.linear`。[Qwen3 MLP 常规适配](#41-qwen3-mlp-常规适配) |
| 激活量化 | 同一 MLP 的 gate／up 投影共享同一个输入量化器对象，由各自的 `QuantLinear` 分别对输入执行激活量化。INT8 fake quant 对输入的每个 token 动态求 scale，还原后的浮点激活供对应投影使用。输入为 FP16 时，使用 FP32 计算 scale、量化和反量化，最后转回 FP16，避免 scale 舍入使有限峰值溢出。[Qwen3 W4A8 样例图](01_overview.md#qwen3-int-w4a8-样例) |
| KV Cache 量化 | Qwen3 Attention 使用 `attn-cache` 的 K8／V8 配置时，在 QK 和 PV 计算前分别对 K、V 做 INT8 fake quant，模拟低比特表示对 Attention 的影响。推理时 KV Cache 的写入、读取和存储 dtype 由运行时决定。[Qwen3 Attention 封装示例](#42-qwen3-attention-封装示例) |
| PTQ 计算 | Qwen3 MLP W4A8 样例使用 LWC 和 LAC。观察态生成浮点参考输出，量化态让裁剪和 fake quant 产生的输出差异进入重构损失，用于更新裁剪系数。[PTQ 量化误差传导](#ptq-量化误差传导) |
| 部署推理 | DeepSeek-V4.1-Flash 在 Atlas A3 的路径导出 INT8 权重及 scale，并声明 `W8A8_DYNAMIC`。vLLM-Ascend 加载产物，按该方案动态量化激活并选择运行时算子。[DeepSeek-V4.1 Atlas A3 部署样例](../../../../examples/models/deepseekv4.1/README.md) |

## 2. 输入输出

### 2.1 通用设计与接口

**dim 数量**指张量的维数，对应 `x.dim()`。例如 Linear 权重 `[out, in]` 的 dim 数量为 2。`dim=-1` 表示最后一条轴。

| 接口 | 张量契约 |
| --- | --- |
| `forward(x, v=0.0)` | Quantizer 调用的 dtype 入口。观察态或 `bits == 16` 时，dtype 模块原样返回输入对象。其余受支持的位宽进入 fake quant。 |
| `fake_quant(...)` | 执行量化和反量化，恢复输入的 shape 和浮点 dtype。直接调用时由调用方满足位宽和轴对齐等要求。 |
| `export_deploy(x, v=0.0)` | 对受支持的权重格式生成 `qweight` 和 scale 等元数据。返回字段及张量 dtype 由各格式约定。 |

`v` 是舍入输入的偏移，用于 AutoRound 等路径。INT 权重、MXFP 和 Block FP 在舍入时使用它。INT 激活按当前最后一维向量计算 scale，默认动态 per-token。LAC 的 `--is_per_tensor` 控制裁剪统计，裁剪后仍按所选 dtype 的粒度量化。[量化组件 §2.2 已注册的算法](01_overview.md#22-已注册的算法)

#### 量化粒度

量化粒度决定哪些元素共享一个 scale。以 `[M, K]` 矩阵为例，`M` 为行数，`K` 为列数，`G` 为每组的元素数，`Block_size` 为方块边长。

| 粒度 | 共享范围 | scale 布局 |
| --- | --- | --- |
| per-tensor | 整个张量共享一个 scale。 | 1 个标量。 |
| per-channel | Linear 权重的每个输出通道共享一个 scale，对应矩阵的一行。 | `[M, 1]`。 |
| per-token | 激活的每个 token 共享一个 scale，覆盖该 token 的所有特征。 | `[M, 1]`。激活为 `[B, S, D]` 时，scale 为 `[B, S, 1]`。 |
| per-group | 沿列方向将每行划为 `1 × G` 的组，每组共享一个 scale。 | `[M, K/G]`，要求 `K` 为 `G` 的倍数。 |
| per-block | 沿行、列两维划分 `Block_size × Block_size` 的方块，每块共享一个 scale。 | 支持边缘补齐时为 `[ceil(M/Block_size), ceil(K/Block_size)]`。 |

下图以 `4 × 4` 矩阵演示，`G` 和 `Block_size` 均取 2。每幅图中相同字母的元素共享一个 scale。

```text
per-tensor    per-channel / per-token    per-group (1×2)    per-block (2×2)
a a a a       a a a a                    a a b b            a a b b
a a a a       b b b b                    c c d d            a a b b
a a a a       c c c c                    e e f f            c c d d
a a a a       d d d d                    g g h h            c c d d
```

标准 MicroScaling（MX）在每组 `G=32` 个元素间共享一个 E8M0 scale。AMCT 的 MXFP 对应上图的 per-group 布局，按行使用 `1 × 32` 的组。[OCP Microscaling Formats v1.0 §5.2](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

#### 分组与分块的 scale 类型

每组或每块的共享乘数记为 `group_scale`。E8M0 是 8 位指数、0 位尾数的无符号格式，有限值为 `2**e`，指数编码的偏置为 127。[OCP Microscaling Formats v1.0 §5.4.1](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

| scale 格式 | AMCT 路径 | 导出的 `weight_scale` |
| --- | --- | --- |
| FP32 | Block FP 使用 `--scale_dtype fp32`，按块计算浮点乘数。 | 保存浮点乘数，FP32 工作输入时为 `torch.float32`。 |
| E8M0 | MXFP 固定使用 E8M0，每个 `1 × 32` 组共享一个指数。 | `torch.uint8` 保存指数码 `e + 127`。 |
| E8M0 | Block FP 使用 `--scale_dtype e8m0`，每块使用二的幂作为乘数。 | 保存乘数 `2**e`，FP32 工作输入时为 `torch.float32`。 |

例如 scale 为 `0.125 = 2**(-3)` 时，MXFP 导出的字节为 `124`，Block FP 的 E8M0 路径导出浮点值 `0.125`。CLI 接受的 scale 选项为 `fp32` 和 `e8m0`。[AMCT CLI 参数定义](../../../../amct_pytorch/cli/llm/args.py)

### 2.2 INT

`int.py` 按 `is_act` 调用 `int_impl.py` 中的激活或权重量化。两条路径均以绝对值最大值除以 `qmax = 2**(bits - 1) - 1` 作为 scale，并设置 scale 下限。zero point 为 0。缩放后用 `torch.round()` 舍入并限幅，fake quant 乘回 scale 并恢复输入浮点 dtype。舍入的梯度处理见 [量化扩展开发指南 §3.1 定义数值契约](02_extension.md#31-定义数值契约)。

| 路径 | 输入和粒度 | 整数码值域 |
| --- | --- | --- |
| 激活 | 例如 `[B, S, D]`，沿最后一维求 scale，shape 为 `[B, S, 1]`。 | `[-2**(bits - 1), qmax]` |
| 权重 | 二维 `[out, in]`，沿 `in` 求 scale，每个输出通道一个 scale，shape 为 `[out, 1]`。 | 对称区间 `[-qmax, qmax]`。权重舍入支持偏移 `v`。 |

INT8 的 dtype 权重导出返回 `qweight`（`int8`，`[out, in]`）和 `weight_scale`（FP32，`[out, 1]`）。tensorwise 路径的适配见 [INT W8A8 tensorwise 示例](#61-int-w8a8-tensorwise-示例)。

#### INT4 打包与解包

`int_impl.py` 的 `pack_4bit()` 面向 W4A8 MoE GEMM 的权重布局。权重先量化为 `[-7, 7]` 内的有符号 INT4 码，再转为 `torch.int8`，用 `[out, in]` 张量的每个元素承载一个码。`out` 须为偶数。对于同一输入列 `j`，把输出通道 `2i` 的码放入低 4 bit，`2i+1` 的码放入高 4 bit。每两个输出通道共用一个字节。

```mermaid
flowchart LR
    codes["INT4 量化码 [out, in] · int8 承载"] -->|"打包相邻输出通道"| packed["qweight [out/2, in] · int8 字节"]
    packed -->|"拆分并符号扩展"| restored["INT4 量化码 [out, in] · int8 承载"]
```

按上述布局解包时，从每个字节取出低、高 4 bit，分别按有符号 4 bit 解读，再交错写回相邻的两行，得到 `int8` 的 `[out, in]` 量化码。`0x8` 到 `0xF` 解读为 `-8` 到 `-1`。例如同列的 `5` 和 `-7` 打包为 `0x95`，以 `int8` 查看该字节为 `-107`，拆分后还原 `5` 和 `-7`。按行乘以恢复后的 FP32 scale 可得到浮点权重。

`QuantDequantInt.export_deploy()` 返回以下 CPU 张量。按此 payload 保存时，字段的落盘 dtype 和 shape 如下。

| 字段 | shape | 落盘 dtype | 语义 |
| --- | --- | --- | --- |
| `qweight` | `[out/2, in]` | `int8` | 每个字节存两个有符号 4 bit 码。 |
| `weight_scale` | `[out, 1]` | `uint64` | 按位存储每个输出通道的 FP32 scale。小端布局下，读取低 32 bit 并按 FP32 位模式解释。 |
| `weight_bias` | `[out]` | `float32` | W4A8 MoE GEMM 的辅助项。 |

这是 INT4 dtype 导出接口的张量契约。当前 tensorwise CLI 的 INT 方案为 W8A8。[支持范围](#6-支持范围)

### 2.3 MXFP

`mxfp.py` 采用 per-group 布局，沿最后一维划分 `1 × 32` 的组，每组共享一个指数。该轴长度须为 32 的倍数。对输入按共享指数缩放后，MXFP8 在 E4M3 值域内舍入，最大有限幅值为 448。MXFP4 使用 E2M1，最大幅值为 6。`fp_impl.py` 的逐元素舍入在半步处远离零。fake quant 再乘回共享 scale，恢复原 shape 和浮点 dtype。

对二维权重 `[out, in]`，MXFP8 的 `qweight` 为 `torch.float8_e4m3fn`，shape 为 `[out, in]`。MXFP4 沿输入维打包，`qweight` 为 `uint8`，shape 为 `[out, in/2]`。两者的 `weight_scale` 均以 `uint8` 保存 E8M0 共享指数，shape 为 `[out, in/32]`。还原时将字节 `e` 解码为 `2**(e - 127)`，`0xff` 对应 NaN。`fp_impl.py` 的 `weight_dequant()` 对该布局使用 `block_size=32` 和 `is_mx=True`，读取打包的 MXFP4 时还使用 `is_packed=True`。

### 2.4 Block FP

`fp.py` 将输入展成二维矩阵，沿最后一维保留列，再按 `[128, block_size_col]` 分块。`block_size_col=128` 对应 per-block 的 `128 × 128` 方块，取 1 时对应 `128 × 1` 的列向分组。边缘补齐后按块算 scale，再裁回原 shape。默认 `fp32` 路径按块内最大绝对值与格式的最大有限值求 scale，`e8m0` 路径用二的幂。FP8 使用 E4M3，FP4 使用 E2M1 并要求 `scale_dtype=e8m0`。两种格式复用 `fp_impl.py` 的逐元素舍入和反量化函数。

对二维权重 `[out, in]`，`fp32` 和 `e8m0` 两条路径都将 `weight_scale` 保存为浮点乘数，shape 为 `[ceil(out/128), ceil(in/block_size_col)]`。FP8 的 `qweight` 为 `torch.float8_e4m3fn`，shape 为 `[out, in]`。FP4 导出要求 `in` 为偶数，`qweight` 为 `uint8`，shape 为 `[out, in/2]`。

### 2.5 HiFloat

`hifp.py` 提供 HiFloat4、HiFloat8 的 fake quant。HiFloat4 默认沿最后一维每 64 个元素分组，该维长度须为 64 的倍数。组内使用多级 scale，每个元素的 4 bit 码记录符号和舍入后的幅值，幅值码为 0 到 7。

`hif4_pack()` 将二维权重沿输入维打包，权重码为 `uint8`，shape 为 `[out, in/2]`。`scale` 为 `uint8`，shape 为 `[out, in/64, 4]`，每组占 4 字节。`hif4_unpack(scale, value)` 按该布局还原 `[out, in]` 的浮点权重。HiFloat8 的 fake quant 通过编码和解码往返完成。两者的后端及工作 dtype 见 [HiFloat 后端选择](#31-hifloat-后端选择)。

## 3. 执行后端与选择条件

| 使用 PyTorch 算子的路径 | 计算内容 | AMCT 源码 |
| --- | --- | --- |
| INT | 激活或权重的 scale 计算、舍入和反量化。 | [amct_pytorch/quantization/dtypes/int_impl.py](../../../../amct_pytorch/quantization/dtypes/int_impl.py) |
| MXFP、Block FP | 复用指数计算、逐元素舍入和权重反量化的辅助函数。Block FP 的分块和 scale 计算位于 `fp.py`。 | [amct_pytorch/quantization/dtypes/fp_impl.py](../../../../amct_pytorch/quantization/dtypes/fp_impl.py) · [amct_pytorch/quantization/dtypes/fp.py](../../../../amct_pytorch/quantization/dtypes/fp.py) |
| HiFloat4 参考实现 | `_hif4_fake_quant_reference()` 用 PyTorch 模拟分组缩放和舍入。 | [amct_pytorch/quantization/dtypes/hifp_impl.py](../../../../amct_pytorch/quantization/dtypes/hifp_impl.py) |

### 3.1 HiFloat 后端选择

依赖设备后端的 HiFloat 路径使用 TorchNPU 原生 cast 或 `amct_ops`。验证设备转换能力时，核对实际使用的后端和返回张量。

| 格式 | 后端与选择条件 | 张量结果 |
| --- | --- | --- |
| HiFloat8 | `hifp_impl.py` 先探测 TorchNPU 原生双向 cast。探测通过时使用 `torch_npu.npu_dtype_cast` 往返。探测未通过，或原生调用抛出 `RuntimeError`／`OSError` 时，尝试 `amct_ops.hifloat8_cast`。两条路径均不可用时抛出 `RuntimeError`。 | 原生 cast 将 HiFloat8 还原为输入的浮点 dtype。`amct_ops` 在 NPU 上把 FP16／BF16 编码为同 shape 的 `uint8`，再解码为浮点。回退包装层按需把输入转为 BF16 并移到 NPU，往返后恢复原 device 和 dtype。 |
| HiFloat4 | 底层 `hifloat4_fake_quant()` 对 NPU 上的 FP16／BF16 输入尝试用 `amct_ops.hifloat4_cast`。低层输入条件不满足，或导入遇到 `ImportError` 时，使用 PyTorch 参考实现。扩展库加载的 `OSError` 和已选中算子的执行异常会向上传递。 | 自定义算子直接返回同 shape、同 dtype 的浮点张量。dtype 模块会把其他浮点输入先转 BF16 做 fake quant，再恢复原 dtype。 |

### 3.2 配套算子的编译与安装

使用 `amct_ops` 时，检查目标设备的 CANN、PyTorch 和 TorchNPU 环境，并确认配套算子包可导入。当前统一 wheel 的包初始化会加载 HiFloat4 和 HiFloat8 两个扩展库。单独构建一项时，需要已有可用的另一项扩展库。构建与安装步骤见 [AMCT 算子构建与打包](../../../../amct_ops/README.md#构建与打包)。

源码定位可沿 `Python API → torch.ops.amct → C++ 注册与 Host → Ascend C kernel`。入口位于 `amct_ops/hifloat4_cast/` 和 `amct_ops/hifloat8_cast/`。

## 4. 与模型适配的关系

### 4.1 Qwen3 MLP 常规适配

Qwen3 的 `QuantQwen3MLP` 复用 `QuantGatedMLP`。gate／up 各自通过 `QuantLinear` 持有 `WeightQuantizer`，共享的 `input_quant` 采用 `gate_proj` 的激活位宽，并由各投影的 `QuantLinear` 分别通过 `algo_refs` 执行。`down_proj` 通过自身绑定的 `hidden_quant` 按 `down_proj` 的激活位宽处理门控运算得到的中间激活。用通用 `QuantGatedMLP` 封装的 routed expert 和 shared expert 同样按各自分组的位宽接入这些量化点。[量化组件 §2.3 Qwen3 INT W4A8 样例图](01_overview.md#qwen3-int-w4a8-样例)

### 4.2 Qwen3 Attention 封装示例

以 `amct_pytorch/configs/example_w4a8.yaml` 为 `--bit_config`，block 量化评估选择 `--quant_dtype int --quant_target attn-linear attn-cache`，沿用默认的空算法列表。这里的 `attn-cache` 控制 QK 和 PV 操作数的 fake quant。运行时的 KV Cache 存储由推理框架决定。

| 位置 | 位宽与量化点 |
| --- | --- |
| Q／K／V 投影 | 各投影权重为 W4。wrapper 将按 `q_proj` 的 A8 构造的输入量化器绑定到三个投影；每个投影的 `QuantLinear` 各自执行激活量化（共享同一算法对象，但分别执行）；启用结构算法时还各自执行输入结构变换。 |
| 输出投影 | `o_proj` 采用 W8A16。权重执行 INT8 fake quant，激活的 dtype 模块直通。 |
| QK | Q16／K8。K 以 `[B, H, S, D]` 进入右侧 Quantizer，沿最后一维 `D` 计算 scale。 |
| PV | P16／V8。P 为 softmax 后的注意力概率。V 转置为 `[B, H, D, S]` 后进入右侧 Quantizer，沿序列维 `S` 计算 scale，再转回执行 Matmul。 |

`B` 为 batch 大小，`H` 为参与 Matmul 的头数，`D` 为 head dim，`S` 为 key／value 的序列长度。换用分组 dtype 时，低比特 V 路径的 32 元素（MXFP）或 64 元素（HiFloat4）对齐要求作用在 `S` 上。若组合 LET 等结构算法，还需核对变换维度。`QuantizedMatmul` 会拒绝 `attn-cache` 与 `learnable_had` 的组合。当前 PV 右侧的 LET 按 `D` 构造，在 `S=4096、D=128` 时与 V 的最后一维不匹配。源码入口为 `amct_pytorch/common/models/llm/qwen/qwen3/quant_module.py`、`amct_pytorch/common/models/llm/common/attention_forward.py` 和 `amct_pytorch/quantization/modules/quant_matmul.py`。

### 4.3 DeepSeek-V4 特化适配

DeepSeek-V4 的 `wo_a` 在启用 `attn-linear` 时包装为 `QuantLinear`（`a_bits=16`，无 structure / activation），权重仍由其中的 `WeightQuantizer` 处理；未启用 `attn-linear` 时保持原始 `nn.Linear`。前向不调用 `QuantLinear.forward()`，而由 `_wo_a_apply()` 取出二维权重 `[g*r, d]` 量化后重排为 `[g, r, d]`，和形状为 `[b, s, g, d]` 的激活一起执行 `einsum("bsgd,grd->bsgr")`。量化粒度和格式沿用通用权重路径，分组重排与后续运算由模型决定。源码见 `amct_pytorch/common/models/llm/deepseek/deepseek_v4/quant_module.py` 的 `_wo_a_apply()`。

## 5. 验证方法

### 5.1 数值验收

| 检查内容 | 比较对象与判据 |
| --- | --- |
| 实现一致性 | 固定输入、位宽、量化轴、scale 和舍入方式，用同格式的参考结果对照实际算子。检查输出 shape、dtype 和 device。验证 INT4 打包时，拆分后逐元素比对量化码。仓内 HiFloat4 的 FP16／BF16 随机用例对照 PyTorch 参考结果，要求最大绝对误差 `< 1e-6`。 |
| 格式量化误差 | 比较量化前的浮点输入与反量化结果，记录最大、平均绝对误差，并单独统计饱和样本。INT 在就近舍入、`v=0` 且未发生饱和时，给定 scale `s` 的理论绝对误差上界为 `s/2`，实际比较需计入浮点运算误差。HiFloat 按格式和输入区间使用对应测试判据。例如仓内 HiFloat8 的 FP16／BF16 随机往返测试对 `abs(x) > 1e-4` 的样本要求最大相对误差 `< 0.25`。 |
| 模型影响 | 可学习 PTQ 求解时记录重构 MSE，并验证梯度能到达预期参数。block eval 用相同模型、数据和序列长度比较浮点 PPL 与量化 PPL，再按实际模型和量化方案确定可接受范围。 |

#### PTQ 量化误差传导

以 Qwen3 MLP INT W4A8 的 LWC 和 LAC 为例，选取一个能触发裁剪和舍入误差的校准批次，核对一次前向、反向和参数更新。

1. 在观察态记录浮点参考输出 `y_ref`。用同一输入在量化态前向，核对裁剪后的权重和激活分别经过 INT4、INT8 fake quant，再对照参考计算复核 `y_quant` 和 `MSE(y_quant, y_ref)`。
2. 在 `backward()` 后、优化器步进前，核对相应裁剪系数的梯度存在、有限，并与参考梯度一致。参考计算沿用 INT 的 STE，只在舍入节点上直通上游梯度，scale 和限幅按各自的规则求导。对照 `BlockwiseSolver` 时，将 MSE 除以其 `detach()` 后的值再反传，MSE 为 0 时分母取 1。
3. 对参考梯度非零的系数，检查一次有效的优化器步进后参数发生预期变化。进入求解的参数集合及 `requires_grad` 检查见 [量化扩展开发指南 §4.2 工作流与部署验证](02_extension.md#42-工作流与部署验证)。

### 5.2 仓内测试参考

| 验证对象 | 测试和检查项 |
| --- | --- |
| dtype 数值及布局 | `tests/unit_test/quantization/test_dtypes.py` 覆盖观察态、16-bit 直通、分组和导出。`tests/unit_test/quantization/test_int_half_scale.py` 校验 INT4 打包样例的字节值、shape 和 scale dtype。`tests/unit_test/quantization/test_fp.py` 覆盖分块 scale、补齐及导出。 |
| PTQ 参数与梯度 | `tests/unit_test/common/optimization/test_blockwise_solver.py` 检查训练参数的收集、去重和梯度开关。`tests/unit_test/quantization/test_dtypes.py` 中的 `test_int_quant_passes_gradient_through_ste()` 检查 INT dtype 的反向梯度。 |
| HiFloat 后端 | `tests/unit_test/quantization/test_hifp_impl.py` 用 CPU 参考或 mock 验证回退。设备上用 `tests/amct_ops/test_hifloat4_cast.py` 做参考结果对照，用 `tests/amct_ops/test_hifloat8_cast.py` 检查往返、边界与特殊值。 |
| HiFloat8 设备冒烟 | 在目标环境运行 `python3 tests/amct_ops/run_hifloat8_dtype_smoke.py --backend auto`，也可选择 `--backend native` 或 `--backend amct_ops`。输出记录实际后端、shape／dtype／device 契约和误差指标，误差是否达标按本节对应测试判据确认。 |

## 6. 支持范围

| dtype 注册名 | PTQ／block eval 的 fake quant | dtype 权重导出 | tensorwise CLI 方案与样例 | 仓内验证参考 |
| --- | --- | --- | --- | --- |
| `int` | INT4、INT8。 | INT4、INT8。 | INT W8A8，通用平台校验覆盖 `A3` 和 `ascend950`。 | dtype、打包单测和 W4A8 样例。 |
| `mxfp` | MXFP4、MXFP8。 | MXFP4、MXFP8。 | MXFP W4A8、MXFP W8A8，通用平台校验要求 `ascend950`。 | dtype 单测和 W4A8 样例。 |
| `fp` | Block FP8 和使用 `e8m0` scale 的 FP4。 | 对应的 FP8、FP4。 | 尚未提供样例。 | 数值与导出单测。 |
| `hifp` | HiFloat4、HiFloat8，后端条件见第 3 节。 | HiFloat8。 | HiFloat8 W8A8，要求 `ascend950`，由模型适配器导出。见 [DeepSeek V4.1 HiFloat8 W8A8 权重转换样例](../../../../examples/models/deepseekv4.1/README.md#ascend-950-hifloat8-部署)。 | 参考实现、后端 mock 与 NPU 算子用例。 |

当前 `deploy --granularity tensor` 可选 INT W8A8、MXFP W4A8、MXFP W8A8 和 HiFloat8 W8A8，以 `amct_pytorch/common/models/llm/common/deployment/schemes.py` 和模型适配器的校验为准。样例状态对应可由本版本 CLI 执行的 tensorwise 部署样例。仓内 dtype 与设备验证入口见 [§5 验证方法](#5-验证方法)。DeepSeek-V4-Flash W4A8 样例记录了 INT 和 MXFP 的 PTQ 与 block eval，量化评估使用了该样例的单卡专家卸载脚本。[AMCT DeepSeek-V4-Flash W4A8 量化样例](../../../../examples/models/deepseek-v4-flash-w4a8/README.md)

### 6.1 INT W8A8 tensorwise 示例

以仓内 Qwen3.6 MoE INT W8A8 配置为例，导出将选中的二维 BF16 权重转换为 `int8` 并附带 scale 等字段。INT dtype 的 FP32 scale 经部署适配转换为 BF16。A8 表示推理侧的动态激活量化。[AMCT Qwen3.6 MoE INT W8A8 部署配置](../../../../amct_pytorch/configs/deploy/qwen/qwen3_6_moe/qwen3_6_moe_w8a8_int.json) · [Tensorwise 部署导出](../03_workflow/04_deploy.md)

# AMCT PyTorch W8/W4 Per-Group 量化示例

本示例演示如何用 **AMCT PyTorch** 对 `torch.nn.Linear` 做 **权重 W8/W4 per-group（逐组）量化**。

- per-group：沿权重 reduce 轴 K 按 `group_size` 分组，每组独立计算 scale/offset，相比 per-tensor/per-channel 能降低 W4 低比特量化误差。
- 支持 **A8W8、A8W4、A16W4**（A16W4 为 weight-only，仅压权重、激活保持 float）。
- `torch.nn.Linear` 导出到 ONNX 后对应 `MatMul` 或 `Gemm`，两者均支持。

## 目录结构

```
examples/per_group_quant/
├── README.md                 # 中文说明（本文件）
├── README_en.md              # English README
├── run_per_group_quant.py    # 可运行示例
└── configs/
    ├── a8w8_per_group.pbtxt
    ├── a8w4_per_group.pbtxt
    └── a16w4_per_group.pbtxt
```

## 环境要求

- Python 3.11、PyTorch（示例在 CPU 环境即可运行）
- `onnx`、`protobuf`、`numpy`
- `amct_pytorch`（本仓）及 `*_pb2.py`（由 proto 构建流程/protoc 生成）

## 快速开始

```bash
# 在仓库根目录执行
python3 examples/per_group_quant/run_per_group_quant.py \
    --schemes a8w8,a8w4,a16w4 \
    --out-dir ./per_group_quant_out
```

运行后每个 scheme 产出：

```
<out-dir>/<scheme>_deploy_model.onnx       # 部署模型（INT8/INT4 权重，供 ATC 转 OM）
<out-dir>/<scheme>_fake_quant_model.onnx   # fakequant 模型（在 ONNX Runtime 上评估精度）
<out-dir>/<scheme>_record.txt              # 量化 record（scale/offset + group_size）
```

## 配置文件说明

配置为 protobuf 文本（`.pbtxt`），关键字段：

| 字段 | 说明 |
|------|------|
| `arq_quantize.quant_bits` | 权重位宽：`8`（W8）或 `4`（W4） |
| `arq_quantize.quant_strategy` | 量化粒度：`PER_TENSOR` / `PER_CHANNEL` / `PER_GROUP` |
| `arq_quantize.group_size` | per-group 分组大小；**不小于 64 且为 64 的整数倍** |
| `ifmr_quantize` | 激活量化算法（A8W8/A8W4 使用；A16W4 不需要） |
| `weight_compress_only` | A16W4 仅权重量化开关（激活保持 float） |

`configs/` 下三种示例：

```text
# A8W8：激活 int8 + 权重 int8 per-group
common_config {
  ifmr_quantize { dst_type: INT8 }
  arq_quantize { quant_bits: 8  quant_strategy: PER_GROUP  group_size: 64 }
}
```

```text
# A8W4：激活 int8 + 权重 int4 per-group
common_config {
  ifmr_quantize { dst_type: INT8 }
  arq_quantize { quant_bits: 4  quant_strategy: PER_GROUP  group_size: 64 }
}
```

```text
# A16W4：仅权重 int4 per-group，激活 float
common_config {
  weight_compress_only: true
  arq_quantize { quant_bits: 4  quant_strategy: PER_GROUP  group_size: 64 }
}
```

## 部署图形态

- **A8W8 / A8W4**：`AscendQuant -> MatMul/Gemm -> AscendDequant`
  - per-group A8W8/A8W4 的 `Gemm` 会拆为 `MatMul + Add`，bias 在反量化后以 float 相加；
  - `AscendDequant` 输入 1 为 float32 `[S,N]` deq_scale（`S = ceil(K / group_size)`）；
  - 权重：W8 为 `INT8 [K,N]`，W4 为 `INT4 [K,N]`（沿 N 轴 nibble 打包）。
- **A16W4**：`AscendAntiQuantV2 -> MatMul/Gemm`（权重先反量化为 float，激活保持 float）。

## 说明与限制

- 仅支持 `torch.nn.Linear`（导出为 `Gemm` 或 `MatMul`+`Add`）。
- per-group 权重量化仅支持 **ARQ**（`arq_quantize`）；A16W4 强制 per-group。
- A16W4 的 **fakequant** 模型会把权重按 group 反量化回 float 并移除 `AscendAntiQuantV2`，因此可在普通 ONNX Runtime 评估；**deploy** 模型仍使用 `AscendAntiQuantV2`（需配套 per-group 算子库）。
- W4 deploy 要求 `[K,N]` 的 **N 为偶数**，否则该层不量化（保持浮点）。
- per-group 部署需要配套的昇腾算子库支持（per-group `AscendDequant`、`AscendAntiQuantV2`）；旧算子库加载 per-group 模型应明确失败。
- PyTorch 模块级 fakequant（`generate_fakequant_module`）支持 A8W8/A8W4 per-group；该接口非顶层公开 API，若需在精度自动校准/训练流程中使用，可从 `amct_pytorch.classic.graph_based.amct_pytorch.quantize_tool` 导入。
- 转换 OM 上板需 ATC 与目标板，本示例仅在 CPU 上生成模型。

# MoE 专家权重的切片与元素打包

映射一份逻辑投影时，先确定专家号和投影名对应哪个物理键、哪些行，再用源格式解释选出的字节。分别核对主权重和每个辅助张量，尤其是各自的 `selection`、物理 stem 配对方式和 scale 的共享范围。

## 标准 Packed Gated Expert（`ConfigSourceLayout`）

以 `Qwen3.5/3.6 MoE` 为代表的标准 BF16 打包门控 MoE 将同一层全部路由专家沿轴 0 堆叠为两张 3-D `BF16` 张量，属于**档 1 零代码复用**范围，由 [ConfigSourceLayout](../../../../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) 配合 [common/source_standard_bf16_packed_moe.json](../../../../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) 自动展开，无需新建模型 Layout。

### 物理键与连续分段切片

假设前缀为 `model.layers.0.mlp.experts`，配置中路由专家数为 `E`、专家中间维为 `I`、隐藏维为 `H`：

| 物理键 | 存储 dtype 和完整形状 | 逻辑投影名 | `selection` | 选中后的逻辑形状 |
| --- | --- | --- | --- | --- |
| `<prefix>.gate_up_proj` | `BF16 [E, 2*I, H]` | `<prefix>.{e}.gate_proj.weight` | `[e, 0:I, :]` | `[I, H]` |
| `<prefix>.gate_up_proj` | `BF16 [E, 2*I, H]` | `<prefix>.{e}.up_proj.weight` | `[e, I:, :]` | `[I, H]` |
| `<prefix>.down_proj` | `BF16 [E, H, I]` | `<prefix>.{e}.down_proj.weight` | `[e, :, :]` | `[H, I]` |

关键核对点：
1. **连续分段而非交错**：前半段 `0:I` 为 `gate_proj`，后半段 `I:` 为 `up_proj`，区别于 Inkling-2-Mini 的 `0::2` / `1::2` 交错行，也须防止轴序转置（如误为 `[E, H, 2*I]`）。
2. **配置字段优先级**：依次在顶层 `config` 与 `text_config` 中查找 `num_experts` / `n_routed_experts` / `num_local_experts`（必填正整数）以及 `moe_intermediate_size` / `intermediate_size`（可选正整数，存在时强校验维度匹配）。
3. **成对校验与 0 跳切片写出**：每个专家前缀必须同时具备 `gate_up_proj` 与 `down_proj`，且 `shape[1]` 为偶数；即使某专家未被 `quant_layers` 选中量化，也会走 `steps == ()` 0 跳 `WeightConversionJob` 切片改名写出独立 2-D `BF16`，原 3-D 物理键被消费、不会误入 `passthrough_map`。[单测示例](../../../../../tests/unit_test/common/models/llm/common/test_config_source_layout.py)

## `.weight_packed` 与 `.weight_scale` 低精度打包

采用 `compressed-tensors` 风格的原生低精度 checkpoint（如 `Kimi-K3 / K3.1` 路由专家）将打包后的 MXFP4 权重存为 `<module>.weight_packed`，并配对同物理 stem 的 `<module>.weight_scale`，而非 `<module>.weight` + `<module>.scale`。[现有 Kimi-K3 适配器参考](../../../../../amct_pytorch/common/models/llm/kimi/kimi_k3/kimi_k3.py)

以逻辑形状 `[R, C]`（要求 `C % 32 == 0`）的单专家投影为例：

| 角色 | 物理键 | 存储 dtype 和完整形状 | `selection` | 规范逻辑键 / 转换说明 |
| --- | --- | --- | --- | --- |
| 主权重 | `<module>.weight_packed` | `U8 [R, C // 2]` | `()` | `LogicalProjection.logical_name` 归一化为 **`<module>.weight`**，解包后逻辑形状 `[R, C]` |
| `block_scale` | `<module>.weight_scale` | `U8` 或 `F8_E8M0 [R, C // 32]` | `()` | 逻辑角色 `block_scale`，每行每 32 个逻辑列共享 1 个 `UE8M0` 指数码 |

关键核对点：
1. **物理 stem 配对**：主权重后缀为 `.weight_packed` 而非 `.weight`，配对辅助 scale 时必须剥离 `.weight_packed` 后再拼 `.weight_scale`（不能只按 `.removesuffix(".weight")`）。
2. **逻辑名归一化与消费**：产出 `LogicalProjection` 时 `logical_name` 统一改为 `<module>.weight` 以对齐 AMCT/vLLM 选层与输出契约；`build_logical_weight_map()` 会把原 `.weight_packed` 与 `.weight_scale` 一起计入已消费物理键，不残留旧后缀。
3. **低精度漏检覆盖**：[source_checkpoint.py](../../../../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py) 末尾的低精度漏检已同时检查 `.weight` 与 `.weight_packed` 后缀；若某 `.weight_packed` 未被 Layout 消费，会直接报 `"Low-precision tensor has no logical projection"`。
4. **0 跳与 1 跳验收**：目标为 `MXFP4` 时走 `steps == ()` 0 跳原码透传，验证输出 `<module>.weight` 与源 `.weight_packed` 逐字节相等（保留 `0x8` `-0.0` 符号位）且 `<module>.weight_scale` 与源 scale 逐字节相等（无 `0xff`）；目标为 `MXFP8` 时走 `("mxfp4_to_mxfp8",)` 1 跳精确扩位；未选中回退时走 `("to_bf16",)` 反解。

## DeepSeek V4.1 Flash

`expert_dtype="fp4"` 时，源规则将路由专家的 `w1`、`w2`、`w3` 识别为 MXFP4。每个专家的每个投影都有自己的二维主权重和配套的 `.scale`。以第 5 层专家 0 的 `w1` 为例，两个引用均整张读取。[源规则配置](../../../../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json)

| 角色 | 物理键 | 存储 dtype 和完整形状 | `selection` |
| --- | --- | --- | --- |
| 主权重 | `layers.5.ffn.experts.0.w1.weight` | `I8 [2304, 2560]` | `()` |
| `block_scale` | `layers.5.ffn.experts.0.w1.scale` | `F8_E8M0 [2304, 160]` | `()` |

一个存储字节包含两个 E2M1 码，低半字节对应偶数输入列，高半字节对应相邻奇数列。解包后的逻辑形状为 `[2304, 5120]`。每行每 32 个逻辑列共享一个 UE8M0 scale，所以每行有 `5120 / 32 = 160` 个 scale。可用原始字节分别解码奇偶列，并在 MXFP4 直转 MXFP8 时对照源 scale 的指数码。

## Inkling-2-Mini

`w13_weight` 由多个专家的 gate/up 投影共享。`w2_weight` 只堆叠各专家的 down 投影。读取时先选专家及对应行，再根据该层的源格式解释元素。[源规则配置](../../../../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json)

### 第 17 层的 NVFP4 gate/up

物理键前缀为 `model.llm.layers.17.mlp.experts.`。轴 0 堆叠 routed experts，轴 1 交错存储 gate/up。逻辑键中专家编号为 `e`。

| 物理键后缀 | 存储 dtype 和完整形状 | `gate_proj` 的选择 | `up_proj` 的选择 |
| --- | --- | --- | --- |
| `w13_weight` | `U8 [128, 2304, 1152]` | `[e, 0::2, :]` | `[e, 1::2, :]` |
| `w13_weight_scale` | `F8_E4M3 [128, 2304, 144]` | `[e, 0::2, :]` | `[e, 1::2, :]` |
| `w13_weight_amax` | `F32 [128]` | `[e]` | `[e]` |
| `w13_weight_outer_scale_denominator` | `F32 [1]` | 整张共享 | 整张共享 |

例如 `model.llm.layers.17.mlp.experts.1.up_proj.weight` 取专家 1 的奇数行。主权重切片后存储形状为 `[1152, 1152]`，每字节两个 E2M1 码，低半字节在先，逻辑形状为 `[1152, 2304]`。块宽 16 对应每行 144 个 scale。参考端用专家 1 自己的 amax 和共享 denominator 重建数值。

### 第 17 层的 NVFP4 down_proj

物理键沿用第 17 层前缀。`w2_weight` 的轴 0 为专家轴，选中专家 `e` 后保留全部输出行。表中形状按切片后的存储元素计数。

| 物理键后缀 | 存储 dtype 和完整形状 | `down_proj` 的选择 | 选中后的存储形状 |
| --- | --- | --- | --- |
| `w2_weight` | `U8 [128, 2304, 576]` | `[e, :, :]` | `[2304, 576]` |
| `w2_weight_scale` | `F8_E4M3 [128, 2304, 72]` | `[e, :, :]` | `[2304, 72]` |
| `w2_weight_amax` | `F32 [128]` | `[e]` | 标量 `()` |
| `w2_weight_outer_scale_denominator` | `F32 [1]` | 整张共享 `()` | `[1]` |

每行的 576 个字节按低、高半字节顺序解出 1152 个 E2M1 元素，单个 `down_proj` 的逻辑形状为 `[2304, 1152]`。每 16 个逻辑输入列共用一个块 scale，每行有 `1152 / 16 = 72` 个。外层缩放因子为该专家的 `w2_weight_amax[e]` 除以所有专家共享的 `w2_weight_outer_scale_denominator[0]`。

### 第 20 层的 MXFP8 gate/up 与 down_proj

物理键前缀为 `model.llm.layers.20.mlp.experts.`。主权重以 E4M3 每元素一字节存储，切片后的权重形状就是逻辑形状。配套的 `_scale` 以 U8 存储 UE8M0 指数码。主权重和块 scale 使用相同的专家索引及行切片。

| 物理键后缀 | 存储 dtype 和完整形状 | 单个投影的选择 | 选中后的形状 |
| --- | --- | --- | --- |
| `w13_weight` | `F8_E4M3 [128, 2304, 2304]` | gate `[e, 0::2, :]`，up `[e, 1::2, :]` | 各 `[1152, 2304]` |
| `w13_weight_scale` | `U8 [128, 2304, 72]` | gate `[e, 0::2, :]`，up `[e, 1::2, :]` | 各 `[1152, 72]` |
| `w2_weight` | `F8_E4M3 [128, 2304, 1152]` | down `[e, :, :]` | `[2304, 1152]` |
| `w2_weight_scale` | `U8 [128, 2304, 36]` | down `[e, :, :]` | `[2304, 36]` |

该快照的量化 sidecar 声明块形状为 `[32, 32]`，文件头显示每个物理输出行都有独立的 scale 行。Layout 按实际存储的 `[1, 32]` 网格校验，gate/up 每行有 `2304 / 32 = 72` 个 scale，down 每行有 `1152 / 32 = 36` 个。

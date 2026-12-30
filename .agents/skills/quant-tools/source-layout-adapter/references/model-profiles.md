# 已探测模型源结构档案（Model Profiles）

本文沉淀已勘探或已验收模型的源 checkpoint 关键结构指纹与里程碑状态，便于跨会话快速对照、减少重复扫描。

> **防漂移硬规则**：每张卡片仅对记录的**同一快照与配置**有效。更换模型代际、快照 revision，或 `config.json` / sidecar 任一字段发生变化时，卡片内容仅作差异对照参考，**禁止跳过 7 项源证据勘探与真实文件头核验**。通用跨模型 hard bug 与量化精度陷阱仍归档至 `.agents/docs/casebook/`。

## 档案模板

新增或更新模型记录时，复制以下结构（所有必填项不得省略；`决策档位` 仅取 `档 1` / `档 2` / `档 3`；`当前里程碑` 仅取 `仅勘探` / `L3 离线验证通过` / `L4 整模导出通过` / `下游推理加载通过`；`Layout` 填写 `config_source_layout.py` 中真实存在的类名 `ConfigSourceLayout`，或显式填 `待实现` / `无（触发档 3）`）：

```markdown
## <模型名>

- **快照与日期**：<目录名或 revision>（YYYY-MM-DD）
- **model_type**：`<顶层 model_type>`（如有嵌套补充 `text_config.model_type`）
- **决策档位**：`档 1` | `档 2` | `档 3`（简述依据）
- **Layout**：`<LayoutClassName>` | `待实现` | `无（触发档 3）`
- **当前里程碑**：`仅勘探` | `L3 离线验证通过` | `L4 整模导出通过` | `下游推理加载通过`（注明范围）
- **核心结构与下游契约**：键前缀；原生精度与 sidecar；MoE 物理排布与轴序；特殊/非 Linear 透传键；MTP/补充分片；下游逻辑命名与成组/配置清理约束。
- **失效与重探规则**：更换快照 revision、`config.json` 或 sidecar 变更时，须重新核对 SafeTensors 文件头。
```

## Qwen3.6-35B-A3B（标准 Packed Gated-MoE 代表）

- **快照与日期**：`Qwen3.6-35B-A3B` 26 片标准 BF16 快照（2026-12-24）
- **model_type**：标准多模态/文本配置（含正整数 `num_experts` / `moe_intermediate_size`，兼容 `text_config`）
- **决策档位**：`档 1`（标准 2-D BF16 + 标准 3-D 连续 Packed Gated Expert，零代码复用）
- **Layout**：`ConfigSourceLayout`（[common/source_standard_bf16_packed_moe.json](../../../../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json)）
- **当前里程碑**：`下游推理加载通过`（INT8 / MXFP8 共 52/52 分片对、157,602 张量跨版本逐片 A/B 零差异，`deployment_validation.json=passed`；Ascend950DT 下 `vllm-ascend` 拉起服务与全量 MATH-500 评测通过）
- **核心结构与下游契约**：路由专家为 `*.experts.gate_up_proj` `[E, 2*I, H]`（前半 `0:I` gate、后半 `I:` up）与 `*.experts.down_proj` `[E, H, I]`，展开为 `*.experts.{e}.{gate_proj,up_proj,down_proj}.weight`；未选中专家走 0 跳切片改名，1-D Norm / Bias / 3-D Conv / FP32 Router 原键透传；同系列 `Qwen3.5-35B-A3B` 复用同一 `common/source_standard_bf16_packed_moe.json`，纯 2-D Dense/独立专家模型（`Qwen3` / `Qwen3.5` / `Qwen3.6-27B` / `Hy3`）复用 `common/source_standard_bf16.json`。
- **失效与重探规则**：换代模型或改为原生低精度/转置轴序时，本卡不适用，必须重走 7 项勘探并核对真实文件头。

## HY V3（Hy3）

- **快照与日期**：`Hy3` 99 分片标准 BF16 快照（2026-12-24）
- **model_type**：`hy_v3`
- **决策档位**：`档 1`（全部 46,730 个 2-D `.weight` 均为 BF16，专家已按编号和 gate/up/down 独立存储，零代码复用）
- **Layout**：`ConfigSourceLayout`（[common/source_standard_bf16.json](../../../../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)）
- **当前里程碑**：`L4 整模导出通过`（INT8 / MXFP8 共 198 对分片、232,468 张量逐片 A/B 零差异，`deployment_validation.json=passed`）
- **核心结构与下游契约**：99 分片共 47,138 个物理键，包含 46,730 个 2-D BF16 `.weight`、328 个 1-D BF16 权重与 80 个 1-D F32 参数；主层前缀 `model.layers.{i}.`，专家独立存为 `mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`，不能误用打包专家规则；无源量化 sidecar 与辅助 scale。
- **失效与重探规则**：若后续快照改为 3-D 堆叠专家或原生低精度格式，须重新勘探文件头并切换规则。

## DeepSeek-V4-Flash

- **快照与日期**：`DeepSeek-V4-Flash-0731` 48 分片快照（2026-12-24）
- **model_type**：`deepseek_v4`
- **决策档位**：`档 2`（原生 `128×128` UE8M0 Block FP8 + MXFP4 路由专家 + 3 个 DSpark/MTP 物理块，独立 `.scale`）
- **Layout**：`ConfigSourceLayout`（[deepseek/deepseekv4/source_config.json](../../../../../amct_pytorch/configs/deploy/deepseek/deepseekv4/source_config.json)）
- **当前里程碑**：`L4 整模导出通过`（INT8 48/48 分片、107,849 张量跨版本逐片 A/B 零差异；HiFP8 已通过原生 NPU 48/48 分片、72,316 张量验收）
- **核心结构与下游契约**：主层前缀 `layers.{i}.`，MTP/DSpark 前缀 `mtp.{k}.`（3 个物理块均参与选层）；Attention/共享专家为 `128×128` UE8M0 Block FP8，路由专家为 MXFP4；部署入口要求 `--trust_remote_code`；保留 `DeepSeekTensorwiseDeployCommon` 的 `hifp8_groups` 与 `unselected_mxfp4_format` 下游策略钩子，导出由 `strip_source_quantization_config()` 统一清理 `quantization_config` 与 `expert_dtype`。
- **失效与重探规则**：不可与 `DeepSeek-V4.1`（`32×32` 网格）混用源规则；更换快照日期或修改 `compress_ratios` / `expert_dtype` 时须重新勘探。

## DeepSeek-V4.1-Flash

- **快照与日期**：`DeepSeek-V4.1-Flash-1017` 48 分片快照（2026-12-24）
- **model_type**：`deepseek_v41` / `deepseek_v4_1`
- **决策档位**：`档 2`（原生 `32×32` UE8M0 Block FP8 + MXFP4 专家 + Engram MXFP8，独立 `.scale`）
- **Layout**：`ConfigSourceLayout`（[deepseek/deepseek4_1/source_config.json](../../../../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json)）
- **当前里程碑**：`L4 整模导出通过`（INT8 / MXFP 混精 / 原生 NPU HiFP8 均已统一走 `ConfigSourceLayout` + Generic Conversion，三组共 144 分片对、330,886 张量逐片 A/B 零差异）
- **核心结构与下游契约**：主层前缀 `layers.{i}.`，MTP 前缀 `mtp.{k}.`；Attention/FFN 为 `32×32` `UE8M0` Block FP8（配 `.scale`，可走 `block_fp8_to_mxfp8`）；路由专家 `w1/w2/w3` 为独立 2-D `I8` 打包 `MXFP4`；第 47、48 片 `engram.embed.weight` 为 `1×32` `MXFP8`、`wkv.weight` 为 `32×32` Block FP8（导出反解 `to_bf16` 标 `FLOAT`）；`embed.weight` 通过 `exclude` 排除，`vision.patch_embed.proj.weight` 保留为 Linear；HiFP8 复用 `hifp8_groups` 与 `unselected_mxfp4_format` 下游策略。
- **失效与重探规则**：若更换 `DeepSeek-V4`（`128×128`）或新日期快照改写 `expert_dtype` / `quantization_config` / `engram` 层号与表大小，须重新核对文件头与索引。

## GLM-5.3-Flash

- **快照与日期**：`GLM-5.3-Flash` 62 分片快照（2026-12-22）
- **model_type**：`glm5_next`（配置在 `text_config` 内）
- **决策档位**：`档 2`（原生 `128×128` F32 Block FP8，配 `.weight_scale_inv`，混合线性/稀疏注意力）
- **Layout**：`ConfigSourceLayout`（[glm/glm5_3/source_config.json](../../../../../amct_pytorch/configs/deploy/glm/glm5_3/source_config.json)）
- **当前里程碑**：`L4 整模导出通过`（INT8 / MXFP8 / W4A8+W4A4 共 186 分片对、262,178 张量逐片 A/B 零差异，`deployment_validation.json=passed`）
- **核心结构与下游契约**：主层前缀 `model.language_model.layers.{i}.`，MTP 层号 `>= num_hidden_layers`；区分 `linear_attention` 与 `deepseek_sparse_attention`；37,338 对主权重与 F32 Scale 均同片，自动经 `to_bf16` 中转；`model.language_model.embed_tokens.weight` 通过 `exclude` 排除、`lm_head.weight` 保留；Deploy-Only 适配器 [GLM5_3](../../../../../amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py) 统一经 `--source_config` + `ConfigSourceLayout` 接入，源配置由 `strip_source_quantization_config()` 清理。
- **失效与重探规则**：若新快照改为 `UE8M0` scale、调整 `linear_attn_config` 字段或层前缀，须重新核对文件头。

## GLM-5.3

- **快照与日期**：`GLM-5.3` 官方 141 分片 FP8 快照（2026-12-15）
- **model_type**：`glm_moe_dsa`
- **决策档位**：`档 2`（原生 `128×128` F32 Block FP8，配 `.weight_scale_inv`）
- **Layout**：`ConfigSourceLayout`（[config_source_layout.py](../../../../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py)）
- **当前里程碑**：`L3 离线验证通过`（141 分片离线语义等价验收通过；当前 `glm5_3` 部署入口限定 `glm5_next`）
- **核心结构与下游契约**：主层前缀 `model.layers.{i}.`，MTP 层号 `>= num_hidden_layers`；`model.embed_tokens.weight` 与 `model.language_model.embed_tokens.weight` 排除，`lm_head.weight` 保留；校验 `modules_to_not_convert` 对应张量为浮点。
- **失效与重探规则**：切换至 `glm5_next` 或调整 `quantization_config` 时，须重新勘探。

## Inkling-2-Mini

- **快照与日期**：`Inkling-2-Mini` 快照含 `mtp.safetensors`（2026-12-24）
- **model_type**：`inkling2` / `inkling2_loop` / `inkling2_text` / `inkling2_loop_text`
- **决策档位**：`档 2`（3-D 专家轴 + 交错行切片 + NVFP4/MXFP8 + `hf_quant_config.json` sidecar + 补充分片）
- **Layout**：`ConfigSourceLayout`（[inkling/inkling2_mini/source_config.json](../../../../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json)）
- **当前里程碑**：`L4 整模导出通过`（MXFP4+MXFP8 19,500 张量与整模 BF16 反量化 10,284 张量均通过跨版本逐片 A/B 零差异，`deployment_validation.json=passed`）
- **核心结构与下游契约**：`w13_weight` 按 `[e, 0::2, :]` / `[e, 1::2, :]` 交错切出 `gate_proj`/`up_proj`，`w2_weight` 按 `[e, :, :]` 切出 `down_proj`（详见 [Inkling-2-Mini](moe-packing.md#inkling-2-mini)）；部署规则覆盖 20 层 NVFP4 + 4 层 MXFP8 路由专家，主索引外的 `mtp.safetensors` 不导出；MXFP8 sidecar 声明 `[32, 32]` 但物理按 `[1, 32]` 存储；保留 `requantize_formats = (MXFP8,)` 与整模 BF16 反量化模式（`prepare_configured_bf16_plan` / `validate_bf16_export`）。
- **失效与重探规则**：若新快照修改 `hf_quant_config.json` 参数组字段、交错顺序或调整 `mtp.safetensors` 导出策略，须重新核对文件头与 sidecar。

## Kimi-K3

- **快照与日期**：`Kimi-K3` 官方文件头与合成跨片验证（2026-12-24）
- **model_type**：`kimi_k3`
- **决策档位**：`档 2`（`compressed-tensors` 原生 MXFP4 路由专家 `.weight_packed` + `.weight_scale`）
- **Layout**：`ConfigSourceLayout`（[kimi/kimi_k3/source_config.json](../../../../../amct_pytorch/configs/deploy/kimi/kimi_k3/source_config.json)）
- **当前里程碑**：`L3 离线验证通过`（官方源规则已迁入 `amct_pytorch/configs/deploy/kimi/kimi_k3/` 并通过合成跨片/整模单测，待实模快照整模对比复核）
- **核心结构与下游契约**：主层前缀 `language_model.model.layers.{i}.`；第 1–92 层路由专家 `w1/w2/w3` 为 `U8` `.weight_packed` + `.weight_scale`，规则通过 `{module}.weight` 归一化逻辑名并绑定 `block_scale: {module}.weight_scale`；选中 MXFP4 专家走 0 跳原码透传，选中 BF16 线性层转 MXFP8（W8A8），统一清理顶层与 `text_config` 中的 `quantization_config`。
- **失效与重探规则**：拿到真实模型权重快照后须执行整模导出与逐片/下游推理复核；若层数或 `o_proj` 选层范围变化，须核对 `KimiK3` 适配器约束。

# 全新模型接入与 Deploy-Only 衔接指南

面向仓内尚无 `Model-Adapter` 的全新模型（例如未来接入的新架构 MoE），`source-layout-adapter` 承担第一道源结构勘探、Layout 决策与离线验收，并在需要直接打通 `deploy --granularity tensor` 时衔接最小 Deploy-Only 注册入口。

## 零先验假设的 7 项源证据勘探清单

即便新模型与仓内已有系列同名（如跨代升级的新版本 MoE），也**禁止默认沿用前代假设**。在编写任何代码前，必须从 `config.json`、`model.safetensors.index.json`、真实 SafeTensors 分片文件头及官方 `modeling` / 下游推理加载代码中逐项核实并留痕：

1. **配置与 `model_type` 嵌套层级**：确认是纯文本顶层 `model_type`，还是多模态/VL 嵌套结构（如顶层 `glm5_next`、内层 `text_config.model_type="glm5_next_text"`），避免漏判或误拒嵌套配置。
2. **键名前缀**：确认实际权重前缀（`model.layers.` / `model.language_model.layers.` / `language_model.model.layers.` 等），核对索引键与模型加载代码是否一致。
3. **原生精度与 sidecar**：确认源权重为纯 `BF16`，还是原生 `Block FP8` / `MXFP4` / `NVFP4` / `compressed-tensors`（`.weight_packed` + `.weight_scale`）；检查是否存在 `hf_quant_config.json` 或 `config.json:quantization_config`。
4. **MoE 物理排布与轴序**：确认专家是独立 2-D 键、连续 3-D 堆叠（区分 `[E, 2*I, H]` 与转置 `[E, H, 2*I]`）还是交错行（`0::2` / `1::2`）；核实 `gate` 与 `up` 的先后顺序。
5. **混合层与特殊模块**：逐层核查是否包含线性注意力（如 3-D `conv1d` 权重）、MLA、DSA Indexer、共享专家（`shared_expert` vs `shared_experts`）、FP32 Router `gate.weight`、Engram 表等。
6. **非 Linear 易混张量**：逐一确认 `embed_tokens`、`lm_head`（含 `tie_word_embeddings`）、1-D Norm、Bias、Vision Tower / Projector，明确哪些应进 `passthrough_map` 或 `non_linear_weight_keys()`。
7. **MTP 与补充分片**：确认 MTP 层是编号紧跟主层之后写入主索引，还是存放在 `mtp.safetensors` 等独立补充分片中（若是补充分片，核对 `supplemental_shards` 声明与当前主路径透传边界）。

## 独立真值防自证约束

仓内没有旧 Adapter 对照时，最危险的错误是用待测 Layout 生成预期映射去“自证正确”（例如 `gate`/`up` 切反或轴序转置时，形状校验仍可能通过，但推理精度完全失效）。必须遵守：

- 预期逻辑键全集与代表投影 `mapping` 必须独立来自官方 `modeling_*.py` 或下游推理加载代码 + 原始 SafeTensors 文件头。
- 对任何堆叠/融合 MoE 权重，至少抽测两个相邻专家（如 `expert 0` vs `expert 1`）以及同一专家的相邻分段（`gate_proj` vs `up_proj`），确认源值互不相同并逐元素核对；条件允许时补一组单层前向矩阵乘参考核对。

## 下游推理加载器契约前置核对

在确定 `LogicalProjection.logical_name` 与后续选层规则前，必须先核对下游推理框架（vLLM / vLLM-Ascend）加载契约并写入勘探结论：

| 核对项 | 需确认的具体问题 | 后续消费者 |
| --- | --- | --- |
| **逻辑命名** | MoE 展开后下游识别 `experts.{e}.gate_proj` 还是 `experts.{e}.w1`？前缀需不需要保留或剥离？ | `LogicalProjection.logical_name` |
| **融合与成组约束** | 下游哪些投影合并加载（如 QKV、`gate+up`、同层全部 routed experts）？是否要求同组同位宽/同 `QuantSpec`？ | `validate_deploy_selection()` / `validate_deploy_quant_specs()` |
| **源配置清理** | 源 `config.json` 中哪些原生量化字段（如 `quantization_config`、`expert_dtype`）及 sidecar 必须在导出后移除或改写？ | `strip_source_quantization_config()` |

## Deploy-Only 轻量 `Model-Adapter` 最小接入模板

当新模型只需打通 `deploy --granularity tensor`（暂不需要 PTQ）时，**无需先走 `model-adapter` 编写完整 `BaseModel` 与前向 wrapper**；可直接参照仓内两类标杆实现约 150~250 行的 Deploy-Only 轻量注册类：

- **档 2 特化低精度标杆**：[GLM5_3](../../../../../amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py)、[KimiK3](../../../../../amct_pytorch/common/models/llm/kimi/kimi_k3/kimi_k3.py) 与 [DeepseekV41](../../../../../amct_pytorch/common/models/llm/deepseek/deepseek_v4_1/deepseekv4_1.py)（复用 `ConfigSourceLayout` 配合各自 `source_config.json`；档 1 标准模型可直接复用 `common/source_standard_bf16.json` 或 `common/source_standard_bf16_packed_moe.json`）。

1. **注册入口**：使用 `@MODEL_REGISTRY.register(name="<model_name>", task="llm", ...)`（不继承 `BaseModel`），在 `__init__` 中只读取 `config.json` 与分片文件列表，不加载权重。
2. **统一通用通路**：
   - 所有 tensorwise deploy 统一必传 `--source_config`，经 `ConfigSourceLayout.from_json(path)` 解析并进入 Generic Conversion；
   - 档 1 标准模型直接复用 `common/source_standard_bf16.json` 或 `common/source_standard_bf16_packed_moe.json`；档 2 按[配置指南](../../../../../examples/weight_conversion/source_config_guide.md)生成静态 `source_config.json`，无需新增模型专属 Python Layout 类。
3. **最小模型钩子清单**：
   - `validate_deploy_args(args)`：限定 `granularity == "tensor"`、拒绝 PTQ 参数；
   - `get_deploy_capabilities()`：按平台（`A3` / `ascend950`）返回允许的 `quant_dtype` 集合；
   - `get_deploy_candidates(self, module_names)`：限定允许量化的逻辑模块候选集；
   - `validate_deploy_selection(self, selected)`：强校验融合投影与专家组的成组完整性；
   - `validate_deploy_quant_specs(self, module_schemes)`：按需校验同组/同层 `QuantSpec` 一致性。
   - 源配置清理由公共 `strip_source_quantization_config()` 统一清理 `quantization_config` 与 `expert_dtype`，无需模型级自定义配置刷新钩子。
4. **配套产物与增量演进**：补充 `amct_pytorch/configs/deploy/` 部署 JSON 样例与对应 UT；后续若需要支持 blockwise/PTQ，再由 `model-adapter` 在同一模型目录下增量补齐前向 wrapper，两阶段平滑衔接。

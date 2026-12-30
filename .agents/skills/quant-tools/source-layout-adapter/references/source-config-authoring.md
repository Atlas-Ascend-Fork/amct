# `source_config.json` 编写、模板复用与避坑清单（Agent 实操索引）

> **单一信源说明**：`ConfigSourceLayout` 解析架构、完整 v1 Schema 字段表、7 份官方模板速查、10 条高频易错问题以及已验证可用模型矩阵均统一维护于公开主文档 **[`examples/weight_conversion/source_config_guide.md`](../../../../../examples/weight_conversion/source_config_guide.md)**。本页仅保留 Agent 在勘探与编写阶段的高频决策锚点，避免两处重复维护产生漂移。

## 主文档直达锚点

- **解析架构与三层透传守卫**：[`ConfigSourceLayout` 解析架构与校验机制](../../../../../examples/weight_conversion/source_config_guide.md#一configsourcelayout-解析架构与校验机制)
- **完整 v1 字段语义、format 契约与模板变量**：[`source_config.json` 完整协议规范（v1 Schema）](../../../../../examples/weight_conversion/source_config_guide.md#二source_configjson-完整协议规范v1-schema)
- **7 份官方模板复用决策表**：[官方模板复用与新模型编写方法](../../../../../examples/weight_conversion/source_config_guide.md#三官方模板复用与新模型编写方法)
- **10 条高频易错问题排查**：[高频易错问题排查](../../../../../examples/weight_conversion/source_config_guide.md#33-高频易错问题排查)
- **已验证可用模型与配套配置矩阵**：[已验证可用模型与配套 `source_config.json` 矩阵](../../../../../examples/weight_conversion/source_config_guide.md#已验证可用模型与配套-source_configjson-矩阵)

---

## Agent 生成与审查快速核对表

完成 [7 项源证据勘探清单](new-model-onboarding.md#零先验假设的-7-项源证据勘探清单) 与 [已探测模型源结构档案](model-profiles.md) 对照后，按以下顺序执行：

1. **先判复用（档 1）**：
   - 全量 2-D `.weight` 为 `BF16`（含独立 2-D 专家如 `Hy3`）→ 直接复用 [`common/source_standard_bf16.json`](../../../../../amct_pytorch/configs/deploy/common/source_standard_bf16.json)。
   - 标准 BF16 + 3-D 连续堆叠 `*.mlp.experts.gate_up_proj`（前半 gate / 后半 up）+ `down_proj` → 直接复用 [`common/source_standard_bf16_packed_moe.json`](../../../../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json)。
2. **再选相近模板改造（档 2）**：
   - 按原生格式与命名特征从官方目录挑选模板（`glm/glm5_3` 浮点 Block FP8 / `deepseek/deepseekv4` `128×128` UE8M0+MXFP4 / `deepseek/deepseek4_1` `32×32` UE8M0+MXFP4+`MXFP8` Engram / `inkling/inkling2_mini` 交错行 NVFP4+MXFP8+补充分片 / `kimi/kimi_k3` `.weight_packed`），先放测试目录验收。
3. **重点防错自查（4 条高危红线）**：
   - 严禁猜 `contiguous` vs `interleaved` 及 `gate/up` 顺序：必须核对同版本官方 `modeling` / 下游加载代码并抽测相邻专家与分段数值。
   - 严禁轻信 sidecar 块尺寸：始终以真实 SafeTensors 文件头 `scale` dtype 与 shape 反推 `block_shape` 与 `scale_encoding`。
   - 堆叠权重 `aux.block_scale` 必须显式 `"select": "same"`、`amax` 必须 `"select": "expert"`；`.weight_packed` 用 `{module}` 而非 `{key}`。
   - 凡属 MTP / DSpark 投影统一标 `mtp` / `mtp.*` / `dspark.*` 角色；`exclude` 仅放精确非 Linear 高精度键，不可屏蔽低精度或孤儿辅助键。
4. **验收后再迁正式目录**：
   - 经 `inspect_source_checkpoint(root, layout_adapter=ConfigSourceLayout.from_json(path))` 全扫描零诊断、独立预期映射集合差为零、缺层/错位反例及逐片/整模 A/B 验收通过后，再迁入 `amct_pytorch/configs/deploy/<family>/<model>/source_config.json` 并登记 `tests/unit_test/test_packaging.py`。

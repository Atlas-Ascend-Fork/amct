# 新模型接入

本文说明如何将尚未支持的 LLM 模型接入 AMCT。目标是让模型进入评估、校准数据提取和 PTQ 主流程，同时保持 workflow、solver 和通用量化模块的职责边界。

模型适配代码主要位于：

```text
amct_pytorch/common/models/llm/
```

本文路径均相对 AMCT 源码根目录。开始前建议阅读 [适配器架构](01_overview.md)、[模型适配 skill](../../../../.agents/skills/quant-tools/model-adapter/SKILL.md) 和 [验证清单](../../../../.agents/skills/quant-tools/model-adapter/references/validation-checklist.md)。

## 1. 接入前准备

新模型接入从填写适配请求开始，不要只提供一个模型名称就直接修改代码。请先填写 [模型适配输入模板](../../../../.agents/skills/quant-tools/references/skill-input-template.md)，至少提供模型权重路径、期望的 `model_name` 和可用运行环境。模板中的模型结构、特殊结构和目标范围如果暂时未知，可以明确填写“未知”，由结构分析阶段确认。

推荐使用以下格式提交需求：

```text
按 amct 模型适配，帮我接入 <模型名>。

已知：
- 权重路径：
- 期望的 model_name：
- 远程环境：
- 模型结构：dense / MoE / 其他 / 未知
- 特殊结构：无 / MLA / linear attention / 其他 / 未知
- 目标：先打通 BF16 / 完成 model-adapter / 完成第一轮量化 / 一直到 deploy
- 是否允许复用已有结果：是 / 否
- 备注：
```

模板中的“目标”决定本次工作做到哪一阶段；仅要求接入模型时，不应默认扩展到完整量化或部署交付。允许复用已有结果时，先核对代码版本、模型版本和评测口径，只有结论仍然适用才复用。

提交模板后，再收集和记录以下结构信息：

| 项目 | 需要确认的内容 |
|---|---|
| 模型来源 | 仓库、revision、配置、tokenizer 和权重格式 |
| 运行方式 | Transformers 原生类、动态模块或特殊加载参数 |
| 模型类型 | Dense、MoE、混合 Attention 或其他结构 |
| block 结构 | block class、层数、输入输出和返回值 |
| Attention | class、投影层、位置编码、mask、cache 和额外 kwargs |
| MLP/MoE | MLP、router、experts、shared expert 和输出聚合 |
| checkpoint | 权重命名、shape、分片索引、共享权重和专家布局 |
| 目标范围 | `attn-linear`、`mlp`、`moe` 或其他目标 |
| 验证条件 | Python、PyTorch、TorchNPU、CANN、设备、数据和磁盘 |

结构或权重布局尚未明确时，不要直接修改适配器。先用配置、模型类和少量权重完成结构确认。

## 2. 分析模型结构

至少回答：

1. block class 是什么，如何按 `layer_idx` 取得单层？
2. Attention 和 MLP 的 class 是什么？
3. 模型是 Dense 还是 MoE？
4. MoE 的 experts 是独立模块还是 packed tensor？
5. 是否存在 shared expert、混合 Attention 或 token ID 路由？
6. 哪些子结构应成为 `PtqUnit`？
7. 哪些量化参数需要保存和回载？
8. 部署导出时哪些权重需要特殊映射？

可以先对一个 block 做只读检查：

```python
import torch

model = ...  # 按目标模型的实际加载方式构建
block = model.model.layers[0]  # 仅为示例，实际路径以模型结构为准

print(type(block))
print(type(block.self_attn))
print(type(block.mlp))
for name, module in block.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(name, tuple(module.weight.shape))
```

属性路径只是示例，应以实际模型对象、`named_modules()`、配置和 checkpoint 索引为准。

### 2.1 查找可复用适配器

先检查：

```text
amct_pytorch/common/models/llm/__init__.py
amct_pytorch/common/models/llm/common/base.py
amct_pytorch/common/models/llm/common/ptq_units.py
amct_pytorch/common/models/llm/common/quant_apply.py
amct_pytorch/common/models/llm/<family>/
```

比较 `build_quant_block()`、`iter_ptq_units()`、输入准备、Attention/MLP/MoE wrapper、PTQ 参数保存回载和 deploy binding。结构、unit 边界和导出语义一致时优先复用；只有真实不同才新增 wrapper。

## 3. 确定改动范围

新模型默认修改：

```text
amct_pytorch/common/models/llm/<family>/<model>/
```

注册入口通常是：

```text
amct_pytorch/common/models/llm/__init__.py
```

只有公共抽象确实不足时才扩大范围：

| 位置 | 允许修改的情况 |
|---|---|
| `amct_pytorch/common/models/llm/common/` | 多个模型需要同一种公共能力 |
| `amct_pytorch/quantization/modules/` | 通用量化模块无法表达真实量化路径 |
| `amct_pytorch/workflows/` | workflow 与模型结构的公共交接确实不兼容 |
| `amct_pytorch/common/optimization/` | 现有优化范式无法支持该模型 |

模型名称、权重名称、mask、专家路由和专属 kwargs 不应放进 workflow、solver 或通用量化模块。扩大范围时要记录原因和验证证据。

## 4. 按顺序实现适配器

推荐顺序：

```text
结构检查 → 单层 block loader → quant block builder
→ PtqUnit enumerator → 一条 wrapper 前向路径
→ PTQ 参数保存与回载 → 完整目标和多层验证
```

复杂模型优先接通 MLP，再接 Attention，最后处理 MoE、packed experts 或混合 Attention。

### 4.1 注册和加载

选择稳定的 `model_name` 并注册到模型注册表，名称必须与 CLI 的 `--model_name` 完全一致。

适配器需要处理：

- 配置、tokenizer、checkpoint 分片和权重索引；
- 按层读取 block；
- 权重名称和 shape 映射；
- tied embedding 或缺少独立 `lm_head` 的情况；
- 动态模块、额外依赖和必要的加载参数。

优先实现按层加载一个 block。加载后检查 block 类型、主要子模块、参数 shape 和至少一个实际权重值。

### 4.2 构建 quant block

实现 `build_quant_block(layer_idx)` 或适配器对应接口，返回包含量化模块的 block：

1. 加载原始 block 权重；
2. 只对选中的目标注入量化模块；
3. 保留未量化模块的原始计算；
4. 保持输入、输出、dtype 和返回结构；
5. 保持 Attention 的位置编码和 mask 语义；
6. 暴露 PTQ 可优化参数及保存接口。

优先复用 `QuantLinear`、`QuantGatedMLP`、`apply_quant_to_attn()`、`apply_quant_to_moe_mlp()` 和 `PtqUnit`。

### 4.3 划分 PtqUnit

实现 `iter_ptq_units(layer_idx, block)`，枚举当前 block 中真正需要 PTQ 的单元。每个 unit 至少明确：

- `kind` 或目标类型；
- 输入文件和输入类型；
- 浮点参考输出（GT）的生成方式；
- 待优化模块和参数；
- 参数保存名称和回载路径；
- 额外 kwargs。

约定必须在以下链路中一致：

```text
前向捕获 → 校准文件名 → unit 输入加载 → block forward kwargs
→ solver 参数收集 → PTQ 参数保存 → PTQ 参数回载
```

CLI 目标名、输入文件名和参数文件名可能不同，不能只修改 adapter 中的字符串。

### 4.4 实现模型专属 wrapper

公共 wrapper 无法表达结构时才新增模型专属 wrapper。新增前比较同系列实现的初始化、状态和 `forward`；一致时共用一份实现。

Attention wrapper 只实现当前验证路径需要的逻辑。仅验证 blockwise PPL、PTQ 和 deploy 时，不必预先实现完整 generate、decode 和 KV cache 分支；当前路径不使用的 `past_key_values` 或 kwargs 不要保留复杂分支。必须保留位置编码、因果关系和 Attention 语义。需要生成式推理时，再单独实现和验证 cache、decode 路径。

MLP 或 MoE wrapper 需要确认门控、router、专家选择、shared expert 和输出聚合顺序。packed experts 要确认 checkpoint 与运行时模块的重组过程。

## 5. 验证新适配器

模型适配阶段的 WikiText PPL 默认采用 `seq_len=4096`。验证按浮点先行、逐步扩大的顺序执行。

### 5.1 代码和结构检查

```bash
python3 -m compileall amct_pytorch/common/models/llm/<family>/<model>
python3 -m pip check
```

确认：

- `model_name` 可从注册表找到；
- 配置、tokenizer 和权重分片完整；
- 一个 block 可以加载；
- 一个 quant block 可以构建；
- 至少一个 `PtqUnit` 可以枚举；
- unit 的 `kind`、输入文件和保存名称一致。

### 5.2 BF16 baseline

先运行原始模型 BF16 路径并记录 PPL，再以相同模型、数据、tokenizer、序列长度和环境测量适配路径。无法运行时记录明确阻塞原因，不能用 import 成功代替 baseline。

### 5.3 浮点等价

对同一层、同一输入分别执行原始 float block、quant block 和关闭量化后的 quant block。记录输入 shape/dtype、Attention 的 position/mask/kwargs、输出误差和容差依据。

关闭量化后不等价时，先检查权重加载、投影替换、位置编码、mask、残差、返回值和 dtype，不要继续大规模 PTQ。

### 5.4 最小 PTQ smoke

只选择一个 block 和一个 PTQ unit：

1. 加载离线输入；
2. 生成浮点 GT；
3. 构建优化参数并执行少量 epoch；
4. 检查 loss、梯度和参数更新；
5. 保存 PTQ 参数；
6. 回载参数并再次执行 forward。

如果 loss 持续为零、出现 NaN、梯度为空或参数不更新，立即检查 `iter_ptq_units()`、输入 kwargs、wrapper 参数、optimizer 和 GT。最小 smoke 只证明 adapter 与 PTQ 参数链路接通，不代表量化方案达标。

### 5.5 扩大到完整流程

```text
一层一个 unit → 一层全部目标 → 多层 PTQ
→ 量化 PPL → 支持的部署导出和加载验证
```

每次扩大范围使用独立输出目录，并保留命令、源码版本、配置、日志和产物清单。PTQ 或量化评估成功不能代替部署验证。

## 6. 文档、注册表和支持矩阵

接入完成后，根据实际变更更新：

- 模型注册表和注册名称；
- [模型支持矩阵](03_support_matrix.md)；
- 模型系列说明；
- 量化目标和配置说明；
- 示例命令；
- 测试和验证记录；
- 部署限制。

接入完成后，在模型支持矩阵中更新 `Registered` 和 `Implemented` 状态，并在能力明细中记录 BF16、校准数据提取、PTQ、量化评估、部署导出和生成推理的验证证据。存在适配器目录或注册入口，只能证明部分接入完成。形成可复用结构经验时，再按项目规则更新 casebook；结束时明确是否需要更新 repo-map 和 Agent Docs。

## 7. 常见问题

| 现象 | 优先检查 |
|---|---|
| `model_name` 找不到 | 注册入口、导入路径、名称拼写和当前源码 |
| block 无法加载 | 配置、权重索引、名称、shape、分片、dtype |
| quant block 输出不一致 | wrapper、投影替换、位置编码、mask、残差、返回结构和 dtype |
| 找不到校准输入 | `PtqUnit` 类型、文件名、目标目录和输入保存逻辑 |
| PTQ loss 为 0 或 NaN | 输入、GT、可训练参数、梯度、unit 边界 |
| PTQ 参数不能回载 | 保存名称、参数结构、导出接口和加载入口 |
| MoE 专家结果异常 | 专家顺序、packed/展开布局、router、shared expert 和聚合 |
| 部署导出失败 | 粒度、量化配置、deploy binding、索引和目标框架 |
| 只在生成路径失败 | cache、decode 或额外 kwargs 是否未被当前路径验证 |

## 8. 接入完成记录

| 项目 | 内容 |
|---|---|
| 模型结构 | Dense/MoE、block、Attention、MLP/router/experts |
| 适配器 | `model_name`、源码路径、注册位置 |
| 复用内容 | `BaseModel`、`PtqUnit`、公共 wrapper 和 helper |
| 改动范围 | 修改文件及扩大范围的理由 |
| 验证证据 | BF16、浮点等价、最小 PTQ、参数回载和部署状态 |
| 运行口径 | 模型版本、数据、`seq_len`、设备和软件版本 |
| 未完成项 | 生成、cache、MoE、部署或其他未验证路径 |
| 文档同步 | 支持矩阵、casebook、repo-map 和 Agent Docs 是否更新 |

完成标准：至少一层 quant block 能构建，至少一个 `PtqUnit` 能枚举，BF16 baseline 已获取或明确记录阻塞，关闭量化后的浮点等价通过，至少一个 unit 的 PTQ 参数能够保存并回载，且所有未验证路径已明确记录。

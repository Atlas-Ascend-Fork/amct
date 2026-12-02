# 模型适配器架构

模型适配器负责将模型的网络结构、权重布局和前向输入接入 AMCT 的评估、校准数据提取与 PTQ 流程。新增模型时，主要工作是明确各层如何加载、哪些模块参与量化、如何划分优化单元，以及优化参数如何保存和回载。

本文面向接入新模型或维护已有适配器的开发者。具体接入步骤见 [新模型接入](02_new_model.md)，各模型的能力状态见 [模型支持矩阵](03_support_matrix.md)，运行命令示例见 [Quick Start](../01_getting_started/02_quick_start.md)。本文中的代码路径均相对 AMCT 源码根目录。

## 1. 适配器的职责

不同模型的 Transformer block、Attention、MLP 和专家权重布局可能不同。适配器将这些差异转换为公共工作流可以使用的接口，使工作流能够按层处理模型，而不必了解具体模型的内部结构。

| 职责 | 需要解决的问题 |
|---|---|
| 模型注册 | 将 `model_name` 与适配器类关联，使工作流能够找到对应实现 |
| 模型与权重加载 | 根据配置构建模型结构，定位 checkpoint 中的权重，处理名称、形状和共享权重关系 |
| block 定位与前向 | 按层索引取得 Transformer block，准备输入及位置编码、mask 等必要参数 |
| quant block 构建 | 为选中的量化目标注入量化模块，保持其余计算和 block 输入输出约定 |
| PTQ unit 划分 | 定义每次优化的模块边界，关联该单元所需的输入和参数保存标识 |
| PTQ 参数交接 | 配合公共保存与加载机制，使优化结果能被后续量化评估正确使用 |
| 部署权重导出 | 在支持部署的路径中，提供量化模块与导出权重之间的映射及模型专属处理 |

适配器主要位于 `amct_pytorch/common/models/llm/`。其中模型系列目录保存专属实现，`common/` 保存多个模型可以复用的逻辑。

模型已注册只说明入口可被找到。是否支持某个量化目标、PTQ、生成推理或部署导出，还需要分别确认实现和验证结果。

## 2. 核心对象与公共流程

### 2.1 Transformer block、quant block 与 PTQ unit

这三个对象分别对应网络层、带量化能力的网络层和一次优化的边界。

| 对象 | 含义 | 典型用途 |
|---|---|---|
| Transformer block | 原始模型中的一层，通常包含 Attention、MLP 或 MoE、Norm 和残差连接 | 按层加载权重、执行原始前向 |
| quant block | 为目标模块接入量化能力后的 block | 执行量化前向，并提供可优化的子模块 |
| `PtqUnit` | 从 quant block 中划分出的一个优化单元 | 关联待优化模块、输入类型和参数保存名称 |

一个 block 可以划分为多个 PTQ unit。例如，对 Dense 模型分别优化 Attention 和 MLP 时，两个单元读取各自的校准输入，并分别保存优化参数。PTQ unit 不必与单个 Linear 一一对应，应按实际前向依赖和优化目标确定边界。

下面的结构示意展示了一个 Transformer block 如何按量化目标拆分为独立的 PTQ unit：

```mermaid
flowchart TD
    B[Transformer Block] --> A[Attention]
    B --> M[MoE / MLP]

    A --> UA[PTQ Unit 1<br/>Attention]
    M --> UM[PTQ Unit 2<br/>MoE / MLP]
```

PTQ unit 也是量化参数学习的优化范围。solver 以该 unit 的校准输入分别得到浮点前向输出和量化前向输出，把浮点输出作为 golden，学习该 unit 内量化算法对应的参数，使量化输出与浮点输出之间的重建误差最小。unit 的边界决定了参与学习的模块、输入和参数范围，因此划分错误会同时影响优化结果、参数保存和后续回载。

quant block 中的量化功能关闭后，应保持原始浮点计算语义。若此时输出已经偏离原始模块，应先检查权重加载、前向实现和输入参数，不能把偏差归因于量化误差。

### 2.2 主要复用接口

| 对象或接口 | 位置 | 作用 |
|---|---|---|
| 模型注册入口 | `amct_pytorch/common/models/llm/__init__.py` | 接入模型适配器的注册链 |
| `BaseModel` | `amct_pytorch/common/models/llm/common/base.py` | 提供公共模型处理逻辑和 block、unit、参数交接接口 |
| `build_quant_block()` | 模型适配器及公共基类 | 根据目标层和量化配置构建 quant block |
| `iter_ptq_units()` | 模型适配器及公共基类 | 枚举目标层中需要优化的单元 |
| `PtqUnit` | `amct_pytorch/common/models/llm/common/ptq_units.py` | 描述优化单元及其数据、保存约定 |
| `QuantLinear` | `amct_pytorch/quantization/modules/quant_linear.py` | 为 Linear 提供通用量化能力 |
| `QuantGatedMLP` 与量化注入 helper | `amct_pytorch/common/models/llm/common/quant_apply.py` | 复用门控 MLP 包装及量化模块注入逻辑 |

模型专属 wrapper 负责表达 Attention、MLP 或 MoE 的实际计算结构，并复用公共量化模块。新增 wrapper 前，应先比较同系列已有实现；初始化、状态和前向行为一致时，优先共用实现。

### 2.3 从模型入口到 PTQ 参数

```text
model_name → 模型注册表 → 适配器
                           ↓
                  加载原始 block 与权重
                           ↓
                  构建目标层 quant block
                           ↓
                    枚举 PTQ unit
                           ↓
              加载校准输入、准备浮点参考输出
                           ↓
                    solver 执行优化
                           ↓
                 保存 PTQ 参数并验证回载
                           ↓
                      量化评估
```

`amct_pytorch/workflows/llm_ptq.py` 负责遍历层、组织单元处理并调用 solver。适配器提供模型结构和单元信息；数据处理逻辑准备输入及浮点参考输出（GT）；solver 负责优化过程和参数收尾。

校准数据提取与 PTQ 必须遵守同一套数据约定。需要沿下面的链路核对输入张量、辅助参数和文件命名：

```text
原始前向捕获 → 保存校准文件 → 加载单元输入 → 注入前向参数 → wrapper 消费
```

例如，Qwen3 的 CLI 目标名是 `attn-linear`，提取的输入文件却使用 `block_<层号>_attn_in.pkl`。目标名、输入类型和保存名称各有用途，不能仅按字符串相似性互换。

PTQ 参数也需要核对保存与回载两端。除可训练参数外，算法使用的统计量或 buffer 也可能需要保存，应通过相应导出接口进入参数保存链路。文件存在并不能证明状态完整恢复，需要回载后实际执行前向验证。

## 3. Dense 模型适配

### 3.1 结构与量化目标

常见 Dense Transformer 由 embedding、多层 Transformer block 和输出 lm_head 组成。block 内通常包含 Attention、MLP/FFN、Norm 和残差连接，但具体顺序、模块名称及输入输出形式应以目标模型为准。

| 结构 | 适配重点 |
|---|---|
| embedding 与 lm_head | 确认权重加载方式，以及两者是否共享权重 |
| Attention | 确认投影结构、位置编码、mask、前向参数和返回值 |
| MLP/FFN | 确认门控结构、激活函数、投影层及其计算顺序 |
| Norm 与残差 | 保持在原始前向中的位置，正确确定优化单元的输入边界 |
| block 输入输出 | 保持张量形状、dtype 和返回结构与调用方一致 |

`attn-linear` 用于选择适配器支持的 Attention 线性投影路径；`mlp` 用于选择 Dense MLP 路径。选择 Attention 投影量化不等于选择 Attention Cache 量化，后者需要独立确认支持情况。

对门控 MLP，优先判断 `QuantGatedMLP` 能否表达原始计算。对 Attention，优先复用模型系列已有实现和公共量化注入逻辑，保留未被选中的计算路径。

### 3.2 Attention 输入参数与 mask 的特殊处理

Attention 单元的输入是当前模块的激活值（`hidden_states`），同时还可能依赖 `position_ids`、`position_embeddings`、`attention_mask` 等参数。应按实际运行路径确定哪些参数必需，并保证提取、保存、加载和前向使用一致。混合 Attention 模型可能在不同层使用不同类型的 mask，不能默认每层都复用第一层捕获的参数。

对于同时包含不同 Attention 类型的模型（例如同时包含 `linear_attention` 和 `full_attention` 的 `qwen3_next`），应先按层确定 Attention 类型，再准备该层实际需要的输入：

| Attention 类型 | `attention_mask` 处理 | 适配要求 |
|---|---|---|
| `full_attention` | 传入该层所需的因果 mask 或其他专用 mask | 按层捕获并保存 mask，回放时注入同一层的 mask |
| `linear_attention` | 如果前向接口不接收 `attention_mask`，传入 `None`；如果实现定义了专用 mask 或状态，则按该接口准备 | 只保存和回放该路径实际消费的参数，不复用 `full_attention` 的 mask |

校准数据提取和 PTQ 前向都应使用同一套按层分派逻辑。例如，适配器可以根据 block 的 Attention 类型选择 `attn_kwargs`，将 `full_attention` 的 mask 与 `linear_attention` 的 `None` 或专用参数分别保存到对应层的输入文件中。这样既能覆盖需要 mask 的路径，也能避免把不适用的 mask 传给不接收该参数的模块。

### 3.3 Attention wrapper 的实现范围

先明确要支持的运行路径，再确定 wrapper 的实现范围。仅用于 blockwise PPL 和 PTQ 时，按该路径实际需要的输入实现前向；不必预先接入完整的生成、逐 token 解码和 KV cache 更新逻辑。

简化实现必须保留当前位置编码、因果关系及 Attention 计算语义。不能因为只量化投影层，就随意替换其余 Attention 计算。若需要支持生成评测，应另行实现和验证 cache、decode 及相应输入输出约定。

同系列 Dense 和 MoE 模型可以共用 Attention wrapper；是否拆分取决于计算结构、状态或接口是否不同。

## 4. MoE 模型适配

MoE 模型通常通过 router 为 token 选择专家，由选中的 experts 计算并合并输出；部分模型还有 shared expert。相比 Dense MLP，适配时还要处理路由、专家布局和输出聚合。

### 4.1 专家结构与权重布局

| 结构或布局 | 适配重点 |
|---|---|
| router | 保持路由分数、专家选择和权重归一化行为，明确是否属于量化范围 |
| 独立专家模块 | 定位每个专家及其投影，确认专家索引与权重名称的对应关系 |
| packed experts | 确认多个专家合并后的张量形状、专家维度及投影布局 |
| shared expert | 确认它与路由专家的计算关系，以及是否参与量化和 PTQ |
| 输出聚合 | 保持 token 分发、路由加权和专家输出合并的计算语义 |

checkpoint 与运行时模块可能采用不同布局，例如 checkpoint 按专家分别保存，而运行时使用 packed tensor。适配器应处理拼接、拆分或转置，并验证专家顺序与张量形状。需要训练的参数必须实际加载并参与前向，不能只构建空的模块结构。

### 4.2 `PtqUnit` 与运行时输入

`moe` 量化目标如何映射到专家模块，应由模型适配器明确表达。`PtqUnit` 是覆盖整个 MoE 子结构，还是使用更细的单元，需要结合已有接口、路由依赖和参考输出生成方式确定，不能简单把每个专家当作互相独立的 Dense MLP。

仓内已有 Qwen 适配器可以作为参考：

- **Qwen3 MoE**：适配器将 Attention 和 MoE 分别作为独立的 `PtqUnit`，MoE unit 复用公共的专家量化模块。该模型的 checkpoint 按 expert 分别保存权重，运行时重组为 packed experts；因此，`PtqUnit` 的划分应对应实际运行时的专家模块，权重重组则由适配器在加载阶段完成，不能按 checkpoint 中的单个 expert 文件直接划分 unit。
- **Qwen3.5 MoE / Qwen3-Next**：block 内同时存在 `linear_attention`、`full_attention` 和 MoE 路径。适配器应按实际前向路径分别处理 Attention 与 MoE，Attention 的输入参数和 mask 按层类型准备，MoE 作为独立的 `PtqUnit` 读取对应的校准输入。Qwen3-Next 还需要处理 checkpoint 展开的 expert 权重与运行时 packed experts 之间的重组，不能把混合 Attention 和 MoE 合并成一个 unit。

部分路由还依赖 token ID 或其他逐样本状态。这类信息必须与校准样本一一对应，并在输入重放时正确注入；不能只保存隐藏状态，也不能用整批共用参数代替逐样本信息。

以 Qwen3 MoE 为例，校准阶段在路由前捕获每层 MoE 的输入，同一层的 routed experts 使用对应的层级输入文件；不能因为某个 expert 在当前 batch 中没有被选中，就把该 expert 当作没有输入，也不能把不同层或不同量化目标的输入混用。

部署时，专家权重的名称、布局和量化参数还要符合导出格式。PTQ 能处理 packed experts，并不自动说明部署导出也能正确转换该布局。

以 Qwen3 MoE 为例，checkpoint 中的专家权重按 expert 展开保存，运行时则重组为 packed experts。即使 PTQ 前向已经能够使用 packed experts，部署导出时仍需单独核对专家拼接顺序、权重名称、量化参数和索引是否符合目标运行时要求。

## 5. 适配边界与复用原则

新模型的专属逻辑优先放在 `amct_pytorch/common/models/llm/<模型系列>/...`。先复用现有接口，再为无法表达的结构增加实现。

| 层次 | 应承担的逻辑 | 不应混入的内容 |
|---|---|---|
| 公共模型基类与 helper | 多模型共用的 block 处理、unit 交接和量化注入逻辑 | 仅一个模型需要的权重名称、路由或 mask 分支 |
| 模型系列适配器 | 注册、权重映射、block 构建、输入准备、unit 划分和模型专属导出映射 | 通用训练循环和优化器实现 |
| 模型专属 wrapper | 保持目标子结构的前向语义，并接入公共量化模块 | 工作流编排和数据集下载 |
| 通用量化模块 | 权重、激活的量化及算法接入 | 根据模型名选择计算结构 |
| workflow | 阶段编排、数据交接和调用 solver | 模型专属权重、Attention 或专家结构分支 |
| solver | 参数收集、优化循环、重建训练和参数收尾 | 解析模型结构或读取模型专属离线输入文件 |

优先复用 `PtqUnit`、`QuantLinear`、`QuantGatedMLP`、`apply_quant_to_attn()` 和 `apply_quant_to_moe_mlp()` 等已有抽象。只有多个模型确实共享同一种模式时，再考虑提取新的公共基类或 helper。

修改适配器时，应同时检查相互依赖的接口：unit 类型与校准文件、参数保存名称与回载逻辑、捕获的 kwargs 与 wrapper 入参、部署映射与导出权重。只修改其中一端，可能导致前向能运行却加载了错误数据或遗漏参数。

## 6. 验证要求

验证顺序从原始浮点行为开始，再逐步进入 PTQ 和量化评估。复杂模型可先接通一层的 MLP，再扩展 Attention、MoE 或 packed experts，减少同时排查的变量。

| 阶段 | 要验证的内容 | 应记录的证据 |
|---|---|---|
| 模型加载 | 配置、权重、tokenizer 及至少一层 block 可以正确加载 | 权重名称和 shape 检查、缺失项及处理结果 |
| BF16 基线 | 原始模型和适配后的 blockwise 路径能够执行 | 模型与环境版本、运行命令、PPL 和日志 |
| 浮点等价 | 关闭量化后，wrapper 与原始模块在相同输入下输出一致或在明确容差内接近 | 输入、dtype、Attention 实现、误差指标和容差依据 |
| 最小 PTQ | 至少一层 quant block、一个 unit 完成输入准备、GT 生成和优化 | 单元信息、loss、梯度和预期参数更新情况 |
| 保存与回载 | PTQ 参数及必要状态经实际接口保存并恢复，回载后前向正常 | 参数文件、加载结果和输出对比 |
| 量化评估 | 在相同模型、数据和序列长度下加载预期参数完成评估 | BF16 与量化 PPL、配置和已加载参数范围 |
| 部署验证 | 在所支持的导出路径中生成正确权重、配置和索引，并由目标运行环境加载 | 导出检查、加载与推理结果、仍未支持的能力 |

模型适配阶段的 WikiText PPL 默认采用 `seq_len=4096`。比较结果时，还应保持模型权重、tokenizer、数据和评估方式一致；不同口径的历史结果只能作参考。

最小 PTQ 中若 loss 持续为零、出现 NaN，或预期可训练参数没有梯度和更新，应暂停扩大实验，检查量化开关、输入、GT、单元边界及参数是否进入优化器。最小 PTQ 跑通证明的是接口与参数链路接通，量化方案是否满足精度要求仍需单独评估。

部署能力需要按模型、粒度、量化配置和实际 CLI 路径单独确认。导出接口未实现或 CLI 不接受当前配置时，应明确记录未接通部分；不能用 PTQ 成功或量化 PPL 评估成功代替部署验证。

适配结果应列出已验证的模型路径、复用的组件、运行证据及未完成项。语法检查、导入成功和模拟测试可以辅助定位问题，但不能代替真实模型和设备上的适配验证。

## 7. 常见问题

本节只提供问题索引，具体处理要求参见对应章节。

| 现象 | 参见章节 |
|---|---|
| `model_name` 找不到 | 第 1 节“适配器的职责”、第 2.2 节“主要复用接口” |
| block 无法加载 | 第 1 节“适配器的职责”、第 6 节“验证要求” |
| 关闭量化后输出不一致 | 第 2.1 节“Transformer block、quant block 与 PTQ unit”、第 3.3 节“Attention wrapper 的实现范围” |
| 找不到校准输入 | 第 2.3 节“从模型入口到 PTQ 参数”、第 3.2 节“Attention 输入参数与 mask 的特殊处理” |
| PTQ loss 为 0 或 NaN | 第 2.1 节“Transformer block、quant block 与 PTQ unit”、第 6 节“验证要求” |
| PTQ 参数不能回载 | 第 2.3 节“从模型入口到 PTQ 参数”、第 6 节“验证要求” |
| MoE 专家结果异常 | 第 4 节“MoE 模型适配” |
| 部署导出失败 | 第 5 节“适配边界与复用原则”、第 6 节“验证要求” |

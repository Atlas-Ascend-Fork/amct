# LLM 量化工作流总览

> 本文说明 AMCT LLM 量化从模型准备到部署验证的完整流程，以及各阶段之间的依赖关系。

## 本目录文档

- [工作流总览](01_overview.md)
- [模型评估](02_eval.md)
- [PTQ 数据准备与优化](03_ptq.md)
- [部署导出与验证](04_deploy.md)

## 1. 完整流程

```text
模型准备 → BF16 基线评估 → 量化直转评估 → PTQ 数据提取与优化 → 量化模型评估 → 部署导出 → 部署验证
```

流程图如下：

```mermaid
flowchart LR
    A[模型准备] --> B[BF16 基线评估]
    B --> C[量化直转评估]
    C --> D{精度损失是否可接受}
    D -- 是 --> F[部署导出与验证]
    D -- 否 --> E[PTQ 数据提取与优化]
    E --> G[量化模型评估]
    G --> F
```

说明：
- BF16 结果是后续 PPL 对比的基线。
- 量化直转评估用于确认目标 bit 配置带来的基础精度损失，只有在该结果需要进一步改善时才进入 PTQ。
- 评估使用 WikiText-2 测试集计算 PPL，首次运行需要网络下载或 Hugging Face 缓存。

## 2. 阶段说明

### 2.1 模型准备

模型准备为后续评估、校准和导出准备结构完整、版本一致的输入。准备内容包含 `config.json`、tokenizer 和完整 safetensors 权重的模型目录，用 `--model_name` 指定 AMCT 已注册的模型适配器；需要执行模型仓库自定义代码时再添加 `--trust_remote_code`。产物是可被 AMCT 加载的模型目录和确定的 bit 配置。模型文件缺失或适配器不匹配时，后续阶段都无法得到有效结果。

### 2.2 BF16 基线评估

BF16 是评估未量化模型在固定评估条件下的 PPL，为量化精度损失建立参照。使用 `python -m amct_pytorch.eval --eval_mode bf16`，模型可完整放入单卡显存时使用`--granularity model`，否则使用`--granularity block`，并配合 `amct_pytorch/configs/bf16.yaml`。输出日志在 `output_dir/logs/`，包含最终 PPL。它不产生量化参数，但会产生可复现的基线记录；可以重复执行，失败后修复环境或模型输入即可。

### 2.3 量化直转评估

BF16 基线确认后，先使用目标 bit 配置运行一次不加载 PTQ 参数的量化评估，得到量化直转结果。该结果用于判断低比特配置本身造成的精度损失，并决定是否需要 PTQ 优化。

量化直转评估可以覆盖常见的低比特组合，例如 W8A8、W4A8 和 W4A4。具体组合由 `bit_config` 中的权重位宽 `w_bits` 和激活位宽 `a_bits` 决定，并通过 `quant_target` 指定实际参与量化的模块；例如 W4A4 配置配合 `attn-linear mlp`，表示只对注意力线性层和 MLP 应用 W4A4。

### 2.4 PTQ 数据提取与优化

当 BF16 基线和量化直转 PPL 都已经确认，并且量化直转的精度损失超过预期时，可以进入这一阶段。PTQ 使用代表性校准数据学习量化所需的缩放、裁剪或其他可训练参数，以降低直接量化带来的误差。先用 `extract_ptq_data` 按 `quant_target`、`seq_len` 和 `nsamples` 生成校准中间数据，再用 `ptq` 按 block 优化并保存 `layer_*.pt`。前者负责缓存和复用校准数据，后者负责根据这些数据优化量化参数。数据和参数可以复用，但前提是模型、目标、dtype 和 bit 配置一致；可用 `start_block_idx`/`end_block_idx` 分段恢复。

### 2.5 量化模型评估

该阶段验证量化配置和 PTQ 参数对模型精度带来的实际影响，判断结果是否满足后续部署要求。使用 `eval_mode=quant`、`quant_dtype` 和 bit 配置，通过 `*_param_dir` 加载 PTQ 参数。应区分直接量化结果和加载 PTQ 参数后的结果，并与 BF16 基线比较。缺少参数时可能退回直接量化路径，应直接检查对应参数目录中的 `layer_*.pt` 文件是否齐全。

### 2.6 部署导出与验证

部署导出阶段是把原始未量化、未旋转的 BF16 checkpoint 转换为下游部署框架可以读取的权重和配置。PTQ 输出是算法参数或统计状态，不是完整部署权重，部署导出能否消费这些状态需要结合具体模型和导出路径确认。默认的 blockwise 路径可加载 PTQ 参数。tensorwise 路径使用 `granularity=tensor`，通过 `--quant_layers_config` JSON 选择需要量化或忽略的模块，不消费 PTQ 参数目录。导出后先检查文件和索引一致，再交给下游框架做最小加载或推理；部署验证通过后才算完成整个工作流。

## 3. 命令对应关系

| 阶段 | CLI 入口 |
|---|---|
| BF16 / 量化评估 | `eval` |
| PTQ 数据提取与优化 | `extract_ptq_data`、`ptq` |
| 部署导出 | `deploy` |

## 4. 关键目录

本工作流涉及三类目录：模型和配置等输入目录、AMCT 执行代码目录，以及一次运行产生的输出目录。

### 4.1 输入目录

```text
model_dir/                         # --model 指向的模型目录
├── config.json
├── tokenizer.json / tokenizer.model
├── model*.safetensors
└── model.safetensors.index.json   # 分片模型需要

amct_pytorch/configs/              # bit 配置，例如 bf16.yaml、w4a4.yaml
```

`data_dir` 是 `extract_ptq_data` 生成、由 `ptq` 读取的校准数据目录，不应与原始模型目录混用。

### 4.2 执行代码目录

文档中的命令实际由 AMCT 仓库下的以下代码提供：

```text
amct_pytorch/
├── cli/llm/                    # 四个命令的入口与公共参数解析
│   ├── args.py
│   ├── eval.py
│   ├── extract_ptq_data.py
│   ├── ptq.py
│   └── deploy.py
├── workflows/                 # eval、PTQ、deploy 的流程编排
│   ├── llm_eval.py
│   ├── llm_extract_ptq_data.py
│   ├── llm_ptq.py
│   └── llm_deploy.py
└── common/models/llm/           # 模型注册、适配器和量化目标实现
```

命令入口与流程实现的关系是：`cli/llm/eval.py` 调用 `workflows/llm_eval.py`，`cli/llm/extract_ptq_data.py` 调用 `workflows/llm_extract_ptq_data.py`，`cli/llm/ptq.py` 调用 `workflows/llm_ptq.py`，`cli/llm/deploy.py` 调用 `workflows/llm_deploy.py`；`cli/llm/args.py` 提供公共参数解析，模型具体结构由 `common/models/llm/` 下的适配器提供。

### 4.3 运行输出目录

建议每个模型、dtype 和 bit 配置使用独立的 `<run>` 目录：

```text
outputs/<run>/
├── logs/                         # 四个命令的运行日志
├── ptq_data/<quant_target>/      # extract_ptq_data 生成的校准中间数据
├── ptq_params/<model>/<target>/  # ptq 生成的 layer_*.pt 参数
└── deploy/                       # deploy 生成的权重、索引和配置
```

其中 `output_dir` 指向 `outputs/<run>` 或其子目录，日志默认写入 `output_dir/logs`。blockwise 部署默认使用原始未量化、未旋转的 BF16 checkpoint，配合 `--quant_target`、`--quant_dtype` 和 `--bit_config`，可通过 `*_param_dir` 按需加载 PTQ 参数；tensorwise 部署使用 `--granularity tensor` 和 `--quant_layers_config`，不消费 PTQ 参数目录。部署导出不应覆盖原始校准数据和 PTQ 参数。

| 目录或参数 | 由哪个阶段产生 | 后续由哪个阶段使用 |
|---|---|---|
| `model_dir` / `--model` | 用户准备 | eval、extract、ptq、deploy |
| `data_dir` / `ptq_data/` | `extract_ptq_data` | `ptq` |
| `ptq_params/` | `ptq` | 量化模型评估、deploy（blockwise 可选） |
| `logs/` | 各命令 | 人工检查和问题排查 |
| `deploy/` | `deploy` | 下游部署框架 |

## 5. 流程约束

- `extract_ptq_data` 和 `ptq` 的 `quant_target` 必须一致；该参数用于选择参与量化的模型模块，当前支持 `mlp`、`moe`、`attn-linear`、`attn-cache`。
- 模型可完整放入单卡显存时选择`granularity=model`，否则选择`granularity=block`。
- 部署导出默认使用 `granularity=block` 的 Blockwise 路径；按 checkpoint tensor 直接转换时使用 `granularity=tensor`。具体配置以 Deploy 文档和代码为准。
- tensorwise 部署导出必须使用原始未量化、未旋转的 BF16 模型和 `quant_layers_config`；位宽和 dtype 由 JSON 规则决定，不要混用其他实验目录。
- `extract_ptq_data` 和 `ptq` 每次只能指定一个 `quant_target`。需要处理多个目标时，分别执行两个命令，为每个目标使用独立的 `data_dir` 和对应的 `*_param_dir`；只有 `eval` 支持同时指定多个目标。
- BF16 结果应作为量化结果的对照基线，并记录模型版本、提交号、设备、`seq_len` 和命令。
- `eval_mode=bf16` 的 bit 配置不能包含低于 16 bit 的条目；量化评估使用 `eval_mode=quant`。

## 6. 相关文档

- [模型评估](02_eval.md)
- [PTQ 数据准备与优化](03_ptq.md)
- [部署导出与验证](04_deploy.md)
- [CLI 参考](../06_reference/02_cli.md)
- [问题排查](../07_troubleshooting/01_troubleshooting.md)

# 模型评估

> 本文说明如何准备模型并评估 BF16 或量化模型的 PPL。

## 1. 模型准备

模型目录通常包含：

```text
<model>/
├── config.json
├── tokenizer.json / tokenizer.model / tokenizer_config.json
├── model*.safetensors
└── model.safetensors.index.json   # 分片模型需要
```

- `--model` 是本地模型目录或 Hugging Face 模型标识；`--model_name` 是 AMCT 注册的适配器名称，例如 `qwen3_5`、`deepseek_v4`，两者含义不同。
- `config.json`、tokenizer 和全部 safetensors 分片必须属于同一模型版本。
- 只有需要执行模型仓库自定义 Transformers 代码时才使用 `--trust_remote_code`。
- 适配器支持的模型、量化目标和 dtype 以当前仓库支持矩阵及对应示例为准。
- 评估会加载 `Salesforce/wikitext` 的 `wikitext-2-raw-v1` 的测试集。`--seq_len` 默认 4096；改变它会改变 PPL，不能与不同设置直接比较。
- 出现模型加载或运行环境问题时，还应检查 AMCT 的 `requirements.txt` 是否已完整安装，并核对 PyTorch、torch_npu、Transformers 和 CANN 的版本；环境准备可参考 [Quick Start](../01_getting_started/02_quick_start.md)。

## 2. BF16 基线评估

BF16 基线用于衡量模型原始精度，并计算后续量化的 PPL 差值。示例：

```bash
python -m amct_pytorch.eval \
  --model /path/to/model --model_name <registered_name> \
  --device npu:0 --granularity block --eval_mode bf16 \
  --bit_config amct_pytorch/configs/bf16.yaml \
  --seq_len 4096 --output_dir outputs/<run>/bf16
```

- `eval_mode=bf16` 使用原始 BF16 模型；bit 配置不能包含低于 16 bit 的条目。
- `granularity=model` 将完整模型加载到设备后计算 PPL，适合模型可以放入单卡或显存充足、希望使用整模型路径快速验证的场景；`granularity=block` 按层逐个加载和执行 block，只保留当前 block 所需的中间结果，适合模型过大、无法完整放入单卡的场景，也是大模型评估通常应优先选择的粒度。
- 日志默认在 `output_dir/logs/eval_<model_name>_bf16.log`，成功时包含 `PPL evaluation completed: ...` 和最终 `PPL: ...`。
- 保存模型版本、AMCT 提交、设备、`seq_len`、命令和 PPL，作为可复现基线。

## 3. 量化模型评估

`eval_mode=quant` 会依据 bit 配置启用量化；未提供 PTQ 参数目录时执行量化直转评估，PTQ 参数落盘后可通过对应目录加载并评估。

量化直转评估支持常见的 W8A8、W4A8 和 W4A4 组合。W8A8 表示权重和激活均为 8 bit，W4A8 表示权重为 4 bit、激活为 8 bit，W4A4 表示权重和激活均为 4 bit；实际可用组合仍取决于模型适配器、量化 dtype 和部署平台。

对应的 bit 配置可以写成：

| 量化类型 | `bit_config`  |
|---|---|
| W8A8 | `w_bits: 8`、`a_bits: 8` |
| W4A8 | `w_bits: 4`、`a_bits: 8` |
| W4A4 | `w_bits: 4`、`a_bits: 4` |

例如，使用 W4A8 配置并指定 `--quant_target attn-linear mlp`，只对注意力线性层和 MLP 应用 W4A8；如果改为 `--quant_target moe`，则量化目标变为 MoE 模块。`bit_config` 决定位宽，`quant_target` 决定哪些模块使用该配置，两者需要结合设置。

```bash
python -m amct_pytorch.eval \
  --model /path/to/model --model_name <registered_name> \
  --device npu:0 --granularity block --eval_mode quant \
  --quant_dtype int --bit_config amct_pytorch/configs/w4a4.yaml \
  --quant_target attn-linear --seq_len 4096 \
  --attn_linear_param_dir outputs/<run>/ptq_params/<model>/attn-linear \
  --output_dir outputs/<run>/quant
```

- `quant_target` 是“选择哪些模型模块参与量化”的参数。当前支持四类目标：`mlp`（前馈网络）、`moe`（混合专家网络）、`attn-linear`（注意力中的线性层）和 `attn-cache`（注意力缓存）。目标必须与数据提取和 PTQ 阶段一致。
- `quant_dtype` 当前可为 `int`、`mxfp`、`hifp`、`fp`，实际组合受模型适配器和部署平台限制。
- `bit_config` 描述权重、激活或 cache 的位宽，必须与目标和 dtype 匹配。例如 `amct_pytorch/configs/w4a4.yaml` 内容为：

  ```yaml
  w_bits: 4
  a_bits: 4
  ```

  当命令同时指定 `--bit_config amct_pytorch/configs/w4a4.yaml --quant_target attn-linear mlp` 时，表示对注意力线性层和 MLP 目标应用 W4A4；未列入 `quant_target` 的目标不会因该命令自动参与量化。`bf16.yaml` 为空配置，表示保持 16 bit 基线。
- 参数目录按目标传入：如 `--attn_linear_param_dir`、`--moe_mlp_param_dir`、`--attn_cache_param_dir`。PTQ 文件通常命名为 `layer_<index>_<unit>.pt`。
- 参数目录缺失或某些 block 文件缺失时，非严格加载可能继续运行；应直接检查对应参数目录中的 `layer_*.pt` 文件是否齐全。

## 4. 评估结果检查

- PPL 以日志中的 `PPL evaluation completed` 和最终 `PPL:` 为准；没有完成标志时不要记录结果。
- 建议记录：BF16 PPL、直接量化 PPL、PTQ PPL，以及 `量化 PPL - BF16 PPL`。
- 三种结果必须使用相同模型权重、tokenizer、数据集、`seq_len`、设备和随机种子。
- 评估日志在 `output_dir/logs/`；使用 `--dump` 断点续跑时，中间 block 结果保存在 `output_dir/temp/eval/` 下的 `.pt` checkpoint。
- PPL 异常时优先检查 `model_name`、`quant_target`、`quant_dtype`、bit 配置、PTQ 参数目录和 `seq_len`。

## 5. 常见问题

- **模型文件不完整**：检查 `config.json`、tokenizer、所有 safetensors 分片及索引是否来自同一版本。
- **依赖或设备不可用**：确认 `amct_pytorch` 可导入、`torch.npu.is_available()` 为真、CANN 环境和设备编号正确，并检查 `requirements.txt` 中的依赖是否已安装；可参考 [Quick Start](../01_getting_started/02_quick_start.md)，先用较小 `seq_len` 验证。
- **bit 配置与 `eval_mode` 不匹配**：BF16 使用 `bf16.yaml`；量化模式使用含低比特条目的配置并指定 `quant_dtype`。
- **量化目标与模型适配器不匹配**：参考模型示例和支持矩阵，不要仅凭模块名称猜测目标。
- **PTQ 参数目录缺失或不完整**：确认目录路径和 `layer_*.pt` 文件是否齐全。

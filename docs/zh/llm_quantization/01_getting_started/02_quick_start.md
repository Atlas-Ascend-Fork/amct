# AMCT LLM 量化 Quick Start

本文以 **Qwen3.5-9B、MXFP A4W4、LWC + LET** 为例，完成 BF16 基线评估、校准数据提取、PTQ 优化和量化评估，并说明部署导出所需的配置和验证步骤。模型适配器使用 `qwen3_5`，量化 Attention Linear 和 MLP，不量化 Attention Cache。

## 1. 文档目标

首次运行时，先确认各阶段能够读取正确的输入、生成完整产物，再判断量化精度是否满足业务要求。本例用于熟悉流程，不代表推荐的最终量化方案。

```text
原始模型 → BF16 PPL
    ↓
分目标提取校准数据 → 分目标 PTQ → 加载 PTQ 参数评估量化 PPL
                                      ↓
                                尝试部署导出 → 记录限制
```

以下命令均在 **Linux NPU 环境的 Bash** 中执行。除安装步骤外，保持在 AMCT 源码根目录和同一个已激活的 Python 环境中操作；源码根目录指包含 `amct_pytorch/` 和 `setup.py` 的目录。

## 2. 环境和安装

### 2.1 环境要求

运行本例需要以下环境：

| 项目 | 本例使用要求 |
|---|---|
| 系统和设备 | Linux；单张可用昇腾 NPU |
| Python | Python 3.12（本例实测） |
| PyTorch | `2.7.1` |
| TorchNPU | `2.7.1.post4` |
| Transformers | `5.12.1` |
| datasets | `4.8.4` |
| CANN | Toolkit 和匹配的 Ops 包，版本为 8.5.0 及以上，须与 TorchNPU、设备配套 |
| 驱动和固件 | 按设备型号及 CANN 配套要求安装 |

Python 依赖清单如下；未标注版本号的包没有固定版本约束，安装后应保存 `pip freeze` 结果：

```text
torch==2.7.1
torch_npu==2.7.1.post4
setuptools
onnx==1.18.0
onnxruntime==1.20.0
protobuf>=4.25.1
numpy>=1.26.4,<2.7
pyyaml
transformers==5.12.1
loguru
accelerate
compressed_tensors==0.15.0.1
safetensors>=0.4.3
scipy
torchao==0.12.0
einops
sentencepiece
datasets==4.8.4
zstandard==0.25.0
```

NPU 路径需要 CPU 版 PyTorch 和配套的 TorchNPU，不能在同一环境中混用 CUDA 版 PyTorch 与 TorchNPU。上述 Python 3.12 和软件版本为本例实测环境，不代表 AMCT 的硬性版本要求。

### 2.2 下载和安装

准备一个可用的 Python 3.12 环境，并按实际 CANN 安装位置加载环境变量。关键是后续 `python3` 和 `python3 -m pip` 指向同一个环境，避免混用其他实验的依赖。

```bash
# 默认安装路径示例；自定义安装时改为对应的 set_env.sh。
source /usr/local/Ascend/cann/set_env.sh

git clone https://gitcode.com/cann/amct.git
cd amct

python3 -m pip install -r requirements.txt
python3 -m pip install modelscope
python3 -m pip install -e .
```

`requirements.txt` 安装 AMCT 声明的依赖，`pip install -e .` 将源码以可编辑方式安装到当前 Python 环境，后续修改 Python 源码不必重新打包。如果运行前检查提示缺少 CANN Python 组件依赖，再执行下面的补充命令；它不会编译或打包 AMCT：

```bash
python3 -m pip install decorator absl-py cloudpickle ml-dtypes tornado
```

`python3 -m pip` 会把这些包安装到当前 `python3` 对应的环境中；如果它们已经由环境中的其他组件提供，可以跳过。

## 3. 模型和数据准备

### 3.1 下载原始模型

使用 ModelScope 的 [Qwen/Qwen3.5-9B](https://modelscope.cn/models/Qwen/Qwen3.5-9B)。下载原始模型及 tokenizer，不使用已被其他工具量化的权重。下载示例：

```bash
modelscope download \
  --model Qwen/Qwen3.5-9B \
  --local_dir /path/to/models/Qwen3.5-9B
```

`modelscope` 是模型下载客户端，需先安装到当前 Python 环境。该命令会将模型仓库中的配置、tokenizer 和全部权重分片下载到 `--local_dir` 指定的目录；本例不使用量化权重。服务器无法访问 ModelScope 时，应先在可联网环境下载完整目录，再将目录复制到服务器。

如果模型已经下载，直接将 `MODEL` 指向本地目录，并记录来源和版本即可。保留完整下载的配置、tokenizer 和权重文件，典型布局如下：

```text
Qwen3.5-9B/
├── config.json
├── tokenizer_config.json
├── tokenizer.json              # 以及下载时附带的其他 tokenizer 文件
├── model.safetensors.index.json
├── model-00001-of-*.safetensors # 保留全部权重分片，实际数量以下载结果为准
└── generation_config.json      # 如模型仓库提供，保留
```

保留全部 `*.safetensors` 及对应的 `model.safetensors.index.json`，不要手工改名或遗漏分片。如果下载的是单文件布局，则保留 `model.safetensors`。

`--model` 是权重目录，`--model_name qwen3_5` 是 AMCT 内部适配器名称，两者不能互换。Qwen3.5 使用模型仓库提供的实现，后续命令均加入 `--trust_remote_code`。

### 3.2 数据来源和资源预算

当前 LLM 主流程通过 Hugging Face `datasets.load_dataset` 加载：

| 用途 | 数据集 | 配置 / split |
|---|---|---|
| BF16 和量化 PPL | `Salesforce/wikitext` | `wikitext-2-raw-v1` / `test` |
| PTQ 校准 | `mit-han-lab/pile-val-backup` | `validation` |

首次执行需要能够下载数据，或事先在同一运行环境准备好可用缓存。`--data_dir` 是 AMCT 提取的中间数据目录，不是原始文本数据集目录；本例 CLI 没有自定义原始数据集路径参数。离线运行前应确认上述两个 `load_dataset` 调用能使用缓存完成。

如果服务器不能访问 Hugging Face，可以将已准备好的 Hugging Face 缓存复制到本次工作目录，再指定缓存位置并开启离线模式。下面的路径应包含 `datasets/` 子目录及两个数据集的完整缓存；只有空目录时不能使用离线模式。

```bash
export HF_HOME=/path/to/workdir/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

python3 - <<'PY'
from datasets import load_dataset
wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
pile = load_dataset("mit-han-lab/pile-val-backup", split="validation")
print("WikiText-2:", len(wiki), "条；Pileval:", len(pile), "条")
PY
```

确认两份数据都能加载后，再执行评估和提取命令。没有可用缓存时，应先在能够访问数据集的环境中执行同样的加载命令，准备缓存后再迁移。

本例设置 `seq_len=4096`、`nsamples=128`、`seed=42`。`nsamples` 控制校准样本数量，不控制 WikiText 评估样本数量。Qwen3.5-9B 有 32 层，隐藏维度为 4096；按 BF16 输入张量估算，Attention 和 MLP 两份校准输入合计约 **258 GiB**，尚未计入位置编码等辅助数据和序列化开销。

此外还需要原始模型、数据缓存、PTQ 参数和导出权重的空间，建议为本例预留 **330 GiB 或更多可用磁盘**，并使用 `df -h` 检查实际余量。这是容量规划估算，不是实测峰值；NPU 显存和主机内存峰值需在实际环境测量。

## 4. BF16 基线评估

先测原始模型在 WikiText-2 上的 PPL，确认模型与评估环境正常，并作为量化结果的对照。PPL 越低通常越好；比较时必须使用相同模型版本、tokenizer、数据和序列长度。

以下命令均从 AMCT 源码根目录执行。将 `/path/to/models/Qwen3.5-9B` 替换为实际模型目录；结果默认写入源码根目录下的 `outputs/quick_start_qwen3_5_9b_mxfp_a4w4/`。

```bash
python3 -m amct_pytorch.eval \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --seed 42 \
  --eval_mode bf16 \
  --bit_config amct_pytorch/configs/bf16.yaml \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/bf16
```

成功标志：命令正常退出，`outputs/quick_start_qwen3_5_9b_mxfp_a4w4/bf16/logs/eval_qwen3_5_bf16.log` 中出现最终 `PPL:`，且数值为有限正数。`bf16` 模式不能搭配含低于 16 bit 配置的 YAML。

## 5. PTQ 数据提取

分别为 `attn-linear` 和 `mlp` 提取校准输入。前者采集 Attention 前的归一化输出，后者采集 MLP 前的归一化输出。每次命令只接受一个目标，两次运行写入不同目录。

Attention Linear：

```bash
python3 -m amct_pytorch.extract_ptq_data \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --nsamples 128 --seed 42 \
  --quant_target attn-linear \
  --data_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq_data/attn-linear \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/extract/attn-linear
```

MLP：

```bash
python3 -m amct_pytorch.extract_ptq_data \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --nsamples 128 --seed 42 \
  --quant_target mlp \
  --data_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq_data/mlp \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/extract/mlp
```

确认两次命令都完成 32 层提取，再进入 PTQ。如果其中一个命令失败，应先修复失败再继续。Attention 校准输入统一使用 `attn` 后缀，与 Attention 层类型无关。

```text
ptq_data/
├── attn-linear/
│   ├── block_0_attn_in.pkl ... block_31_attn_in.pkl
│   ├── position_ids.pkl
│   └── position_embeddings.pkl
└── mlp/
    └── block_0_mlp_in.pkl ... block_31_mlp_in.pkl
```

根据前向实际捕获结果，还可能保存 `attention_mask.pkl` 等 kwargs 文件；值为 `None` 的 kwargs 不会写出。MLP 目录也可能包含这些辅助文件。不要只复制输入张量而遗漏 Attention 所需的位置编码等信息。

提取失败时优先检查数据下载、磁盘空间、模型完整性和 NPU 内存；不要把只生成部分层文件视为完成。

## 6. PTQ 优化

`w4a4.yaml` 为本例选中的 Linear 提供 4 bit 权重和 4 bit 激活配置。`--quant_dtype mxfp` 选择 MXFP 量化实现，`--algos lwc let` 启用 LWC 和 LET。PTQ 使用提取的输入，生成关闭量化时的参考输出，再优化量化输出与参考输出之间的重建误差。

Attention Linear：

```bash
python3 -m amct_pytorch.ptq \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --seed 42 \
  --quant_target attn-linear \
  --quant_dtype mxfp --bit_config amct_pytorch/configs/w4a4.yaml --algos lwc let \
  --data_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq_data/attn-linear \
  --start_block_idx 0 --end_block_idx 32 \
  --epochs 15 --cali_bsz 4 --base_lr 1e-3 --optimizer adamw --k_size 128 \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq
```

MLP：

```bash
python3 -m amct_pytorch.ptq \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --seed 42 \
  --quant_target mlp \
  --quant_dtype mxfp --bit_config amct_pytorch/configs/w4a4.yaml --algos lwc let \
  --data_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq_data/mlp \
  --start_block_idx 0 --end_block_idx 32 \
  --epochs 15 --cali_bsz 4 --base_lr 1e-3 --optimizer adamw --k_size 128 \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq
```

本例的 PTQ Attention 产物按层类型命名：`linear_attention` 层生成 `layer_<层号>_linear_attn.pt`，`full_attention` 层生成 `layer_<层号>_self_attn.pt`。Qwen3.5-9B 的配置包含 24 个 `linear_attention` 层和 8 个 `full_attention` 层。MLP 产物为 `layer_0_mlp.pt` 至 `layer_31_mlp.pt`。这些文件是 PTQ 参数，不是可直接部署的完整模型权重。

## 7. 量化模型评估

### 7.1 MXFP4 直转对照

先执行不加载 PTQ 参数的 MXFP4（A4W4）直转，作为 PTQ 优化效果的对照。该命令不传入 `--algos` 和 PTQ 参数目录，只使用 `w4a4.yaml` 完成直接量化。对照结果单独写入 `quant_eval_direct`，避免覆盖后续加载 PTQ 参数的评估结果。

```bash
python3 -m amct_pytorch.eval \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --seed 42 \
  --eval_mode quant --quant_target attn-linear mlp \
  --quant_dtype mxfp --bit_config amct_pytorch/configs/w4a4.yaml \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/quant_eval_direct
```

### 7.2 LWC + LET 量化评估

评估仍以原始模型目录为输入，AMCT 重建量化模块，再加载两组 PTQ 参数。位宽、数据类型、算法必须与 PTQ 保持一致。

```bash
python3 -m amct_pytorch.eval \
  --model /path/to/models/Qwen3.5-9B --model_name qwen3_5 \
  --trust_remote_code \
  --device npu:0 --granularity block \
  --seq_len 4096 --seed 42 \
  --eval_mode quant --quant_target attn-linear mlp \
  --quant_dtype mxfp --bit_config amct_pytorch/configs/w4a4.yaml --algos lwc let \
  --attn_linear_param_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq/ptq_params/qwen3_5/attn-linear \
  --moe_mlp_param_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/ptq/ptq_params/qwen3_5/mlp \
  --output_dir outputs/quick_start_qwen3_5_9b_mxfp_a4w4/quant_eval
```

读取三份日志的最终结果：

```bash
grep 'PPL:' outputs/quick_start_qwen3_5_9b_mxfp_a4w4/bf16/logs/eval_qwen3_5_bf16.log
grep 'PPL:' outputs/quick_start_qwen3_5_9b_mxfp_a4w4/quant_eval_direct/logs/eval_qwen3_5_quant.log
grep 'PPL:' outputs/quick_start_qwen3_5_9b_mxfp_a4w4/quant_eval/logs/eval_qwen3_5_quant.log
```

记录 BF16、MXFP4 直转和 MXFP4（LWC + LET）三组 PPL，并按业务阈值判断。使用当前 Qwen3.5-9B 模型版本、tokenizer、WikiText-2、`seq_len=4096` 和 `granularity=block` 的实测结果填写下表。模型 revision、软件版本、设备、数据处理和运行环境不同，PPL 可能出现微小差异，比较时应保持评测口径一致：

| BF16 PPL | MXFP4 直转量化 PPL | MXFP4（LWC + LET）量化 PPL |
|---:|---:|---:|
| 8.2047 | 9.5725 | 8.7263 |

三种方案的下游任务结果如下。具体评测数据集、提示模板和运行参数应与实验记录一并保存。

| Benchmark | BF16 精度 | MXFP4 直转量化精度 | MXFP4（LWC + LET）量化精度 |
|---|---:|---:|---:|
| MMLU-Pro | 78.7% | 68.36% | 74.3% |
| MATH-500 | 94% | 79% | 91.6% |
| LiveCodeBench | 58.39% | 31% | 46.64% |

三组结果必须使用相同模型、tokenizer、数据、序列长度和粒度。流程跑通仍可能出现明显精度下降。

如果精度异常，先检查是否漏传某组 PTQ 参数、参数是否来自旧实验，以及 `quant_target`、`quant_dtype`、`bit_config`、`algos` 是否一致。不要仅因命令成功执行，就认定已经加载了预期的 PTQ 参数。后续方案调整见 [量化方案指南](../02_quantization_guide/02_scheme.md)。

## 8. 部署导出和验证

### 8.1 导出部署权重

要使用前面生成的 PTQ 参数，请选择默认的 `--granularity block`，沿用 PTQ 的量化目标、类型、位宽和算法，并传入对应的参数目录。要直接转换源权重，请使用 `--granularity tensor`、`--source_config`（如标准 BF16 模型复用 `amct_pytorch/configs/deploy/common/source_standard_bf16.json`）和结构化的 `--quant_layers_config` JSON，并单独检查导出权重、索引和加载结果。

### 8.2 部署限制

部署验证时，先确认所用推理框架和硬件支持对应导出格式、MXFP A4W4 及激活裁剪语义，再依次完成：

1. 从导出目录加载模型，检查是否存在权重、量化配置或算子不匹配。
2. 输入一段短文本，完成一次生成，检查输出和运行日志。
3. 使用相同 WikiText-2 数据和序列长度评估精度，与第 7 节结果比较。
4. 按业务需要测量吞吐、时延和设备内存占用。

更多说明见 [部署和验证](../03_workflow/04_deploy.md)。

## 9. 常见问题

| 现象 | 优先检查 |
|---|---|
| `amct_pytorch` 或依赖无法导入 | 是否在源码根目录成功执行 `pip install -e .`；源码目录是否仍然存在；当前 Python/pip 是否来自同一环境；`pip check` 是否报冲突 |
| NPU 不可用或算子初始化失败 | `npu-smi info`、CANN 环境变量、容器设备映射、CPU 版 torch 与 TorchNPU/CANN 配套关系 |
| 模型加载失败或权重缺失 | `MODEL` 是否为完整原始模型目录；tokenizer、config、全部权重分片及索引是否配套 |
| 数据集下载失败 | 网络访问和 Hugging Face 缓存；`data_dir` 不能替代原始数据集下载 |
| 找不到 Attention 校准输入 | Attention 提取是否完整；检查 `block_*_attn_in.pkl` 是否齐全；PTQ 是否读了正确的 `attn-linear` 目录 |
| PTQ 没有重新训练而直接跳过 | 目标参数文件已存在；更换新的实验目录，避免混用旧参数 |
| 显存不足 | 确认 `granularity=block`；PTQ 可先减小 `cali_bsz`；修改序列长度或校准样本数后需重新提取数据并记录口径 |
| BF16 模式拒绝位宽配置 | 基线使用 `bf16.yaml`，不要使用 `w4a4.yaml` |
| 量化 PPL 异常或缺少参数 | 按层类型检查 `layer_*_linear_attn.pt`、`layer_*_self_attn.pt` 和 32 层 MLP 参数，以及模型、算法、dtype、位宽和目标的一致性 |
| 部署时提示缺少量化目标或类型 | Blockwise 需要 `--quant_target` 和 `--quant_dtype`。按 JSON 导出时请显式指定 `--granularity tensor` |
| Tensorwise 部署提示缺少 `--source_config` 或源规则校验失败 | Tensorwise Deploy 必须显式传入匹配的 `--source_config` JSON，并与结构化的 `--quant_layers_config` JSON 配套使用 |

更多问题见 [问题排查](../07_troubleshooting/01_troubleshooting.md)。

## 10. 其他模型样例

除本文的 Qwen3.5-9B 示例外，还可以参考 [DeepSeekV4-Flash Walkthrough](../../../../examples/models/deepseekv4/DeepSeekV4-Flash-Walkthrough.md)，了解其他模型的量化流程和适配方式。

# Deployment Export

<!-- md-trans-meta sourceCommit=1707f029528e6ee9f7da34165d994a5e34c909a5 translatedAt=2026-12-08T03:07:55.288Z pushedAt=2026-12-21T10:26:27.369Z nl=2 -->

This document describes how to export an AMCT LLM checkpoint to a deployment directory. Deploy is responsible for weight conversion and file verification; model loading and actual inference must be completed in the target runtime.

## Preparation Before Deployment

### Position of Deploy in the Quantization Workflow

Deploy is usually positioned after quantization evaluation:

```text
Prepare the BF16 model
  ↓
Evaluate the BF16 baseline
  ↓
(Optional) Extract calibration data and perform PTQ
  ↓
Evaluate the quantization result
  ↓
Deploy exports the deployment weight
  ↓
The downstream runtime loads and evaluates it
```

The Deploy command uses the model checkpoint, model name, deployment platform, and module selection JSON to generate the deployment directory.

### Basic Command

```bash
python -m amct_pytorch.deploy \
  --model /data/qwen3_6-bf16 \
  --model_name qwen3_6 \
  --granularity tensor \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6/qwen3_6_w8a8_int.json \
  --deploy_platform A3 \
  --output_dir /data/qwen3_6-a3-w8a8
```

Common parameters are as follows:

| Parameter | Description |
|---|---|
| `--model` | Local model directory. The directory should contain `config.json` and safetensors weights; tokenizer files are usually also required. |
| `--model_name` | Model name registered in AMCT, for example `qwen3_6`, `qwen3_6_moe`, `deepseek_v4`, `deepseek_v4_1`. |
| `--granularity tensor` | The Deploy command uses tensor granularity and must be passed in explicitly. |
| `--quant_layers_config` | Module selection JSON, which is required. The JSON declares the modules to be quantized, the dtype, and the bit width. |
| `--deploy_platform` | `A3` or `ascend950`. If not specified, the common path is checked against A3 by default. It is recommended to specify it explicitly for DeepSeek deployment. |
| `--output_dir` | Export directory. It must be a new or empty directory and must not overlap with the source directory. |
| `--trust_remote_code` | Whether Transformers is allowed to load remote model code. It is disabled by default; enable it only when custom model code is required. |

The structured tensor JSON defines both module selection and bit width configuration, so it is usually unnecessary to also pass in `--quant_target`, `--bit_config`, or `--quant_dtype`.

### Model and Directory Requirements

Confirm the following before use:

- The source directory is an unquantized, unrotated BF16 checkpoint. The common path does not accept directories that already carry quantization declarations or rotated weights.
- The weights use the safetensors format, either as a single `model.safetensors` file or as a multi-shard checkpoint with `model.safetensors.index.json`.
- The output directory is separate from the source directory and is empty.
- The module names in the JSON match the actual tensor keys of the checkpoint, including the model prefix and case sensitivity.

DeepSeek V4/V4.1 has dedicated source weight processing logic and can handle specific official FP8 sources; this does not mean that any low-bit-width checkpoint can be used directly as Deploy input.

## Tensorwise Export

### Export Workflow

When `--granularity tensor` is used, the export workflow is as follows:

```mermaid
flowchart TD
    A[Prepare the model and JSON] --> B[Check parameters, platform, and directory]
    B --> C[Read the checkpoint weight index]
    C --> D[Select modules according to the JSON]
    D --> E[Convert weights shard by shard]
    E --> F[Generate the deployment description and index]
    F --> G[Perform artifact verification]
    G --> H[Hand over to the downstream runtime for loading and evaluation]
```

During export, the following operations are performed:

1. Check the source directory, output directory, and weight shards.
2. Select the modules to be converted according to the JSON, and check whether the model supports these modules.
3. Read the weights by safetensors shard. The selected weights are converted to the deployment format, while other weights are retained as floating-point or processed according to the model adaptation rules.
4. Write out the quantization description, weight index, and configuration file.
5. Re-read the export result and check whether the files, tensor names, dtypes, shapes, scales, and index are consistent.

If the check fails, Deploy generates a failure report and throws an exception; it does not automatically repair the artifacts.

### Configuration JSON

Example:

```json
{
  "quant_layers": [
    {
      "pattern": "model.language_model.layers.*.mlp.gate_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    },
    {
      "pattern": "model.language_model.layers.*.mlp.up_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    },
    {
      "pattern": "model.language_model.layers.*.mlp.down_proj",
      "quant_dtype": "int",
      "w_bits": 8,
      "a_bits": 8
    }
  ],
  "ignore_layers": [
    "model.language_model.embed_tokens",
    "model.language_model.norm",
    "lm_head",
    "mtp.layers.*"
  ]
}
```

Field description:

| Field | Description |
|---|---|
| `quant_layers` | Rules for the modules to be quantized. It cannot be empty. Tensor Deploy uses structured object rules. |
| `pattern` | Case-sensitive module glob, for example `model.layers.*.mlp.gate_proj`. Do not add the `.weight` suffix. |
| `quant_dtype` | Supports `int`, `mxfp`, and `hifp`. Whether it is ultimately available also depends on the platform and the model adapter. |
| `w_bits` | Weight bit width. Currently only 8 is supported. |
| `a_bits` | Activation bit width. Currently only 8 is supported. |
| `ignore_layers` | Modules explicitly excluded, with higher priority than `quant_layers`. It can be used to exclude embedding, output head, and MTP modules. |

Configuration rules:

- All quantization rules must use the same complete solution. Different dtype or bit width solutions cannot be mixed in a single export.
- Each quantization rule should hit at least one real module; zero hits cause an error. A zero-hit ignore rule only produces a warning.
- A module cannot be hit by multiple non-ignored quantization rules at the same time.
- After ignoring, at least one module must remain.
- The model adapter may require group selection, for example complete QKV, QKVO, MLP projection, or all MoE experts.
- MTP modules cannot be quantized by general Deploy and should usually be added to `ignore_layers`.

### Common Deployment Solutions

| Solution | Platform | Main Output | Applicability |
|---|---|---|---|
| `int/W8A8` | A3, `ascend950` | INT8 weight, BF16 scale, and zero offset | The most general integer solution at present. |
| `mxfp/W8A8` | `ascend950` | FP8 E4M3 weight, UINT8 grouped scale | The input dimension must satisfy 32-column grouping. |
| `hifp/W8A8` | `ascend950` | UINT8 HiFloat8 weight, FP32 scale | Requires the model adapter to provide the corresponding HiFloat8 export capability. |

Only one solution is selected per export. Platform support for a solution does not mean that every model supports that solution: DeepSeek V4/V4.1 has additional limitations on the available dtypes.

The logical input dimension of MXFP must be divisible by 32. The INT scale must be a finite positive number and the offset must be all zeros; MXFP and HiFloat8 do not generate an offset.

### Model Adaptation Scope

The following adaptation relationships can be confirmed in the current source code:

| Model | Deployment Selection Characteristics |
|---|---|
| Qwen3.6 dense | Supports partial projections of MLP, full attention, and linear attention; some modules require group selection. |
| Qwen3.6 MoE | Supports routed experts and attention; usually requires all experts and related projections of the same layer to be selected together. |
| DeepSeek V4/V4.1 | Uses dedicated source weight processing and tensor converter; the supported scope is jointly limited by the platform, source format, and `quant_dtype`. |

The JSON file must match the model name, checkpoint prefix, and target platform. The current examples are organized by model directory, for example:

```text
amct_pytorch/configs/deploy/qwen/qwen3_6/
amct_pytorch/configs/deploy/qwen/qwen3_6_moe/
amct_pytorch/configs/deploy/deepseek/deepseekv4/
amct_pytorch/configs/deploy/deepseek/deepseek4_1/
```

The example file name only indicates the configuration intent and cannot replace the actual compatibility check.

### MoE and Special Sources

Standard packed MoE weights can be expanded into per-expert `gate_proj`, `up_proj`, and `down_proj`, provided that the checkpoint layout and the number of experts in the config conform to the convention. Other MoE layouts require dedicated handling by the model adapter.

For ordinary BF16 checkpoints, the common path requires the selected weight to be a non-empty two-dimensional BF16 tensor. DeepSeek V4/V4.1 can read the scale of a specific source format, first restore the source weight, and then write out the target quantization format; it fails when the matching scale is missing or the shape does not match.

HiFloat8 requires native `torch_npu` support. The general `hifp` dtype currently has no general 8-bit `export_deploy()` implementation, so it cannot be assumed that all models support HiFloat8 merely because the JSON and platform checks pass.

## Output Artifacts

### Directory Example

```text
<output_dir>/
├── config.json
├── model.safetensors or multiple source shards
├── model.safetensors.index.json
├── quant_model_description.json
├── deployment_validation.json
├── tokenizer.json / tokenizer_config.json
└── Other support files
```

Tensorwise export usually reuses the source shard file names.

### File Functions

| File | Description |
|---|---|
| `*.safetensors` | Stores the actual deployment tensors. Selected modules contain the quantized weight and the required scale; unselected modules usually remain floating-point. |
| `model.safetensors.index.json` | Records which shard each tensor belongs to and updates `metadata.total_size`. |
| `config.json` | Stores the model structure and the configuration required by the downstream runtime. The refresh method may differ between adapters. |
| `quant_model_description.json` | Describes whether each tensor is `FLOAT` or which quantization type it uses, for example `W8A8_DYNAMIC`, `W8A8_MXFP8`, `W8A8_HIFP8`. |
| `deployment_validation.json` | Stores the static verification result, statistics, and error details on the Deploy side. |
| tokenizer and other support files | Copied from the source directory for downstream loading and inference. |

### Precautions for `config.json`

The configuration refresh method may differ between models:

- Some Qwen tensor exports retain the source `config.json`, and the quantization description is mainly recorded in `quant_model_description.json`.
- The DeepSeek adapter updates the configuration according to the INT or HiFloat8 path.
- Whether Transformers, vLLM, or other downstream frameworks can load it depends on the runtime version and the corresponding plugin, and must be verified in the target environment.

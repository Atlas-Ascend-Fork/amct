# AMCT Generic Weight Format Conversion Paths and Fast Paths

English | [简体中文](./format_conversion_paths.md)

This document summarizes the registered conversion edges, the BFS shortest-path reachability matrix, and the admission and fallback rules for 0-hop raw-code passthrough and 1-hop fast direct conversions in AMCT's generic per-weight format conversion engine. For the end-to-end Tensorwise deployment pipeline, see [AMCT Generic Weight Format Conversion and Tensorwise Deployment Overview](generic_weight_conversion_and_tensorwise_deploy_en.md). For declarative source format specifications and parsing, see [`source_config.json` and `ConfigSourceLayout` Guide](source_config_guide_en.md).

![Generic Weight Format Conversion Directed Graph](figures/format-conversion-graph.svg)

## Global Shape and Format Constraints

The following constraints are enforced uniformly during planning (`shortest_weight_path()` / `plan_weight_conversion()`). Any violation raises an error immediately and is not repeated in the tables below:

- **MXFP targets (`MXFP8` / `MXFP4`)**: The logical input column width must satisfy `cols % 32 == 0` (applies to all fast direct and requantization edges targeting MXFP).
- **INT4 target**: The logical output row count must satisfy `rows % 2 == 0` (AMCT INT4 packs pairs of output rows).
- **INT8 / INT4 / HiFP8 direction**: Currently supported as conversion targets only, not as source formats.
- **Same-format 0-hop passthrough**: Any identical source and target format (including `Block FP8 -> Block FP8`, `NVFP4 -> NVFP4`, etc.) takes a `0-hop` raw-code passthrough with no conversion edges.
- **FP32 source**: Currently has no outgoing edges and only supports `FP32 -> FP32` 0-hop preservation.

---

## 1. Registered Conversion Edges

The conversion graph is statically registered in [weight_conversion_graph.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py). The planner uses BFS to select the shortest sequence of edges that satisfies both source format and shape constraints:

| Edge ID | Source -> Target | Category | Admission Criteria | Implementation / Reused Interface |
| --- | --- | --- | --- | --- |
| `block_fp8_to_mxfp8` | `Block FP8 -> MXFP8` | **Fast direct** | `F8_E4M3`, `UE8M0` multiplicative scale, `plain`, `bk % 32 == 0` | [convert_block_fp8_to_mxfp8()](../../amct_pytorch/common/models/llm/common/deployment/weight_direct_conversion.py) (preserve FP8 codes + replicate scales) |
| `mxfp4_to_mxfp8` | `MXFP4 -> MXFP8` | **Fast direct** | Standard `MXFP4` source | [convert_mxfp4_to_mxfp8()](../../amct_pytorch/common/models/llm/common/deployment/weight_direct_conversion.py) (exact E2M1 widening + reuse scales) |
| `mxfp4_to_fp32` | `MXFP4 -> FP32` | Dequantization (1-hop direct) | Standard `MXFP4` source (1-hop direct to `FP32` only, never chained; used for DeepSeek HiFP8 unselected MXFP4 experts exported as FP32) | [dequantize_weight()](../../amct_pytorch/common/models/llm/common/deployment/weight_dequantization.py) (`dtype=torch.float32`) |
| `to_bf16` | `block_fp8 / mxfp4 / mxfp8 / nvfp4 -> BF16` | Dequantization | Source is one of the 4 low-precision formats above | [dequantize_weight()](../../amct_pytorch/common/models/llm/common/deployment/weight_dequantization.py) (unified FP32 decode/scale to BF16) |
| `bf16_to_mxfp4` | `BF16 -> MXFP4` | Requantization | `BF16` source | [QuantDequantMx(bits=4).export_deploy()](../../amct_pytorch/quantization/dtypes/mxfp.py) |
| `bf16_to_mxfp8` | `BF16 -> MXFP8` | Requantization | `BF16` source | [QuantDequantMx(bits=8).export_deploy()](../../amct_pytorch/quantization/dtypes/mxfp.py) |
| `bf16_to_int8` | `BF16 -> INT8` | Requantization | `BF16` source | [QuantDequantInt(bits=8).export_deploy()](../../amct_pytorch/quantization/dtypes/int.py) + [adapt_payload()](../../amct_pytorch/common/models/llm/common/deployment/deploy_export.py) |
| `bf16_to_int4` | `BF16 -> INT4` | Requantization | `BF16` source | [QuantDequantInt(bits=4).export_deploy()](../../amct_pytorch/quantization/dtypes/int.py) |
| `bf16_to_hifp8` | `BF16 -> HiFP8` | Requantization | `BF16` source (requires native `torch_npu.hifloat8`) | [hif8_pack()](../../amct_pytorch/quantization/dtypes/hifp_impl.py) |

---

## 2. Reachable Source -> Target Conversion Matrix (BFS Shortest Path)

> - **Notation**: `0-hop` denotes same-format raw-code passthrough (`steps = ()`); `—` denotes no reachable path; `A -> B` denotes a 2-hop sequence `("A", "B")`. Targets `MXFP8` / `MXFP4` and `INT4` must satisfy the alignment constraints above.
> - **Notes**: `Block FP8 (UE8M0)` refers to snapshots satisfying `E4M3` + `UE8M0` multiplicative scaling + `bk % 32 == 0` (e.g., DeepSeek-V4.1-Flash `32×32`, DeepSeek-V4-Flash/Pro `128×128`). Floating-point scales (e.g., GLM-5.3 F32 `.weight_scale_inv`) or block widths not divisible by 32 fall under `Block FP8 (float/unaligned)`. `INT8` / `INT4` / `HiFP8` are output-only targets and do not appear as source rows.

| Source \ Target | `BF16` | `FP32` | `MXFP8` | `MXFP4` | `INT8` | `INT4` | `HiFP8` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`BF16`** | `0-hop` | — | `bf16_to_mxfp8` | `bf16_to_mxfp4` | `bf16_to_int8` | `bf16_to_int4` | `bf16_to_hifp8` |
| **`FP32`** | — | `0-hop` | — | — | — | — | — |
| **`Block FP8 (UE8M0)`** | `to_bf16` | — | **`block_fp8_to_mxfp8`** | `to_bf16 -> bf16_to_mxfp4` | `to_bf16 -> bf16_to_int8` | `to_bf16 -> bf16_to_int4` | `to_bf16 -> bf16_to_hifp8` |
| **`Block FP8 (float/unaligned)`** | `to_bf16` | — | `to_bf16 -> bf16_to_mxfp8` | `to_bf16 -> bf16_to_mxfp4` | `to_bf16 -> bf16_to_int8` | `to_bf16 -> bf16_to_int4` | `to_bf16 -> bf16_to_hifp8` |
| **`MXFP4`** | `to_bf16` | `mxfp4_to_fp32` | **`mxfp4_to_mxfp8`** | `0-hop` | `to_bf16 -> bf16_to_int8` | `to_bf16 -> bf16_to_int4` | `to_bf16 -> bf16_to_hifp8` |
| **`MXFP8`** | `to_bf16` | — | `0-hop` | `to_bf16 -> bf16_to_mxfp4` | `to_bf16 -> bf16_to_int8` | `to_bf16 -> bf16_to_int4` | `to_bf16 -> bf16_to_hifp8` |
| **`NVFP4`** | `to_bf16` | — | `to_bf16 -> bf16_to_mxfp8` | `to_bf16 -> bf16_to_mxfp4` | `to_bf16 -> bf16_to_int8` | `to_bf16 -> bf16_to_int4` | `to_bf16 -> bf16_to_hifp8` |

### DeepSeek-V4.1 Engram Embedding

The FP8 table `layers.*.engram.embed.weight` shares one UE8M0 scale per 32 consecutive elements along each row: a weight of shape `(R, C)` pairs with a `.scale` tensor of shape `(R, C/32)`. `ConfigSourceLayout` (via `source_config.json`) declares it as standard `MXFP8`, while attention projections retain their configured `32×32` block format. Engram embeddings are excluded from target quantization; during export they go through `to_bf16`, consuming their source scale, preserving their original weight key, and recording `FLOAT` in `quant_model_description.json`. Native BF16 tables are preserved directly.

Generic `to_bf16` chunks large tables along complete block rows, processing at most ~16.78M padded logical elements per chunk (at least one full block row) so that a single dense FP32 intermediate stays within ~64 MiB. This budget does not include the final BF16 weight or other tensors in the same shard, so writing a complete shard still requires sufficient host RAM.

## 3. Fast Conversion Paths

Generic conversion prioritizes fast paths that **skip dequantization and requantization**, avoiding double-rounding error and significantly reducing compute cost.

### 1. 0-Hop Raw-Code Passthrough (`steps = ()`)

Whole-model deployment resolves JSON layer selection first. Unselected identity weights (2-D BF16/FP32 weights keeping their original key and shape with no slicing or auxiliary references) are merged directly into the passthrough set and copied per physical shard without creating 0-hop jobs. Shard writing uses `plan.passthrough_map` returned by `attach_weight_conversion_jobs()`, since the pre-selection map does not yet include those weights. Packed expert slicing and controller renaming still execute as 0-hop jobs.

- **Trigger**: `source_format == target_format` (all `WeightFormat` fields match) and not explicitly forced into requantization by the model adapter (for example, `requantize_formats=(MXFP8,)` intentionally routes through `to_bf16 -> bf16_to_mxfp8` to satisfy downstream repacking requirements).
- **Behavior**: Skips numerical conversion edges, reads raw slices via `TensorRef`, normalizes storage containers as needed (viewing MXFP4 `I8/U8` as `U8`, validating that MXFP4/MXFP8 `UE8M0` scales contain no reserved `0xff` code and outputting `U8`), and validates output dtype and shape against the contract.
- **Typical cases**: `BF16 -> BF16`, `FP32 -> FP32`, `MXFP4 -> MXFP4` (e.g., Kimi-K3 native routed experts), `MXFP8 -> MXFP8`.

### 2. Fast Path 1: `block_fp8_to_mxfp8` (Replicate Scale, Preserve FP8 Codes)

- **Applicable route**: Native UE8M0 `Block FP8` (such as DeepSeek-V4.1-Flash `32×32` or DeepSeek-V4-Flash/Pro `128×128` attention/FFN weights) directly to `MXFP8`.
- **Lossless rationale**: Both source and target use `F8_E4M3` element encoding and `UE8M0` multiplicative scaling. When `bk % 32 == 0`, each target `1×32` group lies strictly within a single source `br×bk` block and can inherit that block's exponent code directly without dequantization or scale recomputation.
- **Steps**: Validate no `0xff` in `UE8M0` -> repeat `block_scale` `br` times along rows and `bk // 32` times along columns, cropping to `(R, C/32)` for tail blocks -> pass `F8_E4M3` weight codes through untouched.
- **Automatic fallback**: If the source uses floating-point scales, non-multiplicative scaling, or `bk % 32 != 0` (e.g., `32×48`), `_can_duplicate_fp8_scale()` returns `False` and BFS automatically falls back to `to_bf16 -> bf16_to_mxfp8`.

### 3. Fast Path 2: `mxfp4_to_mxfp8` (Exact Widening, Reuse UE8M0 Scale)

- **Applicable route**: Native `MXFP4` (such as DeepSeek-V4.1-Flash routed experts) directly to `MXFP8`.
- **Lossless rationale**: Both formats share `(1, 32)` group geometry and `UE8M0` scales. All 16 E2M1 representable values (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) are exactly representable in `F8_E4M3`, yielding bit-identical dequantized FP32 values and preserving `-0.0` sign bits.
- **Steps**: Unpack to FP32 via `unpack_mxfloat4_to_fp32()` -> cast to `torch.float8_e4m3fn` -> validate and reuse the source `UE8M0` `block_scale`.
- **Comparison**: `NVFP4` (`1×16` blocks, E4M3 local scales + outer `amax / denominator`) is incompatible in both geometry and scaling semantics, so it must route through `to_bf16 -> bf16_to_mxfp8`.

---

## 4. Output Tensor Contracts and Uncovered Boundaries

For a logical weight of shape `(R, C)`, each target format defines the following output contract:

| Target Format | Output Tensors (Key Suffix · dtype · shape) | Batch `QuantSpec` |
| --- | --- | --- |
| **`BF16` / `FP32`** | `.weight` · `BF16` / `F32` · `(R, C)` | Unselected default fallback (`FP32` stays `FP32`; others fall back to `BF16`) |
| **`MXFP8`** | `.weight` · `F8_E4M3` · `(R, C)`<br/>`.weight_scale` · `U8` · `(R, C/32)` | `QuantSpec("mxfp", 8, 8)` |
| **`MXFP4`** | `.weight` · `U8` · `(R, C/2)`<br/>`.weight_scale` · `U8` · `(R, C/32)` | `QuantSpec("mxfp", 4, 8)` / `QuantSpec("mxfp", 4, 4)` |
| **`INT8`** | `.weight` · `I8` · `(R, C)`<br/>`.weight_scale` · `BF16` · `(R, 1)`<br/>`.weight_offset` · `BF16` · `(R, 1)` | `QuantSpec("int", 8, 8)` (aligned with `W8A8_DYNAMIC`) |
| **`INT4`** | `.weight` · `I8` · `(R/2, C)`<br/>`.weight_scale` · `U64` · `(R, 1)`<br/>`.weight_bias` · `F32` · `(R,)` | `QuantSpec("int", 4, *)` (single-weight API only; `int/W4` not yet registered in `QUANT_SCHEMES`) |
| **`HiFP8`** | `.weight` · `U8` · `(R, C)`<br/>`.weight_scale` · `F32` · `(R, 1)` | `QuantSpec("hifp", 8, 8)` (aligned with `W8A8_HIFP8`; target-only) |

Currently uncovered scope:

- Outgoing quantization edges from `FP32` weights (0-hop `FP32` preservation is supported when unselected; direct conversion/rounding policies when selected are not yet defined).
- `FP16` source/target formats, `HiFP8` source dequantization, and edges targeting `NVFP4` or `Block FP8`.

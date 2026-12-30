# AMCT Generic Weight Format Conversion and Tensorwise Low-Precision Deployment Overview

English | [简体中文](./generic_weight_conversion_and_tensorwise_deploy.md)

> This document presents an architectural overview of AMCT's unified Tensorwise low-precision deployment pipeline: **declarative source parsing (`--source_config` + `ConfigSourceLayout`) -> model-agnostic `Generic Conversion Graph` -> unified sharded orchestration and static self-validation (`LlmDeployWorkflow` + `ShardWriter`)**.
>
> Companion references:
>
> - Conversion edges, BFS reachability matrix, and fast paths: [Generic Weight Format Conversion Paths and Fast Paths](format_conversion_paths_en.md)
> - Declarative source schema, official template reuse, and verified model matrix: [`source_config.json` and `ConfigSourceLayout` Design and Authoring Guide](source_config_guide_en.md)

---

## 1. Background and Overview

### 1.1 Core Challenge

With rapid evolution across open-source LLMs and multiple generations of Ascend NPU hardware, low-precision weight deployment faces a classic **$M \times N$ combinatorial explosion**:

- **Source side ($M$ heterogeneous model families and native formats)**: Models differ not only in module naming and architecture (MLA / GQA / Linear Attention / Engram / MTP), but also in physical storage and native precision—ranging from standard 2-D `BF16` (`GLM-5.2`, `HY V3`, `Qwen3/3.5/3.6`) and 3-D contiguous packed Gated-MoE experts (`Qwen3.5/3.6/4 MoE`) to native `Block FP8` (`DeepSeek-V4/V4.1` UE8M0 block scaling, `GLM-5.3-Flash` F32 float block scaling), `MXFP4` (`DeepSeek-V4/V4.1` routed experts, `Kimi-K3` `compressed-tensors` `.weight_packed`), and 3-D interleaved `NVFP4 / MXFP8` (`Inkling-2-Mini`).
- **Target side ($N$ Ascend NPU generations and deployment formats)**: Each hardware generation targets distinct low-precision operators and ABIs—**Ascend A3** focuses on `INT8` (and future `INT4`), while **Ascend950** supports `INT8` (and future `INT4`), `MXFP8`, `MXFP4`, `HiFloat8` (`W8A8_HIFP8`), and mixed-precision deployment.

Re-implementing shard traversal, cross-shard scale lookup, decoding/quantization, and validation inside each model adapter quickly devolves into an unmaintainable $M \times N$ siloed codebase.

### 1.2 Core Design: $M \times N \rightarrow M + N$

AMCT decomposes Tensorwise low-precision deployment into three orthogonal layers, reducing $M \times N$ pairwise adaptation to $M + N$:

1. **Declarative source layout layer (`--source_config` + `ConfigSourceLayout`)**: Describes a model family's physical storage (naming, expert slicing, cross-shard auxiliary tensors, numerical format metadata) in static v1 JSON and translates it into a standard logical weight view, eliminating per-model Python Layout classes and custom conversion code.
2. **Generic Conversion Graph**: A pure numerical abstraction concerned only with converting from one `WeightFormat` to another, completely agnostic to model architecture and sharding.
3. **Unified deployment orchestration and shard writing (`LlmDeployWorkflow` + `ShardWriter`)**: Centralizes argument/directory checks, JSON layer selection, model grouping constraints, two-stage non-target passthrough, streaming shard writing, source metadata cleanup, and static artifact validation.

![AMCT Generic Weight Format Conversion and Tensorwise Deployment Overview](figures/generic-conversion-overview.svg)

### 1.3 Current Capabilities and Verified Results

All Tensorwise models in the repository are now unified onto the single **`--source_config` + `ConfigSourceLayout` + Generic Conversion** main path and verified end-to-end on Ascend950 hardware:

- **Coverage and byte-level parity**: Verified across Qwen3 / Qwen3.5 / Qwen3.6 (Dense & MoE), HY V3 (557 GiB / 99 shards), GLM-5.3-Flash (`128×128` F32 Block FP8), Inkling-2-Mini (interleaved NVFP4 + MXFP8 + whole-model BF16 dequantization), and DeepSeek-V4 / V4.1 (UE8M0 Block FP8 + MXFP4 + MXFP8 Engram), totaling **10 real LLM snapshots, 21 CPU quantization schemes, and 660 shard pairs / 1,253,790 tensors** with **0 mismatches** in cross-version per-shard A/B comparison and 100% passing static validation (see [Verified Models and `source_config.json` Matrix](source_config_guide_en.md#verified-models-and-source_configjson-matrix)).
- **End-to-end vLLM-Ascend serving and accuracy closure**: Using weights exported purely on CPU through the unified path, 4 representative models passed four-gate `vllm-ascend` serving checks and full 500-problem `MATH-500` evaluation on Ascend950DT—**Qwen3.6-35B-A3B** (`98.00%`), **HY V3 295B** (`96.80%`), **DeepSeek-V4-Flash-0731** (`94.80%`, DSpark + FP8 KV), and **DeepSeek-V4.1-Flash-1017 552B** (`97.00%`, DP8/TP1/EP8 + Engram CPU Offload + DSpark + Thinking)—matching or slightly exceeding legacy and BF16 baselines (see [End-to-End vLLM-Ascend Serving and Accuracy Summary](source_config_guide_en.md#end-to-end-vllm-ascend-serving-and-accuracy-summary-ascend950dt)).
- **Performance and memory efficiency**: Enabled by fast direct edges, bounded shard handle caching, and chunked dequantization, DeepSeek-V4.1 cumulative shard conversion time dropped from `3,168s` to `559s` (**5.6× speedup**), and GLM-5.3-Flash peak RSS dropped by **24%**.

### 1.4 Quickstart: Conversion Command Examples

The unified CLI requires both **`--source_config`** (source checkpoint layout and format) and **`--quant_layers_config`** (target layer selection and quantization scheme). INT8, MXFP, and BF16 exports all support `--device cpu` with zero NPU HBM usage:

```bash
# Example 1: Standard BF16 3-D Packed MoE (direct reuse of common template) -> INT8 W8A8
python3 -m amct_pytorch.deploy \
  --model /path/to/Qwen3.6-35B-A3B \
  --model_name qwen3_6_moe \
  --device cpu \
  --granularity tensor \
  --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6_moe/qwen3_6_moe_w8a8_int.json \
  --output_dir outputs/qwen36-w8a8-int

# Example 2: Native low-precision model (Block FP8 + MXFP4 + MXFP8 Engram) -> Attn W8A8 + MoE W4A4 MXFP mixed
python3 -m amct_pytorch.deploy \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --model_name deepseek_v4_1 \
  --device cpu \
  --granularity tensor \
  --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json \
  --quant_layers_config amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_attn_w8a8_moe_w4a4_mxfp.json \
  --output_dir outputs/deepseek-v41-mxfp-mixed
```

After export completes, check that `<output_dir>/deployment_validation.json` reports `"status": "passed"` to confirm shards, index, dtype/shape contracts, and metadata cleanup all passed. For standard 2-D BF16 models (including `Qwen3` Dense and `Hy3` standalone-expert MoE), simply pass `--source_config amct_pytorch/configs/deploy/common/source_standard_bf16.json`.

---

## 2. Generic Format Conversion — Single Linear Layer View

Once sharding and naming differences are stripped away, every logical linear weight solves the same pure numerical problem: **given a source format, logical shape `(R, C)`, and target format, how can we convert with minimal distortion and compute overhead?**

### 2.1 Core Graph Abstraction

Generic conversion models this as a **directed graph search problem** (`Generic Conversion Graph`, defined in [weight_conversion_graph.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_graph.py)):

- **Node = `WeightFormat`**: Fully describes element encoding, block geometry, scale encoding, packing, and scaling semantics rather than collapsing formats to a bare storage dtype (`U8` / `F8_E4M3`).
- **Directed Edge = `ConversionEdge`**: Declares an admission predicate `accepts(source_format, shape)` and a transform function `execute(payload, source_format, shape)`.
- **Planning = BFS shortest path**: `shortest_weight_path(source, target, shape)` finds the shortest valid sequence of edges and records it in `WeightConversionJob.steps: tuple[str, ...]`.
- **Execution = sequential pipeline**: `execute_weight_conversion()` loads the raw `WeightPayload` via `TensorRef`, applies each edge in `job.steps`, and validates every output tensor's key, dtype, and shape against `job.output`.

#### Example: Multiple Targets for the Same Weight

Consider `layers.0.attn.wq_a.weight` from DeepSeek-V4.1 (logical shape `[1280, 5120]`, source format `Block FP8 · 32×32 · UE8M0`):

- **Target `MXFP8` (`QuantSpec("mxfp", 8, 8)`)**: Satisfies `block_fp8_to_mxfp8` (`E4M3` + `UE8M0` + `bk % 32 == 0`). BFS picks the **1-hop lossless direct path** `("block_fp8_to_mxfp8",)`, preserving FP8 codes and replicating exponent scales with zero dequantization loss.
- **Target `INT8` (`QuantSpec("int", 8, 8)`)**: No direct edge exists; BFS automatically plans the **2-hop path** `("to_bf16", "bf16_to_int8")` through the `BF16` hub, emitting `.weight`, `.weight_scale`, and `.weight_offset`.
- **For `GLM-5.3-Flash` `Block FP8` (F32 float scale) -> `MXFP8`**: Fails the `UE8M0` predicate (`accepts()` returns `False`), so BFS automatically falls back to `("to_bf16", "bf16_to_mxfp8")`.

### 2.2 Key Design Points and Path Reference

- **`BF16` hub plus lossless fast paths**: Using `BF16` as the central hub reduces $S$ source formats and $T$ target formats to $S + T$ base edges, augmented by two lossless direct edges (`block_fp8_to_mxfp8`, `mxfp4_to_mxfp8`) and default 0-hop raw-code passthrough (`steps == ()`) for identical formats.
- **Model-agnostic design**: Every edge function takes only `(WeightPayload, WeightFormat, logical_shape)` with zero awareness of model names, prefixes, shards, or expert packing.
- **Single-weight edge vs. whole-model CLI boundary**: Having an edge in the single-weight graph does not automatically expose it in whole-model CLI deployment. For example, `bf16_to_int4` is implemented in the graph, while whole-model `int/W4` awaits `QUANT_SCHEMES` registration, validation contracts, and downstream ABI alignment.

> For the complete directed graph, registered edge table, BFS reachability matrix, lossless fast-path proofs, and output tensor contracts, see [Generic Weight Format Conversion Paths and Fast Paths](format_conversion_paths_en.md).

---

## 3. Declarative Source Parsing — `--source_config` + `ConfigSourceLayout`

While the conversion graph defines *how* numbers convert, **`--source_config` + `ConfigSourceLayout`** defines *where* each model's physical weights live, how they are sliced, and how their bytes are interpreted.

### 3.1 Core Idea and Data Structure Relationships

`ConfigSourceLayout` translates heterogeneous physical checkpoint tensors into standard `LogicalProjection` descriptors using static JSON rules.

In [weight_conversion_types.py](../../amct_pytorch/common/models/llm/common/deployment/weight_conversion_types.py), data structures strictly separate **planning-time static metadata** (immutable frozen dataclasses built solely from headers with zero weight memory) from **execution-time tensor payloads** (streamed and freed shard by shard):

![Core Data Structure Relationships for Tensorwise Deploy and Generic Conversion](figures/tensorwise_deploy_data_structures.svg)

### 3.2 Core Data Structures

| Data Structure | Phase | Responsibilities and Design Constraints |
| --- | --- | --- |
| **`TensorRef`** | Planning | Records physical `shard`, `key`, `storage_dtype`, `storage_shape`, and optional `selection`; computes sliced shape without reading tensor data. |
| **`WeightFormat`** | Planning | Fully specifies logical numerical/storage semantics (`kind`, `element_encoding`, `block_shape`, `scale_encoding`, `packing`, `scale_rule`); serves as a graph Node. |
| **`LogicalProjection`** | Planning | Candidate projection produced by source rules: canonical logical name, module role, primary/aux refs, optional expected shape, and conflict `problem`, decoupling discovery from strict validation. |
| **`WeightReadPlan`** | Planning | Validated read plan produced by `_read_plan()`: confirmed `source_format`, unpacked 2-D `logical_shape`, and non-empty primary/aux `TensorRef`s. |
| **`SourceCheckpointPlan`** | Planning | Aggregates `source_id`, valid `weights`, Stage-1 unconsumed physical passthrough headers (`passthrough_tensors`), and blocking `diagnostics`. |
| **`QuantSpec`** | Planning | Frozen `(quant_dtype, weight_bits, activation_bits)` tuple from `ResolvedDeployPlan.module_schemes`. |
| **`WeightConversionJob`** | Planning | Self-contained per-weight instruction binding `source`, `target_format`, `quant_spec`, ordered `steps`, and output contract `output`. |
| **`TensorOutput`** | Planning | Specifies final on-disk `key`, `dtype`, and stored `shape`, verified strictly after execution. |
| **`WeightPayload`** | Execution | Runtime carrier between edges (`weight: Tensor` + role-keyed `auxiliary` dict), free of model or path state. |
| **`ShardWriteResult`** | Execution | Post-write summary of `weight_map`, `quantized_modules`, and `tensor_bytes` used to verify plan parity and refresh the index. |

### 3.3 Replacing Per-Model Python Layouts with Declarative Configs

All hand-written per-model Python Layout classes and private conversion branches have been removed; every Tensorwise deployment model routes through explicit `--source_config` + [ConfigSourceLayout](../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py). The **7 official source configs** under [amct_pytorch/configs/deploy/](../../amct_pytorch/configs/deploy/) (2 common BF16 templates under `common/` and 5 model-specific `source_config.json` files) cover all three physical layout paradigms:

| Physical Layout Paradigm | Representative Official Configs | Covered Model Families |
| --- | --- | --- |
| **Paradigm 1 · Standalone 2-D weights (BF16 or native low-precision + cross-shard aux)** | `common/source_standard_bf16.json`, `glm/glm5_3/source_config.json`, `deepseek/deepseekv4/source_config.json`, `deepseek/deepseek4_1/source_config.json`, `kimi/kimi_k3/source_config.json` | `Qwen3/3.5/3.6` Dense, `HY V3`, `GLM-5.3-Flash`, `DeepSeek-V4 / V4.1`, `Kimi-K3` |
| **Paradigm 2 · 3-D contiguous packed Gated-MoE expansion** | `common/source_standard_bf16_packed_moe.json` | `Qwen3.5-35B-A3B`, `Qwen3.6-35B-A3B` |
| **Paradigm 3 · 3-D interleaved stacked experts + multi-level aux + supplemental shards** | `inkling/inkling2_mini/source_config.json` | `Inkling-2-Mini` (`NVFP4` / `MXFP8` + `mtp.safetensors`) |

> For the three-layer passthrough guards, complete v1 Schema, template reuse decision flow, and 10 common pitfalls, see [`source_config.json` and `ConfigSourceLayout` Design and Authoring Guide](source_config_guide_en.md).

### 3.4 Walkthrough Examples

#### Example A: Two Heterogeneous DeepSeek-V4.1 Layers (`source_config.json -> ConfigSourceLayout -> SourceCheckpointPlan`)

Using two representative layers from DeepSeek-V4.1, the example below illustrates header-only `TensorRef` discovery and `WeightReadPlan` resolution (continued in Section 4.1 for `deploy_plan` and `WeightConversionJobs`):

- **Layer 1 (Attention projection)**: `layers.0.attn.wq_a.weight` (`F8_E4M3`, `[1280, 5120]`) + `.scale` (`F8_E8M0`, `[40, 160]`);
- **Layer 2 (Routed expert projection)**: `layers.5.ffn.experts.0.w1.weight` (`I8` packed E2M1, `[2304, 2560]`) + `.scale` (`F8_E8M0`, `[2304, 160]`);
- **Non-target physical tensor**: `layers.0.attn_norm.weight` (1-D `BF16`, `[5120]`) to contrast passthrough routing.

![DeepSeek-V4.1 Two-Layer Source Parsing Walkthrough](figures/deepseek-v41-source-parsing-example.svg)

```python
from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
    ConfigSourceLayout,
)
from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import _read_plan
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP4,
    SourceCheckpointPlan,
    TensorRef,
    WeightFormat,
)

# 1) Declarative source_config rules (full config at amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json)
layout = ConfigSourceLayout(
    {
        "version": 1,
        "weights": [
            {
                "pattern": "layers.*.attn.wq_a.weight",
                "role": "attention.sliding",
                "format": {"type": "block_fp8", "block_shape": [32, 32], "scale_encoding": "UE8M0"},
                "aux": {"block_scale": "{module}.scale"},
            },
            {
                "pattern": "layers.*.ffn.experts.*.w1.weight",
                "role": "routed_experts",
                "format": "mxfp4",
                "aux": {"block_scale": "{module}.scale"},
            },
        ],
    }
)

# 2) _read_tensor_headers() builds physical TensorRefs from headers only (no weight loading)
tensors = {
    "layers.0.attn.wq_a.weight": TensorRef(
        "model-00003.safetensors", "layers.0.attn.wq_a.weight", "F8_E4M3", (1280, 5120)
    ),
    "layers.0.attn.wq_a.scale": TensorRef(
        "model-00003.safetensors", "layers.0.attn.wq_a.scale", "F8_E8M0", (40, 160)
    ),
    "layers.5.ffn.experts.0.w1.weight": TensorRef(
        "model-00008.safetensors", "layers.5.ffn.experts.0.w1.weight", "I8", (2304, 2560)
    ),
    "layers.5.ffn.experts.0.w1.scale": TensorRef(
        "model-00008.safetensors", "layers.5.ffn.experts.0.w1.scale", "F8_E8M0", (2304, 160)
    ),
    "layers.0.attn_norm.weight": TensorRef(
        "model-00003.safetensors", "layers.0.attn_norm.weight", "BF16", (5120,)
    ),
}

# 3) ConfigSourceLayout matches rules and pairs .scale -> LogicalProjection (1-D attn_norm skipped)
projections = list(layout.iter_full_projections({}, tensors))

# 4) Common _read_plan() validates dtype, unpacked logical shape, and scale grid -> WeightReadPlan
weights = {proj.logical_name: _read_plan(proj) for proj in projections}
source_checkpoint = SourceCheckpointPlan("demo-source-id", weights, diagnostics={})

attn_read = source_checkpoint.weights["layers.0.attn.wq_a.weight"]
assert attn_read.logical_shape == (1280, 5120)
assert attn_read.source_format == WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0")
assert attn_read.auxiliary["block_scale"].key == "layers.0.attn.wq_a.scale"

expert_read = source_checkpoint.weights["layers.5.ffn.experts.0.w1.weight"]
assert expert_read.logical_shape == (2304, 5120)  # low_nibble_first physical cols 2560 * 2
assert expert_read.source_format == MXFP4         # E2M1 · 1×32 · UE8M0 · low_nibble_first
assert expert_read.auxiliary["block_scale"].key == "layers.5.ffn.experts.0.w1.scale"
```

#### Example B: Declarative 3-D Packed Gated-MoE Expansion (`common/source_standard_bf16_packed_moe.json`)

In `Qwen3.5/3.6/4 MoE`, all routed experts in a layer are stacked into two 3-D `BF16` tensors: `*.mlp.experts.gate_up_proj` (`[E, 2*I, H]`) and `*.mlp.experts.down_proj` (`[E, H, I]`). Using `layout.expert_axis = 0` and `split = {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "contiguous"}` in [common/source_standard_bf16_packed_moe.json](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json), `ConfigSourceLayout` emits three sliced `LogicalProjection` entries per expert `e`:

- `...experts.{e}.gate_proj.weight` -> `selection=(e, slice(0, I), slice(None))`
- `...experts.{e}.up_proj.weight` -> `selection=(e, slice(I, None), slice(None))`
- `...experts.{e}.down_proj.weight` -> `selection=(e, slice(None), slice(None))`

Selected experts quantize their slices to the target format; **unselected experts still run a 0-hop `WeightConversionJob` to slice and rename into standalone 2-D `BF16` weights**, consuming the original 3-D physical keys so they never leak into `passthrough_map`.

#### Appendix: Unified Routing of Five Weight Categories in DeepSeek-V4.1

In a DeepSeek-V4.1 MXFP mixed-precision run, five heterogeneous tensor categories converge cleanly into the same Job / passthrough model:

| Example Module | Physical Storage & Aux | `ConfigSourceLayout` Output | Planned Execution Path & Output |
| --- | --- | --- | --- |
| `layers.0.attn.wq_a` | `F8_E4M3` + cross-shard `UE8M0` `.scale` (32×32) | `WeightReadPlan` (`Block FP8`) | Selected MXFP8 -> **`block_fp8_to_mxfp8`** (1-hop lossless fast path) |
| `layers.5.ffn.experts.0.w1` | `I8` packed E2M1 + `UE8M0` `.scale` (1×32) | `WeightReadPlan` (`MXFP4`) | Selected MXFP4 -> **`steps=()`** (0-hop raw passthrough); MXFP8 -> **`mxfp4_to_mxfp8`** |
| `mtp.0.ffn.experts.0.w1` | `MXFP4` (MTP ignored) | `WeightReadPlan` (`MXFP4`) | Unselected -> **`to_bf16`** (unpacked to BF16, consuming source `.scale`) |
| `layers.1.engram.embed` | `F8_E4M3` + `1×32` `UE8M0` `.scale` | `WeightReadPlan` (`MXFP8`) | Unselected -> **`to_bf16`** (chunked decode to BF16, marked `FLOAT`) |
| `layers.0.attn_norm.weight` | 1-D `BF16` | Skipped by rules, cleared by guards | Enters **`passthrough_map`**, copied verbatim under original key |

---

## 4. End-to-End Tensorwise Deploy Pipeline

### 4.1 Front-Door Validation and Four-Stage Execution Flow

In [LlmDeployWorkflow](../../amct_pytorch/workflows/llm_deploy.py), all Tensorwise deployments execute along one unified path. Before entering the four stages, centralized front-door checks validate inputs:

- **Unified argument & directory validation**: [prepare_deploy_args()](../../amct_pytorch/common/models/llm/common/deployment/deploy_selection.py) rejects the four PTQ-only arguments (`algos`, `attn_linear_param_dir`, `attn_cache_param_dir`, `moe_mlp_param_dir`) and unstructured rules, validates `--source_config` and `--quant_layers_config`, and `validate_deploy_output_dir()` guards output path safety before creating directories.
- **CPU export without NPU backend**: Under `--granularity tensor --device cpu`, `seed_everything(seed, cpu_only=True)` avoids NPU backend initialization so INT8 / MXFP / BF16 exports run cleanly on pure CPU hosts.

Conversion then runs in four stages:

![Four-Stage Tensorwise Deployment Execution Flow](figures/tensorwise-four-stage-flow.svg)

1. **Stage 1 · Header-only scan & three-layer guards**: Loads rules via `ConfigSourceLayout.from_json(source_config)` and runs `inspect_source_checkpoint()` to build `SourceCheckpointPlan` (`weights`, Stage-1 `passthrough_tensors`, `diagnostics`), failing fast on any diagnostic.
2. **Stage 2 · Layer selection & model constraints**: `build_logical_weight_map()` separates consumed primary/aux keys from passthrough keys; `build_tensor_deploy_plan()` and `validate_tensor_deploy_plan()` apply `--quant_layers_config` together with the model adapter's platform capability, candidate, fusion-group, and expert-group constraints to build `ResolvedDeployPlan`, locked to `_ConfiguredPlan` (path, SHA256, and source index).
3. **Stage 3 · Per-weight planning & two-stage passthrough routing**: `attach_weight_conversion_jobs()` and `_can_passthrough_weight()` partition tensors cleanly:
   - **Selected quantized weights** -> graph-planned `WeightConversionJob` (0/1/2 hops), tracked in `quantized_modules`;
   - **Unselected weights requiring slicing or decoding** (unselected packed experts, FP8/MXFP4/MTP/Engram) -> `WeightConversionJob` (0-hop slice/rename or `to_bf16`) emitting standalone BF16;
   - **Unselected identity 2-D `BF16` / `FP32` weights** (same key & shape, no slicing or aux) -> **Stage-2 passthrough** merged directly into `ResolvedDeployPlan.passthrough_tensors`, eliminating redundant 0-hop jobs;
   - **Non-target physical tensors** (Norm / Bias / Conv / Token Embedding / integer buffers) -> **Stage-1 passthrough** copied verbatim, while consumed source `.scale` keys are dropped.
4. **Stage 4 · Streaming shard writing & closed-loop validation**: `write_converted_shards()` processes shards in order, merges `passthrough_map`, and writes atomically; finalization asserts `quantized_modules == selected_modules`, writes `quant_model_description.json`, refreshes `model.safetensors.index.json` (with exact `total_size`), runs `strip_source_quantization_config()` across top-level and `text_config`, and invokes `validate_artifacts()` to emit `deployment_validation.json` (checking quantization contracts, passthrough header dtype/shape parity, and absence of reserved `0xFF` in `UE8M0` scales; succeeds only when `status == "passed"`).

#### Continuation of Section 3.4: From `quant_config.json` to `deploy_plan` and `WeightConversionJobs`

Continuing from the `source_checkpoint` built in Section 3.4, suppose the user supplies the following mixed-precision `quant_config.json`:

```json
{
  "quant_layers": [
    {"pattern": "layers.*.attn.wq_a", "quant_dtype": "mxfp", "w_bits": 8, "a_bits": 8},
    {"pattern": "layers.*.ffn.experts.*.w1", "quant_dtype": "mxfp", "w_bits": 4, "a_bits": 4}
  ],
  "ignore_layers": ["mtp.*"]
}
```

The workflow constructs `deploy_plan` and `weight_conversion_jobs` in four steps:

![DeepSeek-V4.1 Plan and WeightConversionJobs Walkthrough](figures/deepseek-v41-plan-jobs-example.svg)

```python
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    DeploySelection,
    QuantLayerRule,
    build_tensor_deploy_plan,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    QuantSpec,
    get_quant_scheme,
)
from amct_pytorch.common.models.llm.common.deployment.shard_writer import (
    build_logical_weight_map,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion import (
    attach_weight_conversion_jobs,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP4,
    MXFP8,
)

# 1) load_deploy_selection() parses quant_config.json into DeploySelection
selection = DeploySelection(
    quant_layers=(
        QuantLayerRule("layers.*.attn.wq_a", QuantSpec("mxfp", 8, 8)),
        QuantLayerRule("layers.*.ffn.experts.*.w1", QuantSpec("mxfp", 4, 4)),
    ),
    ignore_layers=("mtp.*",),
)

# 2) build_logical_weight_map() splits logical keys from passthrough keys (consumed .scale keys excluded)
source_weight_map = {key: ref.shard for key, ref in tensors.items()}
selection_weight_map, passthrough_map = build_logical_weight_map(
    source_weight_map, source_checkpoint
)
assert passthrough_map == {"layers.0.attn_norm.weight": "model-00003.safetensors"}
assert "layers.0.attn.wq_a.scale" not in selection_weight_map

# 3) build_tensor_deploy_plan() matches rules and binds QUANT_SCHEMES singletons -> ResolvedDeployPlan
resolved_selection = build_tensor_deploy_plan(
    selection_weight_map, selection, config={}, source_plan=source_checkpoint
)
assert (
    resolved_selection.module_schemes["layers.0.attn.wq_a"]
    is get_quant_scheme(QuantSpec("mxfp", 8, 8))
)
assert (
    resolved_selection.module_schemes["layers.5.ffn.experts.0.w1"]
    is get_quant_scheme(QuantSpec("mxfp", 4, 4))
)

# 4) attach_weight_conversion_jobs() searches Generic Conversion Graph per logical weight -> Jobs
deploy_plan = attach_weight_conversion_jobs(resolved_selection, source_checkpoint)

# Attention layer: Block FP8 (32×32 UE8M0) -> MXFP8 hits 1-hop lossless fast direct edge
job_attn = deploy_plan.weight_conversion_jobs["layers.0.attn.wq_a.weight"]
assert job_attn.target_format == MXFP8
assert job_attn.steps == ("block_fp8_to_mxfp8",)
assert job_attn.output["weight"].dtype == "F8_E4M3"
assert job_attn.output["block_scale"].shape == (1280, 160)

# Routed expert layer: MXFP4 -> MXFP4 hits 0-hop raw-code passthrough
job_expert = deploy_plan.weight_conversion_jobs["layers.5.ffn.experts.0.w1.weight"]
assert job_expert.target_format == MXFP4
assert job_expert.steps == ()
assert job_expert.output["weight"].dtype == "U8"
assert job_expert.output["weight"].shape == (2304, 2560)
```

> **Automatic edge switching for different targets**: Changing the routed expert target to `QuantSpec("mxfp", 8, 8)` automatically switches `job_expert.steps` to `("mxfp4_to_mxfp8",)` (1-hop exact widening); changing it to `QuantSpec("int", 8, 8)` automatically plans `("to_bf16", "bf16_to_int8")` (2-hop quantization) with zero model-side code changes.

### 4.2 Engineering Highlights and Controlled Special Cases

To handle 500+ GiB checkpoints and 100k+ tensors reliably while keeping the architecture concise:

- **Header-only planning (zero weight memory)**: Reads only `source_config.json`, `config.json`, indices, and SafeTensors headers, validating formats, shapes, scale grids, and three-layer guards in seconds before writing any output bytes.
- **Bounded shard handle cache (`MAX_OPEN_SHARDS = 16`)**: `convert_and_write_shard()` in [shard_writer.py](../../amct_pytorch/common/models/llm/common/deployment/shard_writer.py) keeps the current primary shard and up to 15 cross-shard dependency handles open, avoiding repeated JSON header parsing while preventing file-descriptor exhaustion; pure-scale shards with no emitted tensors are skipped without writing empty files.
- **Chunked large-table dequantization & 256-entry LUT unpacking**: `to_bf16` streams huge tables such as Engram along complete block rows (keeping per-chunk FP32 intermediates within ~64 MiB), while `unpack_mxfloat4_to_fp32()` decodes pairs of E2M1 nibbles via a 256-entry LUT, minimizing peak memory and preserving `0x8 -> -0.0` sign bits.
- **Atomic per-shard writes & static validation**: Each shard writes to a hidden `.xxx.tmp` file followed by `os.replace()`; `validate_artifacts()` validates all shard keys, index mappings, dtype/shape contracts, passthrough headers, and `UE8M0` non-`0xFF` invariants.
- **Controlled special cases converged onto the main path** (mounted as explicit policy hooks in `LlmDeployWorkflow` and `attach_weight_conversion_jobs()` without forking the core flow):
  - **`Inkling-2-Mini` whole-model BF16 dequantization**: When configured with `dequantize_to_bf16`, `prepare_configured_bf16_plan()` constructs an empty quantization selection, skips `quant_model_description.json`, and reuses `ConfigSourceLayout` + `attach_weight_conversion_jobs()` + `write_converted_shards()` to dequantize native NVFP4/MXFP8 weights into BF16 (exporting main-index shards only, excluding `mtp.safetensors`), finalized by `validate_bf16_export()`.
  - **Explicit same-format requantization (`requantize_formats`)**: When a model declares e.g. `requantize_formats=(MXFP8,)` (`Inkling-2-Mini`), same-format `MXFP8 -> MXFP8` routes through `to_bf16 -> bf16_to_mxfp8` instead of 0-hop passthrough to satisfy downstream layout expectations.
  - **DeepSeek `HiFP8` policies** (encapsulated in [deepseek_deploy_common.py](../../amct_pytorch/common/models/llm/deepseek/deepseek_deploy_common.py), constrained by downstream runtime requirements and not mixed with other `quant_dtype`s):
    - **Grouped scales (`hifp8_groups`)**: For DeepSeek V4/V4.1 `*.attn.wo_a` projections, validates rows against `o_groups × o_lora_rank` from `config.json` and computes grouped HiFP8 scales (single group elsewhere).
    - **Unselected MXFP4 expert dtype (`unselected_mxfp4_format`)**: Under HiFP8 with default dtype `float32`, unselected native `MXFP4` routed experts decode via internal edge `mxfp4_to_fp32` to `FP32` (falling back to `BF16` otherwise).

### 4.3 Onboarding Cost Comparison and Standard Workflow

| New Model / Feature | Legacy Approach (Per-Model Layout & Hooks) | Unified Main Path (`--source_config` + Generic Conversion) |
| --- | --- | --- |
| **Standard BF16 / 3-D Packed Gated-MoE** | Maintain bespoke export branches, unpacking, and index refresh | **0 lines of Layout or conversion code**: directly reuse `common/source_standard_bf16.json` or `common/source_standard_bf16_packed_moe.json` and add lightweight model registration / selection constraints |
| **New low-precision open-source LLM** (existing formats) | Rewrite hundreds to thousands of lines of Layout, cross-shard scale lookup, decoding, and validation | **Author declarative `source_config.json`** + lightweight Deploy-Only registration (candidates & group constraints); reuse cross-shard reading, graph, shard writing, indexing, and validation with zero code duplication |
| **New target hardware format / fast path** | Patch every per-model converter branch | Add 1 Node/Edge and output contract to the conversion graph; every onboarded model benefits automatically |

**4-Step New Model Onboarding Loop**:

1. **Source evidence inventory**: Pin a snapshot and inspect `config.json`, weight index, SafeTensors headers, and official modeling / downstream loader code.
2. **Reuse or author `source_config.json`**: Follow [source_config_guide_en.md](source_config_guide_en.md) to reuse an official template or adapt the closest one in a test directory.
3. **Offline full scan & conversion verification**: Run `inspect_source_checkpoint(root, layout_adapter=ConfigSourceLayout.from_json(path))` to confirm zero diagnostics, zero diff vs. independent expected keys, and negative-case interception; validate numerical/byte parity with `plan_weight_conversion()`, `execute_weight_conversion()`, and synthetic unit tests.
4. **Deploy-Only registration & whole-model verification**: Implement `get_deploy_capabilities()`, `get_deploy_candidates()`, `validate_deploy_selection()`, and `validate_deploy_quant_specs()` (referencing [glm5_3.py](../../amct_pytorch/common/models/llm/glm/glm5_3/glm5_3.py) / [kimi_k3.py](../../amct_pytorch/common/models/llm/kimi/kimi_k3/kimi_k3.py)), pass whole-model export with `deployment_validation.json` (`status == "passed"`), and promote `source_config.json` into `amct_pytorch/configs/deploy/`.

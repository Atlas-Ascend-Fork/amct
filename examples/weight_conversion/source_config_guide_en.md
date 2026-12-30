# `source_config.json` and `ConfigSourceLayout` Design and Authoring Guide

English | [简体中文](./source_config_guide.md)

> This guide explains how AMCT Tensorwise deployment uses declarative **`--source_config` JSON + the shared `ConfigSourceLayout` parser** to interpret the physical layout and numerical formats of diverse LLMs, covering the v1 schema specification, reuse of the 7 official templates, common pitfalls, and the verified model matrix.
>
> Companion guides: [AMCT Generic Weight Format Conversion and Tensorwise Deployment Overview](generic_weight_conversion_and_tensorwise_deploy_en.md) · [Generic Weight Format Conversion Paths and Fast Paths](format_conversion_paths_en.md)

`--source_config` describes the **physical keys, numerical formats, auxiliary tensors, and expert slicing rules** in a source checkpoint, whereas `--quant_layers_config` describes **logical module selection and target quantization schemes**. Their responsibilities are orthogonal and non-interchangeable. **Tensorwise deployment (`--granularity tensor`) requires explicit `--source_config`** and exports uniformly through `ConfigSourceLayout` + Generic Conversion, with no implicit default routing or legacy per-model Python Layout fallback. Validation errors fail fast so snapshots or rules can be fixed before conversion begins.

---

## 1. `ConfigSourceLayout` Parsing Architecture and Guards

The core implementation lives in [config_source_layout.py](../../amct_pytorch/common/models/llm/common/deployment/config_source_layout.py) and [source_checkpoint.py](../../amct_pytorch/common/models/llm/common/deployment/source_checkpoint.py). All parsing adheres to **header-only planning (zero weight memory)**: only `source_config.json`, `config.json`, the weight index, and SafeTensors headers are read, allowing full structural and format validation in seconds without loading tensor payloads.

![ConfigSourceLayout Declarative Source Parsing and Three-Layer Passthrough Guards](figures/source-config-layout-flow.svg)

Parsing proceeds in four stages:

1. **Strict deserialization (`ConfigSourceLayout.from_json()`)**:
   - Uses `object_pairs_hook=_unique` to reject duplicate JSON keys; enforces strict field allowlists, types, and value bounds on all top-level and rule fields.
   - Computes `config_sha256` from the raw file bytes. During whole-model deployment, `LlmDeployWorkflow` binds the planned output to the `source_config` path, SHA256 digest, and source index via `_ConfiguredPlan` to prevent post-plan drift.
2. **Exclusive physical-key matching and expansion (`match()` + `_Rule.expand()`)**:
   - **Wildcard rank filtering**: Non-stacked rules containing `*` / `?` / `[` match **2-D tensors only** (automatically skipping 1-D Norm/Bias and 3-D Conv weights); exact literal keys are matched literally and then rank-checked.
   - **Single-ownership constraint**: No physical key may be claimed by two rules, nor may `exclude` overlap with `weights`.
   - **Full-scan completeness (`iter_full_projections()`)**: Under full scans (`full=True`), every pattern in `weights`, every key in `exclude`, and every shard in `supplemental_shards` must actually match to prevent silent misconfiguration.
   - **Exclusive auxiliary consumption**: All owned primary keys and `exclude` keys are reserved before expansion; each auxiliary tensor (such as `.scale`, `.weight_scale_inv`, `.weight_scale`) can be consumed by at most one primary weight, and undeclared companion scale keys (`SCALE_SUFFIXES`) on the same module raise immediately.
3. **Common read-plan validation (`_read_plan()`)**:
   - Verifies that the primary weight's physical dtype matches the declared `format` (e.g., `E2M1` only accepts `I8`/`U8`, `F8_E4M3` only accepts `F8_E4M3`);
   - Resolves the true 2-D `logical_shape` from `packing` (e.g., `low_nibble_first` doubles column width) and `selection` slices, checking optional `shape` assertions and `block_scale` grid geometry;
   - Verifies global uniqueness of every produced `logical_name` and aggregates results into `SourceCheckpointPlan.weights`.
4. **Three-layer unconsumed passthrough guard (`_guard_unconsumed_passthrough()`)**:
   - Primary and auxiliary keys consumed by any `WeightReadPlan` never enter the passthrough set. Remaining physical tensors are vetted by three guards:
     - **Guard 1 (Orphan auxiliary rejection)**: Rejects any unconsumed explicit quantization auxiliary suffix (`EXPLICIT_QUANT_AUX_SUFFIXES`) and paired auxiliary suffix (`PAIRED_QUANT_AUX_SUFFIXES`), preventing source scales from leaking into the output directory.
     - **Guard 2 (Unconsumed low-precision rejection)**: Rejects any unconsumed low-precision dtype (`LOW_PRECISION_DTYPES`, including `F8_E4M3`, `F8_E8M0`, `I8`, `U8`, etc.), regardless of key suffix, preventing silent omission of low-precision parameters.
     - **Guard 3 (Valid high-precision / buffer allowlist)**: Allows only `ALLOWED_PASSTHROUGH_DTYPES` (`BF16`, `F32`, `F16`, `BOOL`, `I16`, `I32`, `I64`) and non-linear high-precision keys exempted by `exclude` (`non_linear_weight_keys()`), recording their source headers in `SourceCheckpointPlan.passthrough_tensors` for exact dtype/shape verification at artifact validation time.

---

## 2. `source_config.json` v1 Schema Specification

### 2.1 Top-Level Fields

| Field | Required | Type | Semantics and Constraints |
| --- | :---: | --- | --- |
| `version` | Yes | `int` | Schema version, fixed to `1` (`type(v) is int`; booleans rejected). |
| `weights` | Yes | `list[object]` | Non-empty list of rules; each rule maps matched physical tensors to 1 (2-D) or multiple (3-D stacked) `LogicalProjection` entries. |
| `exclude` | No | `list[str]` | Unique list of **exact physical keys** (no `*` / `?` / `[` wildcards) that exempt specific non-linear floating-point weights (e.g., `embed.weight`, `embed_tokens.weight`) as valid passthrough tensors. Only `BF16` / `F32` / `F16` allowed, never orphan quantization auxiliary suffixes; every key must exist during full scans and must not also match `weights`. |
| `supplemental_shards` | No | `list[str]` | Unique list of local `.safetensors` filenames in the same directory (e.g., `["mtp.safetensors"]`, no path separators) declaring shards outside the main index. Included automatically during full scans or unindexed single-shard scans; every declared shard must exist under full scans. |

### 2.2 Per-Rule Fields in `weights[]`

| Field | Required | Type | Semantics and Constraints |
| --- | :---: | --- | --- |
| `pattern` | Yes | `str` \| `list[str]` | Physical key glob pattern(s) (`fnmatchcase`, case-sensitive, `*` crosses `.`, supports `[0-9]` character classes). Wildcard non-stacked rules match **2-D tensors only**; exact literal keys are matched then rank-checked. Full scans require **every pattern** to match at least one key, with no cross-rule overlap. |
| `role` | Yes | `str` | Non-empty logical module role tag, such as `linear`, `attention`, `mla`, `indexer`, `router`, `routed_experts`, `shared_experts`, `dense_ffn`, `vision`, `engram`, `other`. **Important**: roles equal to `"mtp"` or starting with `"mtp."` / `"dspark."` are classified as MTP modules for MTP selection gating and logging. |
| `format` | Yes | `str` \| `object` | Physical weight numerical format (see Section 2.3). In v1 each rule declares one deterministic format (no `when` conditions, candidate arrays, or dtype auto-inference). |
| `name` | No | `str` | Logical key template, defaulting to `"{key}"`. Must yield globally unique logical keys, typically ending with `.weight` to match selection and downstream inference contracts. See Section 2.4 for variables. |
| `layout` | No | `object` | Only for 3-D stacked expert weights `[experts, rows, cols]`. Requires `"expert_axis": 0`; optional `"split": {"axis": 1, "parts": [...], "mode": "contiguous" \| "interleaved"}` where `axis` is fixed to `1`, `parts` has at least 2 unique strings, `dims[1]` is divisible by `len(parts)`, and `mode` defaults to `"contiguous"` (`"interleaved"` slices strided rows such as `0::2` / `1::2`). Arbitrary axes, unequal splits, and arbitrary slice expressions are unsupported. |
| `shape` | No | `[int, int]` | Optional expected **unpacked and sliced 2-D logical shape** `[rows, cols]` (positive integers); when set, `_read_plan()` asserts exact equality. |
| `aux` | No | `object` | Auxiliary tensor bindings mapping roles (`block_scale` / `amax` / `outer_scale_denominator`) to a template string (shorthand for `{"key": "<template>", "select": "all"}`) or `{"key": "<template>", "select": "all" \| "same" \| "expert"}`. Required if and only if `format` needs auxiliary tensors. Each auxiliary physical key may be consumed by only one primary weight and may live in another shard. |

### 2.3 `format` Values and Physical / Auxiliary Contracts

| `format` Specification | Physical dtype | Supports 3-D `layout` | Required `aux` Roles | Notes |
| --- | --- | :---: | --- | --- |
| `"bf16"` | `BF16` | Yes | None | Standard BF16 2-D matrix or 3-D stacked experts. |
| `"fp32"` | `F32` | Yes | None | Standard FP32 matrix (0-hop preservation only in the current conversion graph). |
| `"mxfp4"` | `I8` / `U8` | **No** (2-D only in v1) | `block_scale` (`U8`/`F8_E8M0`, `1×32`) | `low_nibble_first`, 2 E2M1 codes per byte; logical cols = stored cols × 2, divisible by 32. |
| `"mxfp8"` | `F8_E4M3` | Yes | `block_scale` (`U8`/`F8_E8M0`, `1×32`) | One UE8M0 scale per 32 columns per row; logical cols divisible by 32. |
| `"nvfp4"` | `I8` / `U8` | Yes | `block_scale` (`F8_E4M3`, `1×16`), `amax` (`F32`), `outer_scale_denominator` (`F32`) | `low_nibble_first`, 2 E2M1 codes per byte; decoded as `q × block_scale × (amax / outer_scale_denominator)`; logical cols divisible by 16. |
| `{"type": "block_fp8", "block_shape": [bh, bw], "scale_encoding": "UE8M0" \| "float"}` | `F8_E4M3` | **No** (2-D only in v1) | `block_scale` (`U8`/`F8_E8M0` for `UE8M0`; `BF16`/`F32` for `float`) | Grid shape `[ceil(R / bh), ceil(C / bw)]`; common `UE8M0` grids are `32×32` / `128×128`, common `float` grid is `128×128`. |

### 2.4 Template Variables and `aux.*.select` Semantics

- **Template variables (used in `name` and `aux.*.key`; format specifiers like `{expert:02d}` are forbidden)**:
  - **Valid in both `name` and `aux.*.key`**:
    - `{key}`: Full original physical key (e.g., `model.llm.layers.17.mlp.experts.w13_weight`).
    - `{parent}`: `{key}` without its trailing `.xxx` segment (e.g., `model.llm.layers.17.mlp.experts`); fails if `{key}` has no `.`.
    - `{module}`: Strips `.weight_packed` or `.weight` suffix; fails if `{key}` ends with neither (e.g., `w13_weight` or `gate_up_proj`).
  - **Valid in `name` only** (disallowed in `aux.*.key`):
    - `{expert}`: Available only when `layout` is declared, iterating `0 .. dims[0]-1`.
    - `{part}`: Available only when `layout.split` is declared, iterating `split.parts`.
- **Fixed `aux.*.select` binding rules**:
  - Non-stacked (2-D) weights: every auxiliary role must use `"all"` (string shorthand allowed).
  - Stacked (3-D) weights: `block_scale` **must explicitly specify `"same"`** (first two dims match `[E, R]` and slice in lockstep); `amax` **must specify `"expert"`** (shape `[E]`); `outer_scale_denominator` uses `"all"` (shape `[1]`, string shorthand allowed).

### 2.5 Representative Rule Snippets

```json
{
  "version": 1,
  "exclude": ["model.embed_tokens.weight"],
  "weights": [
    {
      "pattern": "layers.*.attn.wq_a.weight",
      "role": "attention",
      "format": {"type": "block_fp8", "block_shape": [32, 32], "scale_encoding": "UE8M0"},
      "aux": {"block_scale": "{module}.scale"}
    },
    {
      "pattern": "*.weight_packed",
      "role": "routed_experts",
      "name": "{module}.weight",
      "format": "mxfp4",
      "aux": {"block_scale": "{module}.weight_scale"}
    },
    {
      "pattern": "*.mlp.experts.gate_up_proj",
      "role": "routed_experts",
      "name": "{parent}.{expert}.{part}.weight",
      "format": "bf16",
      "layout": {"expert_axis": 0, "split": {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "contiguous"}}
    },
    {
      "pattern": "model.llm.layers.*.mlp.experts.w13_weight",
      "role": "routed_experts",
      "name": "{parent}.{expert}.{part}.weight",
      "format": "nvfp4",
      "layout": {"expert_axis": 0, "split": {"axis": 1, "parts": ["gate_proj", "up_proj"], "mode": "interleaved"}},
      "aux": {
        "block_scale": {"key": "{key}_scale", "select": "same"},
        "amax": {"key": "{key}_amax", "select": "expert"},
        "outer_scale_denominator": "{key}_scale_2"
      }
    }
  ]
}
```

---

## 3. Reusing Official Templates and Authoring Rules for New Models

Seven official source configs are maintained under `amct_pytorch/configs/deploy/` (2 cross-model BF16 templates under `common/` and 5 model-specific `source_config.json` files colocated with their model's quantization configs). Before onboarding a new snapshot, inspect `config.json`, any quantization sidecar, the weight index, actual SafeTensors headers, and official modeling / inference loader code, then follow the four-step decision flow:

### 3.1 Four-Step Decision Flow

1. **Reuse directly whenever possible**:
   - If all 2-D `.weight` tensors are `BF16` (including dense models and MoE models with separate 2-D expert weights `experts.{e}.{gate,up,down}_proj.weight`, such as `Hy3`), directly reuse [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json).
   - If the model uses standard BF16 + 3-D contiguous stacked gated experts (`*.mlp.experts.gate_up_proj` `[E, 2I, H]` with gate first / up second + `*.mlp.experts.down_proj` `[E, H, I]`, even if mixed with 2-D standalone MTP experts like `Qwen3.5-35B-A3B`), directly reuse [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json).
2. **Copy and adapt the closest template**: Pick the closest match from the table below by native format, layout, and scale suffix; copy it into a test directory and adjust key prefixes, layer ranges, `block_shape`, `exclude`, and optional `shape`.
3. **Promote only after full verification**: Keep unverified configs in test directories; once real-model per-shard or whole-model verification passes, move the file to `amct_pytorch/configs/deploy/<family>/<model>/source_config.json` and register it in [test_packaging.py](../../tests/unit_test/test_packaging.py).
4. **Stop at schema boundaries**: If a snapshot introduces an unsupported element encoding, non-`0/1` expert/split axes, unequal splits, or a new scaling formula, stop and review extending the shared schema and conversion graph instead of hacking around v1.

### 3.2 Quick Reference for the 7 Official Templates

| Official Source Config (under `amct_pytorch/configs/deploy/`) | Rules | Typical Source Characteristics | Reuse / Reference Guidance |
| --- | :---: | --- | --- |
| [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) | 1 | All 2-D `.weight` tensors are `BF16` (dense and standalone 2-D expert MoE) | **Direct reuse**: Qwen3 / Qwen3.5 / Qwen3.6 Dense, HY V3 (`Hy3`), standard BF16 standalone-expert models |
| [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) | 3 | 2-D `BF16` + 3-D contiguous `*.mlp.experts.gate_up_proj` / `down_proj` | **Direct reuse**: Qwen3.5 / 3.6 / 4 MoE and structurally identical packed BF16 MoE; copy and edit `pattern` / `parts` if names differ |
| [`glm/glm5_3/source_config.json`](../../amct_pytorch/configs/deploy/glm/glm5_3/source_config.json) | 7 | Native `128×128` float `Block FP8` (`.weight_scale_inv`) + mixed BF16 + `exclude` embedding + trailing MTP layer | **Reference**: floating-point `Block FP8` (`scale_encoding: "float"`), hybrid attention layers, `role: "mtp"` |
| [`deepseek/deepseekv4/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/source_config.json) | 9 | Native `128×128` `UE8M0` `Block FP8` (`.scale`) + 2-D standalone `MXFP4` experts + `mtp.*` DSpark blocks | **Reference**: `128×128` UE8M0 + standalone MXFP4 experts, DSpark `role: "dspark.*"` |
| [`deepseek/deepseek4_1/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json) | 13 | Native `32×32` `UE8M0` `Block FP8` + 2-D `MXFP4` experts + `1×32` `MXFP8` Engram + vision branch | **Reference**: `32×32` UE8M0, `MXFP8` Engram tables, multiple excluded embeddings |
| [`inkling/inkling2_mini/source_config.json`](../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json) | 4 | 3-D interleaved stacked experts (`w13_weight` / `w2_weight`) + per-layer `NVFP4` (3 aux roles) & `MXFP8` + `supplemental_shards` | **Reference**: `mode: "interleaved"`, multi-level `NVFP4` aux (`same`/`expert`/`all`), non-`.weight` physical keys, supplemental shards |
| [`kimi/kimi_k3/source_config.json`](../../amct_pytorch/configs/deploy/kimi/kimi_k3/source_config.json) | 2 | `compressed-tensors` native `MXFP4` (`.weight_packed` + `.weight_scale`) + `BF16` linear layers | **Reference**: stripping `.weight_packed` to `{module}.weight` and pairing `{module}.weight_scale` |

### 3.3 Common Pitfalls and Troubleshooting

| # | Pitfall | Typical Error / Silent Risk | Recommended Fix |
| :---: | --- | --- | --- |
| **1** | **Using bare `*.weight` on snapshots containing non-BF16 2-D weights** | Matches `FP32` router (`gate.weight`) or `F8_E4M3` weights and raises `expected nonempty ('BF16',) rank 2, got ...` | `common/source_standard_bf16.json` applies only when every 2-D `.weight` is BF16; write explicit layer/module patterns if 2-D `FP32` routers or native low-precision weights exist. |
| **2** | **Applying packed-MoE rules to standalone 2-D expert MoE** | Full scan fails with `weights[1] matched no tensors: *.mlp.experts.gate_up_proj` | Inspect actual physical keys first: models like `Hy3` with separate `experts.{e}.gate_proj.weight` keys use `common/source_standard_bf16.json`, not `common/source_standard_bf16_packed_moe.json`. |
| **3** | **Mixing up `contiguous` vs `interleaved`, or swapping `gate`/`up` order** | **Silent accuracy collapse**: shapes pass validation and export succeeds, but inference outputs garbage | Always verify against the exact version's modeling / inference loader code: Qwen3.5/3.6/4 MoE is `contiguous` (gate first, up second); Inkling `w13_weight` is `interleaved` (even rows gate, odd rows up). Spot-check values across adjacent experts and split parts. |
| **4** | **Blindly trusting sidecars or mixing up `block_shape` / `scale_encoding`** | `_read_plan()` rejects scale grid shape, or wrong `UE8M0`/`float` produces wrong values | Derive grid geometry and scale encoding from actual SafeTensors headers: DeepSeek-V4 is `128×128` UE8M0, V4.1 is `32×32` UE8M0, GLM-5.3 is `128×128` float; Inkling MXFP8 headers are `[1, 32]`, so declare `"mxfp8"`. |
| **5** | **Mixing `{module}` and `{key}` when constructing auxiliary keys** | Raises `cannot resolve template`, `missing or conflicting block_scale`, or `unexpected scale companions` | Use `{module}` when primary keys end with `.weight` / `.weight_packed` (e.g., Kimi-K3 uses `name: "{module}.weight"`, `block_scale: "{module}.weight_scale"`). For suffixless keys like `w13_weight`, use `{key}_scale` and `{parent}.{expert}.{part}.weight`. |
| **6** | **Omitting or mis-specifying `aux.*.select` on stacked weights** | Raises `block_scale: expected select=same, got 'all'` or `amax: expected select=expert` | Never use string shorthand for stacked `block_scale` or `amax`; write `{"key": "...", "select": "same"}` and `{"key": "...", "select": "expert"}` explicitly. |
| **7** | **Layer-range drift, overlapping rules, or unmatched wildcards** | Raises `matched weights[i] and weights[j]`, `excluded key also matched`, or `weights[i] matched no tensors` | Ensure `fnmatchcase` character classes (e.g., `[0-9]`, `[1-3][0-9]`, `4[0-4]`) partition actual layers disjointly and recalculate ranges when changing snapshots. |
| **8** | **Wildcard hits masking a missing layer** | If one layer's weights are missing, `layers.*.self_attn.q_proj.weight` still matches other layers under `full=True` | Independently enumerate the expected per-layer projection set from `config.json`, verify zero set difference against `set(source.weights)`, and test a negative case removing one layer's primary/aux keys. |
| **9** | **Wildcards in `exclude`, or exempting low-precision / orphan aux keys** | Raises `exclude requires unique exact keys` or `Cannot exempt ... with dtype ...` | Put only exact non-linear floating-point keys (e.g., `embed.weight`, `embed_tokens.weight`) in `exclude`; never use it to bypass low-precision parsing or hide unconsumed scales. |
| **10** | **Ignoring MTP semantics in `role`, or mixing offline and deploy rules** | MTP layers get misclassified, or extra supplemental shards/renamed keys break downstream loading | Tag all MTP/DSpark projections with `mtp`, `mtp.*`, or `dspark.*`; always use official configs under `amct_pytorch/configs/deploy/` for whole-model deployment. |

---

## Verified Models and `source_config.json` Matrix

Run commands from the repository root (when using an installed wheel, replace relative paths with the installed `amct_pytorch` package paths). The table below summarizes verification status for the **7 official source configs**; always re-check SafeTensors headers when reusing a config on a new snapshot.

| Source Model Snapshot | `--model_name` | Source Weight Characteristics | Paired `--source_config` (Reused / Dedicated) | Target Quantization Schemes | Verification Status |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | `qwen3` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) (reused) | INT8, MXFP8 | Cross-version per-shard A/B passed (2/2 schemes) |
| Qwen3.5-4B | `qwen3_5` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) (reused) | INT8, MXFP8 | Cross-version per-shard A/B passed (2/2 schemes) |
| Qwen3.6-27B | `qwen3_6` | 2-D BF16 | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) (reused) | INT8, MXFP8 | Cross-version per-shard A/B passed (2/2 schemes) |
| HY V3 (`Hy3`) | `hy_v3` | 2-D BF16 (standalone experts) | [`common/source_standard_bf16.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16.json) (reused) | INT8, MXFP8, MoE-only W4A4 MXFP4 | Per-shard A/B passed (2/2 schemes, 198 shards); vLLM-Ascend + full MATH-500 passed (`96.80%`) |
| Qwen3.6-35B-A3B | `qwen3_6_moe` | 2-D BF16 + 3-D contiguous packed experts | [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) (reused) | INT8, MXFP8, Attn W8A8 + MoE W4A8 | Per-shard A/B passed (2/2 schemes, 52 shards); vLLM-Ascend + full MATH-500 passed (`98.00%`) |
| Qwen3.5-35B-A3B | `qwen3_5_moe` | Backbone 3-D packed + MTP 2-D experts | [`common/source_standard_bf16_packed_moe.json`](../../amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json) (reused) | INT8, MXFP8, Attn W8A8 + MoE W4A8 | Cross-version per-shard A/B passed (3/3 schemes, 42 shards) |
| GLM-5.3-Flash | `glm5_3` | Native `128×128` float Block FP8 + mixed BF16 | [`glm/glm5_3/source_config.json`](../../amct_pytorch/configs/deploy/glm/glm5_3/source_config.json) (dedicated) | INT8, MXFP8, W4A8 + W4A4 | Cross-version per-shard A/B passed (3/3 schemes, 186 shards) |
| Inkling-2-Mini | `inkling2_mini` | 3-D interleaved NVFP4 + MXFP8 experts + `mtp.safetensors` | [`inkling/inkling2_mini/source_config.json`](../../amct_pytorch/configs/deploy/inkling/inkling2_mini/source_config.json) (dedicated) | MXFP4 + MXFP8, whole-model BF16 dequantization | Cross-version per-shard A/B passed (2/2 schemes) |
| DeepSeek-V4-Flash-0731 | `deepseek_v4` | Native `128×128` UE8M0 Block FP8 + MXFP4 experts | [`deepseek/deepseekv4/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/source_config.json) (dedicated) | [INT8](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/deepseekv4_w8a8_int.json), W8A8 + W4A4 MXFP, [HiFP8](../../amct_pytorch/configs/deploy/deepseek/deepseekv4/deepseekv4_w8a8_hifp.json) | INT8 per-shard A/B passed (48 shards); MXFP mixed vLLM-Ascend + full MATH-500 passed (`94.80%`); native NPU HiFP8 verified |
| DeepSeek-V4.1-Flash-1017 | `deepseek_v4_1` | Native `32×32` UE8M0 Block FP8 + MXFP4 + MXFP8 Engram | [`deepseek/deepseek4_1/source_config.json`](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/source_config.json) (dedicated) | INT8, W8A8 + W4A4 MXFP, [HiFP8](../../amct_pytorch/configs/deploy/deepseek/deepseek4_1/deepseek4_1_w8a8_hifp.json) | INT8/MXFP per-shard A/B passed (96 shards); MXFP mixed vLLM-Ascend + full MATH-500 passed (`97.00%`); native NPU HiFP8 verified |
| Kimi-K3 | `kimi_k3` | `compressed-tensors` MXFP4 (`.weight_packed`) + BF16 | [`kimi/kimi_k3/source_config.json`](../../amct_pytorch/configs/deploy/kimi/kimi_k3/source_config.json) (dedicated) | MXFP4 (experts) + MXFP8 (linear) | Promoted to official dir; synthetic & header tests passed; pending real-checkpoint verification |

### End-to-End vLLM-Ascend Serving and Accuracy Summary (Ascend950DT)

The following table summarizes end-to-end validation using weights exported on CPU (0 NPU HBM) via `--source_config` + `ConfigSourceLayout` (`deployment_validation.json=passed`), served with `vllm-ascend` (`v0.30.0` series) on Ascend950DT, and evaluated with EvalScope on all 500 `MATH-500` problems:

| Model Snapshot | `--source_config` | Quantization Scheme | CPU Export Size / Time | vLLM-Ascend Topology | Full `MATH-500` (500 Problems) Result |
| --- | --- | --- | :---: | --- | --- |
| Qwen3.6-35B-A3B | `common/source_standard_bf16_packed_moe.json` | Attention `W8A8` + MoE `W4A8` (MXFP) | `21.82 GiB` | TP=2, 135K | **`98.00%`** (490/500), aligned with legacy baseline `98.00%` |
| HY V3 (295B/21B MoE) | `common/source_standard_bf16.json` | MoE-only `W4A4_MXFP4` | `164.93 GiB` | TP=4 + EP, 256K | **`96.80%`** (484/500), aligned with legacy baseline `96.80%` and BF16 `96.40%` |
| DeepSeek-V4-Flash-0731 | `deepseek/deepseekv4/source_config.json` | Attn/Shared `W8A8` + Routed `W4A4` (MXFP) | `185.04 GiB` / `2m44s` | TP=4 + EP, 256K, DSpark + FP8 KV | **`94.80%`** (474/500, 0 truncations); baseline `94.40%` |
| DeepSeek-V4.1-Flash-1017 | `deepseek/deepseek4_1/source_config.json` | Attn/Shared `W8A8` + Routed `W4A4` (MXFP) | `674.95 GiB` / `8m55s` | DP=8 / TP=1 / EP=8, 256K, DSpark + Engram CPU Offload | **`97.00%`** (485/500, Thinking 0 truncations); baseline `96.60%` |

### Model-Specific Selection Notes

- **Inkling-2-Mini**: Uses four official deploy rules; controller and SConv retain physical keys, and `mtp.safetensors` outside the main index is not exported. Alongside MXFP4+MXFP8 mixed-precision deployment, whole-model BF16 dequantization is supported (`prepare_configured_bf16_plan` / `validate_bf16_export`).
- **DeepSeek V4 / V4.1**: `deepseek_v4` requires `--trust_remote_code` (enable only for trusted checkpoints), and all three MTP physical blocks in the 0731 snapshot participate in INT8 selection. V4.1 uses its dedicated `32×32` source config (including `MXFP8` Engram embeddings, which dequantize to `BF16` and consume their source `.scale` during export).
- **BF16 reuse check**: Always inspect physical keys first. HY V3 stores expert matrices as separate 2-D tensors (`experts.{e}.gate_proj.weight`) and uses `common/source_standard_bf16.json`; use `common/source_standard_bf16_packed_moe.json` only when 3-D `*.mlp.experts.gate_up_proj` and `*.mlp.experts.down_proj` exist with matching slice order (gate first, up second).
- **Qwen Dense / MoE**: Qwen Dense models share the single `*.weight` rule in `common/source_standard_bf16.json` (provided all matched 2-D weights are BF16); both Qwen3.5-35B-A3B (packed backbone + 2-D standalone MTP experts) and Qwen3.6-35B-A3B reuse `common/source_standard_bf16_packed_moe.json`.

### Whole-Model Export Command Example

The command below exports a complete checkpoint (reserve sufficient disk space). `--device cpu` runs without an NPU backend for INT8 / MXFP / BF16 schemes; HiFP8 requires an Ascend950 environment with native `torch_npu.hifloat8`.

```bash
python -m amct_pytorch.cli.llm.deploy \
  --model /path/to/Qwen3.6-35B-A3B --model_name qwen3_6_moe \
  --device cpu --granularity tensor --deploy_platform ascend950 \
  --source_config amct_pytorch/configs/deploy/common/source_standard_bf16_packed_moe.json \
  --quant_layers_config amct_pytorch/configs/deploy/qwen/qwen3_6_moe/qwen3_6_moe_w8a8_int.json \
  --output_dir outputs/qwen36-config-int
```

> Source metadata cleanup is handled uniformly by `strip_source_quantization_config()`, removing `quantization_config` and `expert_dtype` from both top-level `config.json` and `text_config`. Being able to parse a source format does not imply automatic whole-model admission; whole-model export still requires a registered model adapter and target quantization validation.

---

## 4. Offline and Whole-Model Verification Checklist for New Snapshots

1. **Independent source evidence inventory**: Inspect `config.json`, quantization sidecars, the weight index, actual SafeTensors headers, and official modeling / downstream loader code to independently enumerate all expected logical weights per layer (avoiding silent layer omissions behind wildcards).
2. **Offline full-scan check**: Explicitly pass `ConfigSourceLayout.from_json(path)` to `inspect_source_checkpoint(root, layout_adapter=...)` and verify `diagnostics == {}`, zero missing/extra logical keys, passthrough tensors, roles, expert slices, and cross-shard auxiliary counts:

   ```python
   from amct_pytorch.common.models.llm.common.deployment.config_source_layout import (
       ConfigSourceLayout,
   )
   from amct_pytorch.common.models.llm.common.deployment.source_checkpoint import (
       inspect_source_checkpoint,
   )

   layout = ConfigSourceLayout.from_json("path/to/source_config.json")
   plan = inspect_source_checkpoint("path/to/model", layout_adapter=layout)
   assert not plan.diagnostics, plan.diagnostics
   ```

3. **Negative cases and whole-model verification**: Inject missing layers, mismatched scales, and swapped expert/split slices (spot-checking adjacent experts and parts) to confirm failures are caught. Add synthetic unit tests covering per-weight conversion and whole-model export, then run `amct_pytorch.cli.llm.deploy` and verify shards, index, `quant_model_description.json`, cleaned `config.json`, and `deployment_validation.json` (`status == "passed"`) via [deploy_validation.py](../../amct_pytorch/common/models/llm/common/deployment/deploy_validation.py). Promote configs from test directories into `amct_pytorch/configs/deploy/` only after full verification.

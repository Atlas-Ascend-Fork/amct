# AMCT PyTorch W8/W4 Per-Group Quantization Example

This example shows how to apply **weight W8/W4 per-group quantization** to a
`torch.nn.Linear` with **AMCT PyTorch**.

- per-group: split the weight reduce axis K into groups of `group_size`, and
  compute one scale/offset per group. It reduces the accuracy loss of low-bit
  (W4) quantization compared with per-tensor / per-channel.
- Supports **A8W8, A8W4, A16W4** (A16W4 is weight-only: weights are compressed
  while activations stay float).
- `torch.nn.Linear` is exported to ONNX as `MatMul` or `Gemm`; both are supported.

## Directory layout

```
examples/per_group_quant/
├── README.md                 # Chinese README
├── README_en.md              # English README (this file)
├── run_per_group_quant.py    # runnable example
└── configs/
    ├── a8w8_per_group.pbtxt
    ├── a8w4_per_group.pbtxt
    └── a16w4_per_group.pbtxt
```

## Requirements

- Python 3.11, PyTorch (CPU is enough for this example)
- `onnx`, `protobuf`, `numpy`
- `amct_pytorch` (this repo) and generated `*_pb2.py` (from the proto build/protoc)

## Quick start

```bash
# run from the repository root
python3 examples/per_group_quant/run_per_group_quant.py \
    --schemes a8w8,a8w4,a16w4 \
    --out-dir ./per_group_quant_out
```

For each scheme the following files are produced:

```
<out-dir>/<scheme>_deploy_model.onnx       # deploy model (INT8/INT4 weight, ATC -> OM)
<out-dir>/<scheme>_fake_quant_model.onnx   # fakequant model (evaluate on ONNX Runtime)
<out-dir>/<scheme>_record.txt              # quantization record (scale/offset + group_size)
```

## Configuration

Configs are protobuf text (`.pbtxt`). Key fields:

| Field | Description |
|-------|-------------|
| `arq_quantize.quant_bits` | weight bit width: `8` (W8) or `4` (W4) |
| `arq_quantize.quant_strategy` | granularity: `PER_TENSOR` / `PER_CHANNEL` / `PER_GROUP` |
| `arq_quantize.group_size` | per-group size; **>= 64 and a multiple of 64** |
| `ifmr_quantize` | activation quantization algo (A8W8/A8W4; not needed for A16W4) |
| `weight_compress_only` | A16W4 weight-only switch (activations stay float) |

Three examples under `configs/`:

```text
# A8W8: int8 activation + int8 per-group weight
common_config {
  ifmr_quantize { dst_type: INT8 }
  arq_quantize { quant_bits: 8  quant_strategy: PER_GROUP  group_size: 64 }
}
```

```text
# A8W4: int8 activation + int4 per-group weight
common_config {
  ifmr_quantize { dst_type: INT8 }
  arq_quantize { quant_bits: 4  quant_strategy: PER_GROUP  group_size: 64 }
}
```

```text
# A16W4: weight-only int4 per-group, float activation
common_config {
  weight_compress_only: true
  arq_quantize { quant_bits: 4  quant_strategy: PER_GROUP  group_size: 64 }
}
```

## Deploy graph

- **A8W8 / A8W4**: `AscendQuant -> MatMul/Gemm -> AscendDequant`
  - per-group A8W8/A8W4 `Gemm` is split into `MatMul + Add`; bias is added in
    float after dequantization;
  - `AscendDequant` input 1 is a float32 `[S,N]` deq_scale (`S = ceil(K / group_size)`);
  - weight: W8 as `INT8 [K,N]`, W4 as `INT4 [K,N]` (nibble-packed along N).
- **A16W4**: `AscendAntiQuantV2 -> MatMul/Gemm` (weight is dequantized to float
  first, activation stays float).

## Notes and limitations

- Only `torch.nn.Linear` is supported (exported as `Gemm` or `MatMul`+`Add`).
- per-group weight quantization only supports **ARQ** (`arq_quantize`); A16W4
  forces per-group.
- The A16W4 **fakequant** model dequantizes the weight back to float per group and removes `AscendAntiQuantV2`, so it runs on a plain ONNX Runtime; the **deploy** model still uses `AscendAntiQuantV2` (requires the per-group operator library).
- W4 deploy requires the `[K,N]` **N to be even**, otherwise the layer is kept
  in floating point.
- per-group deployment requires the matching Ascend operator library (per-group
  `AscendDequant`, `AscendAntiQuantV2`); an old library must fail loudly when
  loading a per-group model.
- PyTorch module-level fakequant (`generate_fakequant_module`) supports
  A8W8/A8W4 per-group. It is not a top-level public API; for accuracy-based
  calibration / training flows import it from
  `amct_pytorch.classic.graph_based.amct_pytorch.quantize_tool`.
- Converting to OM and running on device requires ATC and a target board; this
  example only generates the models on CPU.

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dequantize a normalized logical projection with explicit FP32 arithmetic."""

import torch

from .weight_conversion_types import WeightPayload

# Limit each dense FP32 intermediate to 64 MiB, rounded down to whole
# block rows (at least one). The final BF16 output is allocated only once.
_MAX_CHUNK_ELEMENTS = 16 * 1024**2


def ue8m0_codes(scale: torch.Tensor) -> torch.Tensor:
    """Keep exponent bytes intact and reject the reserved non-finite code."""
    codes = scale.view(torch.uint8)
    if (codes == 255).any():
        raise ValueError("Invalid UE8M0 scale code 0xff")
    return codes


def dequantize_weight(payload, source, shape, *, dtype=torch.bfloat16):
    """Return a floating-point payload from the block shape and scale rule in the source."""
    rows, cols = shape
    br, bk = source.block_shape
    padded_cols = (cols + bk - 1) // bk * bk
    blocks = max(1, _MAX_CHUNK_ELEMENTS // (br * padded_cols))
    chunk_rows = blocks * br
    if rows <= chunk_rows:
        return _dequantize_chunk(payload, source, shape, dtype)

    output = torch.empty(shape, dtype=dtype, device=payload.weight.device)
    scales = payload.auxiliary["block_scale"]
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = WeightPayload(
            payload.weight[start:stop],
            {
                **payload.auxiliary,
                "block_scale": scales[start // br : (stop + br - 1) // br],
            },
        )
        output[start:stop].copy_(
            _dequantize_chunk(chunk, source, (stop - start, cols), dtype).weight
        )
    return WeightPayload(output)


def _dequantize_chunk(payload, source, shape, dtype):
    raw, scale = payload.weight, payload.auxiliary["block_scale"]
    if source.packing == "low_nibble_first":
        from amct_pytorch.quantization.dtypes.fp_impl import unpack_mxfloat4_to_fp32

        values = unpack_mxfloat4_to_fp32(raw.view(torch.uint8))[:, : shape[1]]
    else:
        values = raw.float()
    if source.scale_encoding == "UE8M0":
        exponents = ue8m0_codes(scale).to(torch.int32) - 127
        factors = torch.ldexp(
            torch.ones_like(exponents, dtype=torch.float32), exponents
        )
    else:
        factors = scale.float()
        if not torch.isfinite(factors).all() or (factors < 0).any():
            raise ValueError("Expected finite, nonnegative block scales")
    if source.scale_rule == "reciprocal":
        factors = factors.reciprocal()
        if not torch.isfinite(factors).all():
            raise ValueError("Expected finite, positive reciprocal block scales")
    br, bk = source.block_shape
    rows, cols = shape
    # Use broadcast over complete blocks, padding only the FP32 weight at the tail.
    sr, sk = factors.shape
    if (rows, cols) != (sr * br, sk * bk):
        values = torch.nn.functional.pad(values, (0, sk * bk - cols, 0, sr * br - rows))
    scaled = values.reshape(sr, br, sk, bk) * factors[:, None, :, None]
    scaled = scaled.reshape(sr * br, sk * bk)[:rows, :cols]
    if source.scale_rule == "amax_over_denominator":
        amax = payload.auxiliary["amax"].float().reshape(())
        denominator = payload.auxiliary["outer_scale_denominator"].float().reshape(())
        if (
            not torch.isfinite(amax)
            or amax < 0
            or not torch.isfinite(denominator)
            or denominator <= 0
        ):
            raise ValueError("Invalid NVFP4 amax or outer_scale_denominator")
        outer_scale = amax / denominator
        if not torch.isfinite(outer_scale):
            raise ValueError("Non-finite NVFP4 outer scale")
        scaled = scaled * outer_scale
    return WeightPayload(scaled.to(dtype).contiguous())

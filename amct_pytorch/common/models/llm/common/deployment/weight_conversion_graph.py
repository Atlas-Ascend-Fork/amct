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

"""Registered conversion edges and shortest usable paths for one logical weight."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .weight_conversion_types import (
    BF16,
    FP32,
    HIFP8,
    INT4,
    INT8,
    MXFP4,
    MXFP8,
    WeightFormat,
    WeightPayload,
)
from .weight_dequantization import dequantize_weight
from .weight_direct_conversion import convert_block_fp8_to_mxfp8, convert_mxfp4_to_mxfp8

Shape = tuple[int, int]


@dataclass(frozen=True)
class ConversionEdge:
    edge_id: str
    target: WeightFormat
    accepts: Callable[[WeightFormat, Shape], bool]
    execute: Callable[[WeightPayload, WeightFormat, Shape], WeightPayload]


def _can_duplicate_fp8_scale(source, shape):
    return (
        source.kind == "block_fp8"
        and source.element_encoding == MXFP8.element_encoding
        and source.scale_encoding == "UE8M0"
        and source.scale_rule == "multiply"
        and source.packing == "plain"
        and source.block_shape is not None
        and source.block_shape[1] % 32 == 0
        and shape[1] % 32 == 0
    )


def _require_finite_bf16(weight: torch.Tensor) -> None:
    if not torch.isfinite(weight).all():
        raise ValueError("Selected weight must be finite")


def _to_mxfp(bits, payload):
    from amct_pytorch.quantization.dtypes.mxfp import QuantDequantMx

    _require_finite_bf16(payload.weight)
    result = QuantDequantMx(bits=bits).export_deploy(payload.weight)
    return WeightPayload(result["qweight"], {"block_scale": result["weight_scale"]})


def _to_int(bits, payload):
    from amct_pytorch.quantization.dtypes.int import QuantDequantInt

    _require_finite_bf16(payload.weight)
    result = QuantDequantInt(bits=bits).export_deploy(payload.weight)
    if bits == 8:
        from .deploy_export import adapt_payload

        adapted = adapt_payload(
            "weight.weight",
            {
                "weight.weight": result["qweight"],
                "weight.weight_scale": result["weight_scale"],
            },
            quant_dtype="int",
            weight_bits=8,
            activation_bits=8,
        )
        return WeightPayload(
            adapted["weight.weight"],
            {
                "channel_scale": adapted["weight.weight_scale"],
                "weight_offset": adapted["weight.weight_offset"],
            },
        )
    return WeightPayload(
        result["qweight"],
        {
            "channel_scale": result["weight_scale"],
            "weight_bias": result["weight_bias"],
        },
    )


def _to_hifp8(payload):
    from amct_pytorch.quantization.dtypes.hifp_impl import hif8_pack

    _require_finite_bf16(payload.weight)
    codes, scale = hif8_pack(payload.weight)
    return WeightPayload(codes, {"channel_scale": scale})


def _can_quantize_mx(source, shape):
    return source == BF16 and shape[1] % 32 == 0


def _can_quantize_int4(source, shape):
    return source == BF16 and shape[0] % 2 == 0


_EDGES = (
    ConversionEdge(
        "block_fp8_to_mxfp8",
        MXFP8,
        _can_duplicate_fp8_scale,
        convert_block_fp8_to_mxfp8,
    ),
    ConversionEdge(
        "mxfp4_to_mxfp8",
        MXFP8,
        lambda source, shape: source == MXFP4 and shape[1] % 32 == 0,
        convert_mxfp4_to_mxfp8,
    ),
    ConversionEdge(
        "mxfp4_to_fp32",
        FP32,
        lambda source, shape: source == MXFP4,
        lambda payload, source, shape: dequantize_weight(
            payload, source, shape, dtype=torch.float32
        ),
    ),
    ConversionEdge(
        "to_bf16",
        BF16,
        lambda source, shape: source.kind in {"block_fp8", "mxfp4", "mxfp8", "nvfp4"},
        dequantize_weight,
    ),
    ConversionEdge(
        "bf16_to_mxfp4",
        MXFP4,
        _can_quantize_mx,
        lambda payload, source, shape: _to_mxfp(4, payload),
    ),
    ConversionEdge(
        "bf16_to_mxfp8",
        MXFP8,
        _can_quantize_mx,
        lambda payload, source, shape: _to_mxfp(8, payload),
    ),
    ConversionEdge(
        "bf16_to_int8",
        INT8,
        lambda source, shape: source == BF16,
        lambda payload, source, shape: _to_int(8, payload),
    ),
    ConversionEdge(
        "bf16_to_int4",
        INT4,
        _can_quantize_int4,
        lambda payload, source, shape: _to_int(4, payload),
    ),
    ConversionEdge(
        "bf16_to_hifp8",
        HIFP8,
        lambda source, shape: source == BF16,
        lambda payload, source, shape: _to_hifp8(payload),
    ),
)

CONVERSION_EDGES = {edge.edge_id: edge for edge in _EDGES}


def shortest_weight_path(
    source: WeightFormat, target: WeightFormat, shape: Shape
) -> tuple[str, ...]:
    """Return edge IDs in execution order. Format identity has an empty path."""
    queue = deque([(source, ())])
    seen = {source}
    while queue:
        node, path = queue.popleft()
        if node == target:
            return path
        for edge in _EDGES:
            # Never quantize an input just to reach a floating-point output.
            if edge.target == FP32 and path:
                continue
            if edge.target not in seen and edge.accepts(node, shape):
                seen.add(edge.target)
                queue.append((edge.target, (*path, edge.edge_id)))
    raise ValueError(
        f"No conversion path from {source.kind} to {target.kind} for shape {shape}"
    )

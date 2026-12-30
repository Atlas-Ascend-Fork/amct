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

"""Exact low-precision conversion edges with compatible scale geometry."""

import torch

from .weight_conversion_types import WeightPayload
from .weight_dequantization import ue8m0_codes


def convert_block_fp8_to_mxfp8(payload, source, shape):
    rows, cols = shape
    br, bk = source.block_shape
    scales = ue8m0_codes(payload.auxiliary["block_scale"])
    scales = scales.repeat_interleave(br, 0).repeat_interleave(bk // 32, 1)
    return WeightPayload(
        payload.weight, {"block_scale": scales[:rows, : cols // 32].contiguous()}
    )


def convert_mxfp4_to_mxfp8(payload, source, shape):
    from amct_pytorch.quantization.dtypes.fp_impl import unpack_mxfloat4_to_fp32

    values = unpack_mxfloat4_to_fp32(payload.weight.view(torch.uint8))
    scale = ue8m0_codes(payload.auxiliary["block_scale"])
    return WeightPayload(values.to(torch.float8_e4m3fn), {"block_scale": scale})

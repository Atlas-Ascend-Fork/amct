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

"""Check shortest paths, exact expansion and alignment requirements."""

from dataclasses import replace

import pytest
import torch

from amct_pytorch.common.models.llm.common.deployment.weight_conversion_graph import (
    shortest_weight_path,
)
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    BF16,
    HIFP8,
    INT4,
    INT8,
    MXFP4,
    MXFP8,
    NVFP4,
    WeightFormat,
    WeightPayload,
)
from amct_pytorch.common.models.llm.common.deployment.weight_direct_conversion import (
    convert_mxfp4_to_mxfp8,
)


def test_block_fp8_route_depends_on_encoding_and_full_source_blocks():
    block = WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0")
    assert shortest_weight_path(block, block, (3, 96)) == ()
    assert shortest_weight_path(block, MXFP8, (3, 96)) == ("block_fp8_to_mxfp8",)
    assert shortest_weight_path(
        replace(block, block_shape=(32, 48)), MXFP8, (3, 96)
    ) == (
        "to_bf16",
        "bf16_to_mxfp8",
    )
    assert shortest_weight_path(
        replace(block, scale_encoding="float"), MXFP8, (3, 96)
    ) == (
        "to_bf16",
        "bf16_to_mxfp8",
    )
    with pytest.raises(ValueError, match="No conversion path"):
        shortest_weight_path(block, MXFP8, (3, 47))
    with pytest.raises(ValueError, match="No conversion path"):
        shortest_weight_path(BF16, NVFP4, (3, 96))


def test_mxfp4_exact_expansion_preserves_signed_zero_and_scale_codes():
    codes = torch.arange(16, dtype=torch.uint8)
    packed = (codes[::2] | (codes[1::2] << 4)).repeat(1, 2)
    scale = torch.tensor([[127]], dtype=torch.uint8)
    assert shortest_weight_path(MXFP4, MXFP8, (1, 32)) == ("mxfp4_to_mxfp8",)
    payload = convert_mxfp4_to_mxfp8(
        WeightPayload(packed, {"block_scale": scale}), MXFP4, (1, 32)
    )
    expected = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    assert torch.equal(
        payload.weight.float().view(torch.int32),
        expected.repeat(1, 2).view(torch.int32),
    )
    assert torch.equal(payload.auxiliary["block_scale"], scale)


def test_int8_and_int4_routes_and_shape_constraints():
    block = WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0")
    assert shortest_weight_path(BF16, INT8, (3, 17)) == ("bf16_to_int8",)
    assert shortest_weight_path(BF16, INT4, (4, 17)) == ("bf16_to_int4",)
    assert shortest_weight_path(INT8, INT8, (3, 17)) == ()
    assert shortest_weight_path(INT4, INT4, (4, 17)) == ()
    assert shortest_weight_path(block, INT8, (3, 32)) == ("to_bf16", "bf16_to_int8")
    assert shortest_weight_path(NVFP4, INT4, (4, 32)) == ("to_bf16", "bf16_to_int4")
    for source, target, shape in (
        (BF16, INT4, (3, 32)),
        (INT8, BF16, (3, 17)),
        (INT4, BF16, (4, 17)),
        (INT8, MXFP8, (3, 32)),
        (INT4, MXFP4, (4, 32)),
    ):
        with pytest.raises(ValueError, match="No conversion path"):
            shortest_weight_path(source, target, shape)


def test_hifp8_is_target_only_and_reachable_from_bf16_and_low_precision():
    block = WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0")
    assert shortest_weight_path(BF16, HIFP8, (3, 17)) == ("bf16_to_hifp8",)
    assert shortest_weight_path(HIFP8, HIFP8, (3, 17)) == ()
    assert shortest_weight_path(block, HIFP8, (3, 32)) == ("to_bf16", "bf16_to_hifp8")
    assert shortest_weight_path(MXFP4, HIFP8, (3, 32)) == ("to_bf16", "bf16_to_hifp8")
    assert shortest_weight_path(NVFP4, HIFP8, (3, 32)) == ("to_bf16", "bf16_to_hifp8")
    for target in (BF16, INT8, INT4, MXFP8, MXFP4):
        with pytest.raises(ValueError, match="No conversion path"):
            shortest_weight_path(HIFP8, target, (4, 32))

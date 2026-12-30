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

"""Numerical coverage for tails and invalid block and outer scales."""

import pytest
import torch

from amct_pytorch.common.models.llm.common.deployment import weight_dequantization
from amct_pytorch.common.models.llm.common.deployment.weight_conversion_types import (
    MXFP4,
    MXFP8,
    NVFP4,
    WeightFormat,
    WeightPayload,
)
from amct_pytorch.common.models.llm.common.deployment.weight_dequantization import (
    dequantize_weight,
)


def test_fp8_tail_blocks_and_reserved_scale_code():
    matrix = torch.ones(3, 33).to(torch.float8_e4m3fn)
    scales = torch.tensor([[127, 128], [129, 130]], dtype=torch.uint8)
    p = WeightPayload(matrix, {"block_scale": scales})
    fmt = WeightFormat("block_fp8", "F8_E4M3", (2, 32), "UE8M0")
    result = dequantize_weight(p, fmt, (3, 33)).weight
    expected = torch.ones(3, 33, dtype=torch.bfloat16)
    expected[:2, -1] = 2
    expected[2, :-1] = 4
    expected[2, -1] = 8
    assert torch.equal(result, expected)
    scales[-1, -1] = 255
    with pytest.raises(ValueError, match="Invalid UE8M0"):
        dequantize_weight(p, fmt, (3, 33))


def test_nvfp4_rejects_zero_outer_denominator():
    p = WeightPayload(
        torch.ones(1, 8, dtype=torch.uint8),
        {
            "block_scale": torch.ones(1, 1).to(torch.float8_e4m3fn),
            "amax": torch.tensor([1.0]),
            "outer_scale_denominator": torch.tensor([0.0]),
        },
    )
    with pytest.raises(ValueError, match="outer_scale_denominator"):
        dequantize_weight(p, NVFP4, (1, 16))


@pytest.mark.parametrize(
    "fmt",
    [
        MXFP8,
        MXFP4,
        NVFP4,
        WeightFormat("block_fp8", "F8_E4M3", (32, 32), "UE8M0"),
        WeightFormat(
            "block_fp8", "F8_E4M3", (32, 32), "float", scale_rule="reciprocal"
        ),
    ],
)
def test_chunked_dequantization_matches_whole_tensor(monkeypatch, fmt):
    br, bk = fmt.block_shape
    rows, cols = 4 * br + 1, 64 if br == 1 else 63
    grid = (5, 64 // bk)
    codes = torch.arange(5 * grid[1]).reshape(grid)
    aux = {
        "block_scale": (codes + 120).byte()
        if fmt.scale_encoding == "UE8M0"
        else codes.float() + 1
    }
    if fmt == NVFP4:
        aux.update(amax=torch.tensor(3.0), outer_scale_denominator=torch.tensor(5.0))
    if fmt.packing == "low_nibble_first":
        raw = torch.arange(rows * cols // 2).byte().reshape(rows, cols // 2)
    else:
        values = (torch.arange(rows * cols).reshape(rows, cols) % 19 - 9).float()
        values[0, 0] = -0.0
        raw = values.to(torch.float8_e4m3fn)
    payload = WeightPayload(raw, aux)
    expected = dequantize_weight(payload, fmt, (rows, cols)).weight
    calls = []
    original = weight_dequantization._dequantize_chunk

    def record(chunk, source, shape, dtype=torch.bfloat16):
        calls.append((shape[0], chunk.auxiliary["block_scale"].shape[0]))
        return original(chunk, source, shape, dtype)

    monkeypatch.setattr(weight_dequantization, "_dequantize_chunk", record)
    monkeypatch.setattr(weight_dequantization, "_MAX_CHUNK_ELEMENTS", 2 * br * 64)
    actual = dequantize_weight(payload, fmt, (rows, cols)).weight
    assert calls == [(2 * br, 2), (2 * br, 2), (1, 1)]
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if fmt.scale_encoding == "UE8M0":
        aux["block_scale"][-1, -1] = 255
        with pytest.raises(ValueError, match="Invalid UE8M0"):
            dequantize_weight(payload, fmt, (rows, cols))

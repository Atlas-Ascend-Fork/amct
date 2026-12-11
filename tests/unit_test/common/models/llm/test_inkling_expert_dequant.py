# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""CPU golden vectors for the Inkling source formats."""

import pytest
import torch

from amct_pytorch.common.models.llm.inkling.inkling2_mini.inkling2_mini import (
    _decode_expert_rows,
)

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("amax", [0.0, 4.0])
def test_nvfp4_nibbles_and_block_scales(amax):
    # 0xB2 stores +1 in the even column and -1.5 in the odd column.
    weight = torch.full((1, 16), 0xB2, dtype=torch.uint8)
    scale = torch.tensor([[2.0, 4.0]]).to(torch.float8_e4m3fn)
    actual = _decode_expert_rows(
        weight, scale, "nvfp4", amax=torch.tensor(amax), denominator=torch.tensor([2.0])
    )
    expected = torch.tensor([[2.0, -3.0] * 8 + [4.0, -6.0] * 8]) * (amax / 2)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_mxfp8_scale_groups():
    weight = torch.ones(2, 64).to(torch.float8_e4m3fn)
    scale = torch.tensor([[126, 129], [128, 127]], dtype=torch.uint8)
    actual = _decode_expert_rows(weight, scale, "mxfp8")
    expected = torch.tensor([[0.5] * 32 + [4.0] * 32, [2.0] * 32 + [1.0] * 32])
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)

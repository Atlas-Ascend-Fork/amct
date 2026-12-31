#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
# ----------------------------------------------------------------------------
from types import SimpleNamespace

import pytest
import torch

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul

register_dtype()
register_algorithms()


def _args(algos=(), quant_target=(), quant_dtype="int", w_bits=8):
    return SimpleNamespace(
        algos=list(algos),
        quant_dtype=quant_dtype,
        w_bits=w_bits,
        quant_target=list(quant_target),
        k_size=4,
    )


def test_init_default_disabled_attn_cache_skips_transform_setup():
    qm = QuantizedMatmul(_args())
    assert qm.enable_attn_cache is False
    assert qm.left_transform is None
    assert qm.right_transform is None
    assert qm.eval_mode is False


def test_forward_passthrough_when_attn_cache_disabled_is_l_at_r_t():
    qm = QuantizedMatmul(_args())
    left = torch.randn(2, 3, 4)
    right = torch.randn(2, 5, 4)  # shape allows transpose to (4, 5)
    out = qm(left, right)
    expected = torch.matmul(left, right.transpose(-2, -1))
    assert torch.allclose(out, expected, atol=1e-6)


def test_forward_can_skip_right_transpose_for_value_matmul():
    qm = QuantizedMatmul(_args(), transpose_right=False)
    left = torch.randn(2, 3, 5)
    right = torch.randn(2, 5, 4)
    out = qm(left, right)
    expected = torch.matmul(left, right)
    assert torch.allclose(out, expected, atol=1e-6)


def test_forward_quantizes_when_attn_cache_enabled_and_quantizers_active():
    qm = QuantizedMatmul(_args(quant_target=["attn-cache"]))
    qm.l_node.is_observe = False
    qm.r_node.is_observe = False
    left = torch.randn(1, 2, 4)
    right = torch.randn(1, 3, 4)
    out = qm(left, right)
    expected_shape = (1, 2, 3)
    assert out.shape == expected_shape


def test_forward_runs_transforms_when_set():
    qm = QuantizedMatmul(_args(quant_target=["attn-cache"]))
    seen = []

    def left_t(x):
        seen.append("L")
        return x

    def right_t(x):
        seen.append("R")
        return x

    qm.left_transform = left_t
    qm.right_transform = right_t
    left = torch.randn(1, 2, 4)
    right = torch.randn(1, 3, 4)
    qm(left, right)
    assert seen == ["L", "R"]


@pytest.mark.parametrize(
    "l_bits,r_bits,algos,k_size,expect_left,expect_right",
    [
        (16, 16, ["learnable_had"], 128, False, False),
        (16, 8, ["let"], 4, False, True),
        (8, 16, ["let"], 4, True, False),
        (8, 8, ["let"], 4, True, True),
    ],
)
def test_cache_structure_transforms_follow_operand_bits(
    l_bits, r_bits, algos, k_size, expect_left, expect_right
):
    args = SimpleNamespace(
        algos=algos,
        quant_dtype="int",
        w_bits=8,
        quant_target=["attn-cache"],
        k_size=k_size,
    )
    qm = QuantizedMatmul(args, l_bits=l_bits, r_bits=r_bits, left_dim=4, right_dim=4)
    assert (qm.left_transform is not None) is expect_left
    assert (qm.right_transform is not None) is expect_right
    if l_bits == 16 and r_bits == 16:
        left = torch.randn(1, 2, 4)
        right = torch.randn(1, 3, 4)
        out = qm(left, right)
        expected = torch.matmul(left, right.transpose(-2, -1))
        assert torch.allclose(out, expected, atol=1e-6)


def test_init_constructs_per_side_quantizers_with_specified_bits():
    qm = QuantizedMatmul(_args(), l_bits=4, r_bits=8)
    assert qm.l_node.bits == 4
    assert qm.r_node.bits == 8


def test_learnable_had_with_attn_cache_raises_not_implemented():
    args = SimpleNamespace(
        algos=["learnable_had"],
        quant_dtype="int",
        w_bits=8,
        quant_target=["attn-cache"],
        k_size=128,
    )
    with pytest.raises(NotImplementedError, match="learnable_had"):
        QuantizedMatmul(args, left_dim=8, right_dim=8)


def test_export_deploy_and_metadata_follow_side():
    disabled = QuantizedMatmul(_args(), l_bits=8, r_bits=8, left_dim=4, right_dim=4)
    assert disabled.export_deploy("left") == {}
    args = _args(algos=["let"], quant_target=["attn-cache"])
    qm = QuantizedMatmul(args, l_bits=4, r_bits=8, left_dim=4, right_dim=4)
    assert "let_scale" in qm.export_deploy("left")
    assert "let_scale" in qm.export_deploy("right")
    empty = QuantizedMatmul(
        _args(quant_target=["attn-cache"]),
        l_bits=8,
        r_bits=8,
        left_dim=4,
        right_dim=4,
    )
    assert empty.export_deploy("left") == {}
    assert empty.export_deploy("right") == {}
    assert qm.deploy_a_bits("left") == 4
    assert qm.deploy_a_bits("right") == 8
    assert qm.algo_names("left") == ("LET",)
    assert qm.algo_names("right") == ("LET",)


def test_learnable_had_without_attn_cache_is_allowed():
    args = SimpleNamespace(
        algos=["learnable_had"],
        quant_dtype="int",
        w_bits=8,
        quant_target=[],
        k_size=128,
    )
    qm = QuantizedMatmul(args, left_dim=8, right_dim=8)
    assert qm.enable_attn_cache is False
    assert qm.left_transform is None

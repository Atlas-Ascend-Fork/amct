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

"""Unit tests for Hifloat8FakequantLinear weight scaling (issue cann/amct#402).

The per-tensor weight scale must use the absolute maximum of the weight and a
zero-scale guard, mirroring the production ``calculate_hifloat8_weight_scale``
path (``amct_pytorch/classic/quantize_op/utils.py``):

1. An all-zero weight layer must stay all-zero after fake quantization instead
   of becoming NaN through a zero scale division.
2. ``weight.max() == 0`` with negative entries must not produce NaN/-inf.
3. Negative-heavy weights must keep the accuracy of the abs-max reference
   (a signed-max scale systematically underestimates the magnitude).
4. Regular mixed-sign weights keep a forward output close to the FP32
   reference, and the quantized weight is a registered buffer so it survives
   ``state_dict()`` round trips.
"""

import pytest
import torch

from test_hifloat8_cast import hif8  # noqa: F401  module-scoped build fixture

pytestmark = [pytest.mark.cpu, pytest.mark.usefixtures('hif8')]


def _make_module(weight, bias=False):
    """Build a real Hifloat8FakequantLinear wrapping a Linear with `weight`."""
    from amct_pytorch.experimental.hifloat8.hifloat8_fakequant_linear import (
        Hifloat8FakequantLinear,
    )

    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias)
    with torch.no_grad():
        linear.weight.copy_(weight)
    return Hifloat8FakequantLinear(linear, 'linear_under_test', {})


def _rms_rel_err(quantized, original):
    diff = (quantized - original).pow(2).mean().sqrt()
    return (diff / original.pow(2).mean().sqrt()).item()


def test_all_zero_weight_stays_zero():
    """All-zero weights quantize to all-zero, never NaN (issue #402 zero scale)."""
    module = _make_module(torch.zeros(8, 16))

    assert torch.isfinite(module.fakequant_weight).all()
    assert module.fakequant_weight.abs().max().item() == 0.0

    out = module(torch.randn(4, 16))
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == 0.0


def test_fakequant_weight_registered_as_buffer():
    """The quantized weight is a persistent buffer: state_dict keeps it."""
    torch.manual_seed(0)
    module = _make_module(torch.randn(8, 16) * 0.1)

    buffers = dict(module.named_buffers())
    assert 'fakequant_weight' in buffers
    assert 'fakequant_weight' in module.state_dict()
    assert buffers['fakequant_weight'] is module.fakequant_weight

    reloaded = _make_module(torch.randn(8, 16) * 0.1)
    reloaded.load_state_dict(module.state_dict())
    assert torch.equal(reloaded.fakequant_weight, module.fakequant_weight)

    module.to(torch.float64)
    assert module.fakequant_weight.dtype == torch.float64


def test_zero_max_negative_weights_no_nan():
    """max() == 0 with negative entries must not hit a zero-scale division."""
    weight = -torch.rand(8, 16) - 0.1
    weight[0, 0] = 0.0

    module = _make_module(weight)

    assert torch.isfinite(module.fakequant_weight).all()
    out = module(torch.randn(4, 16))
    assert torch.isfinite(out).all()


def test_all_negative_weight_precision():
    """Negative-heavy weights keep abs-max reference accuracy (issue #402)."""
    import hifloat8_cast

    torch.manual_seed(0)
    weight = -torch.rand(64, 64) * 0.5 - 0.01

    module = _make_module(weight)
    module_err = _rms_rel_err(module.fakequant_weight, weight)

    scale = weight.abs().max() / 16.0
    reference = (
        hifloat8_cast.hifloat8_to_float32(
            hifloat8_cast.float_to_hifloat8((weight / scale).cpu())
        ).to(weight)
        * scale
    )
    reference_err = _rms_rel_err(reference, weight)

    assert module_err <= reference_err + 1e-9
    assert module_err < 0.05
    assert torch.equal(torch.sign(module.fakequant_weight), torch.sign(weight))


def test_normal_weight_forward_close_to_fp():
    """Mixed-sign weights: forward stays close to the FP32 reference."""
    torch.manual_seed(0)
    weight = torch.randn(32, 16) * 0.1
    module = _make_module(weight, bias=True)

    x = torch.randn(8, 16)
    out = module(x)
    reference = torch.nn.functional.linear(x, weight, module.bias)

    assert torch.isfinite(out).all()
    flat_out = out.flatten()
    flat_ref = reference.flatten()
    cosine = (flat_out @ flat_ref / (flat_out.norm() * flat_ref.norm())).item()
    assert cosine >= 0.999

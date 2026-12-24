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
from torch import nn

from amct_pytorch.algorithms.quant.auto_clip import LAC, LWC
from amct_pytorch.algorithms.quant.base import WeightAlgoContext

# ---- LWC -----------------------------------------------------------------


def _lwc_args(w_size=(4, 8), quant_dtype="int"):
    return SimpleNamespace(w_size=w_size, quant_dtype=quant_dtype)


def test_lwc_clip_dim_for_int_dtype_uses_first_dim():
    lwc = LWC(_lwc_args(w_size=(4, 8), quant_dtype="int"), w_bits=8)
    assert lwc.clip_dim == 4
    assert lwc.clip_factor_min.shape == (4, 1)
    assert lwc.clip_factor_max.shape == (4, 1)


def test_lwc_clip_dim_for_mxfp_uses_w_size_product_over_32():
    lwc = LWC(_lwc_args(w_size=(8, 64), quant_dtype="mxfp"), w_bits=8)
    assert lwc.clip_dim == 8 * 64 // 32


def test_lwc_init_value_equals_4():
    lwc = LWC(_lwc_args(), w_bits=8)
    assert torch.allclose(
        lwc.clip_factor_min.data, torch.full_like(lwc.clip_factor_min.data, 4.0)
    )
    assert torch.allclose(
        lwc.clip_factor_max.data, torch.full_like(lwc.clip_factor_max.data, 4.0)
    )


def test_lwc_trainable_params_returns_both_clip_factors():
    lwc = LWC(_lwc_args(), w_bits=8)
    params = lwc.trainable_params()
    # Identity check — `in` would invoke tensor.__eq__ and raise.
    assert any(p is lwc.clip_factor_min for p in params)
    assert any(p is lwc.clip_factor_max for p in params)


def test_lwc_export_load_round_trip():
    lwc = LWC(_lwc_args(), w_bits=8)
    with torch.no_grad():
        lwc.clip_factor_min.fill_(1.5)
        lwc.clip_factor_max.fill_(2.5)
    params = lwc.export_ptq_params()
    assert torch.equal(params["clip_factor_min"], lwc.clip_factor_min.detach().cpu())
    assert torch.equal(params["clip_factor_max"], lwc.clip_factor_max.detach().cpu())

    other = LWC(_lwc_args(), w_bits=8)
    other.load_ptq_params(params)
    assert torch.equal(other.clip_factor_min.data, lwc.clip_factor_min.data)
    assert torch.equal(other.clip_factor_max.data, lwc.clip_factor_max.data)


def test_lwc_apply_clip_with_zero_factors_clamps_to_half_amplitude():
    # sigmoid(0) = 0.5 -> max clipped to 0.5 * row_max, min clipped to 0.5 * row_min.
    lwc = LWC(_lwc_args(w_size=(2, 4), quant_dtype="int"), w_bits=8)
    with torch.no_grad():
        lwc.clip_factor_min.zero_()
        lwc.clip_factor_max.zero_()
    x = torch.tensor([[-2.0, -1.0, 1.0, 2.0], [-4.0, 0.0, 0.0, 4.0]])
    y = lwc(x)
    # Row 0: max=2, min=-2 -> clamp to [-1, 1]; row 1: [-2, 2].
    assert torch.equal(y[0], torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    assert torch.equal(y[1], torch.tensor([-2.0, 0.0, 0.0, 2.0]))


def test_lwc_forward_preserves_shape_for_mxfp():
    lwc = LWC(_lwc_args(w_size=(2, 32), quant_dtype="mxfp"), w_bits=8)
    x = torch.randn(2, 32)
    assert lwc(x).shape == x.shape


# ---- LAC -----------------------------------------------------------------


def _lac_args(is_per_tensor=False):
    return SimpleNamespace(is_per_tensor=is_per_tensor)


def test_lac_calib_forward_updates_min_max_buffers_and_returns_input():
    lac = LAC(_lac_args())
    x1 = torch.tensor([[-3.0, 5.0]])
    x2 = torch.tensor([[-1.0, 7.0]])
    snapshot1 = x1.clone()
    snapshot2 = x2.clone()
    out1 = lac.calib_forward(x1)
    out2 = lac.calib_forward(x2)
    assert out1 is x1
    assert out2 is x2
    assert torch.equal(out1, x1)
    assert torch.equal(out2, x2)
    assert torch.equal(x1, snapshot1)
    assert torch.equal(x2, snapshot2)
    assert lac.maxval.item() == 7.0
    assert lac.minval.item() == -3.0


def test_lac_clip_per_tensor_uses_observed_buffers():
    lac = LAC(_lac_args(is_per_tensor=True))
    with torch.no_grad():
        lac.calib_forward(torch.tensor([[-2.0, 2.0]]))
        lac.clip_factor_min.zero_()
        lac.clip_factor_max.zero_()
    # sigmoid(0)=0.5 -> clip range [-1, 1]
    x = torch.tensor([[-3.0, 0.5, 1.5, 3.0]])
    y = lac(x)
    assert torch.equal(y, torch.tensor([[-1.0, 0.5, 1.0, 1.0]]))


def test_lac_calibration_keeps_reloadable_buffers():
    lac = LAC(_lac_args(is_per_tensor=True))
    x = torch.tensor([[-3.0, 1.0, 5.0]], requires_grad=True)
    assert lac.calib_forward(x) is x
    saved = lac.export_ptq_params()
    lac.calib_forward(torch.tensor([[-7.0, 8.0]]))
    assert saved["minval"].item() == -3.0
    assert saved["maxval"].item() == 5.0
    other = LAC(_lac_args(is_per_tensor=True))
    other.load_state_dict(lac.state_dict())
    torch.testing.assert_close(other(x), lac(x))
    assert not lac.maxval.requires_grad
    assert not lac.minval.requires_grad


def test_lac_clip_per_token_path_preserves_shape():
    lac = LAC(_lac_args(is_per_tensor=False))
    with torch.no_grad():
        lac.clip_factor_min.zero_()
        lac.clip_factor_max.zero_()
    x = torch.randn(2, 3, 4)
    y = lac(x)
    assert y.shape == x.shape


def test_lac_export_load_round_trip_includes_buffers():
    lac = LAC(_lac_args())
    with torch.no_grad():
        lac.clip_factor_min.fill_(2.0)
        lac.clip_factor_max.fill_(3.0)
        lac.maxval.fill_(10.0)
        lac.minval.fill_(-9.0)
    params = lac.export_ptq_params()
    assert set(params) == {"clip_factor_min", "clip_factor_max", "maxval", "minval"}

    other = LAC(_lac_args())
    other.load_ptq_params(params)
    assert other.clip_factor_min.item() == 2.0
    assert other.clip_factor_max.item() == 3.0
    assert other.maxval.item() == 10.0
    assert other.minval.item() == -9.0


def test_lac_trainable_params_returns_both_clip_factors():
    lac = LAC(_lac_args())
    params = lac.trainable_params()
    assert any(p is lac.clip_factor_min for p in params)
    assert any(p is lac.clip_factor_max for p in params)


def _auto_clip_config(
    enable_quant=True,
    strategy='tensor',
    dynamic=None,
    quant_type='int8',
    weights_quant_type='int8',
    symmetric=True,
    weights_symmetric=True,
    group_size=None,
):
    return {
        'weights_cfg': {
            'quant_type': weights_quant_type,
            'symmetric': weights_symmetric,
            'strategy': 'group' if group_size else 'channel',
            'group_size': group_size,
        },
        'inputs_cfg': {
            'enable_quant': enable_quant,
            'quant_type': quant_type,
            'symmetric': symmetric,
            'strategy': strategy,
            'dynamic': dynamic,
        },
        'algorithm': {'lac': {}},
    }


def test_lwc_export_with_asymmetric_weights_exports_offset():
    linear = nn.Linear(8, 4, bias=False)
    config = _auto_clip_config(enable_quant=False, weights_symmetric=False)
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lwc = LWC(_lwc_args(w_size=(4, 8)), w_bits=4, context=context)

    tensors, _ = lwc.export_deploy_params()

    assert 'offset_w' in tensors


def test_lac_calib_forward_frozen_is_noop():
    lac = LAC(_lac_args(is_per_tensor=True))
    lac._observe_frozen = True
    x = torch.tensor([[-5.0, 6.0]])

    assert lac.calib_forward(x) is x
    assert lac.maxval.item() == 0.0
    assert lac.minval.item() == 0.0


def test_lac_forward_records_per_token_range():
    args = SimpleNamespace(
        is_per_tensor=False, input_strategy='token', input_dynamic=None
    )
    lac = LAC(args)
    x = torch.randn(2, 3, 4)

    lac(x)
    lac(x * 2)

    assert lac._clipped_max is not None
    assert lac._clipped_min is not None
    data_max, data_min = lac._clipped_range()
    assert data_max.shape == torch.Size([1, 3, 1])
    assert data_min.shape == torch.Size([1, 3, 1])


def test_lac_clipped_range_per_tensor_without_accumulation():
    lac = LAC(_lac_args(is_per_tensor=True))
    with torch.no_grad():
        lac.clip_factor_min.zero_()
        lac.clip_factor_max.zero_()
        lac.maxval.fill_(4.0)
        lac.minval.fill_(-4.0)

    data_max, data_min = lac._clipped_range()

    assert data_max.item() == pytest.approx(2.0)
    assert data_min.item() == pytest.approx(-2.0)


def test_lac_export_requires_attached_context():
    assert LAC(_lac_args()).export_deploy_params() is None


def test_lac_export_static_activation_includes_clip_and_scales():
    linear = nn.Linear(8, 4, bias=False)
    config = _auto_clip_config()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lac = LAC(_lac_args(is_per_tensor=True), context=context)
    with torch.no_grad():
        lac.clip_factor_min.fill_(1.0)
        lac.clip_factor_max.fill_(2.0)
        lac.maxval.fill_(3.0)
        lac.minval.fill_(-3.0)

    tensors, _ = lac.export_deploy_params()

    assert {'scale_w', 'scale_d', 'clip_factor_min', 'maxval'} <= set(tensors)
    assert 'offset_w' not in tensors


def test_lac_export_asymmetric_activation_includes_offset():
    linear = nn.Linear(8, 4, bias=False)
    config = _auto_clip_config(symmetric=False)
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lac = LAC(_lac_args(is_per_tensor=True), context=context)

    tensors, _ = lac.export_deploy_params()

    assert 'offset_d' in tensors


def test_lac_export_progressive_weights_exports_two_scales(monkeypatch):
    from amct_pytorch.classic.quantize_op import utils as quant_utils

    monkeypatch.setattr(
        quant_utils,
        'calculate_progressive_weights_scale_factor',
        lambda weight, group_size=None: (
            torch.ones((weight.shape[0], 1)),
            torch.ones((1, 1)),
        ),
    )
    linear = nn.Linear(32, 16, bias=False)
    config = _auto_clip_config(
        enable_quant=False,
        quant_type='float8_e4m3fn',
        weights_quant_type='float4_e2m1',
        group_size=16,
    )
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lac = LAC(_lac_args(is_per_tensor=True), context=context)

    tensors, _ = lac.export_deploy_params()

    assert {'scale_w1', 'scale_w2', 'clip_factor_min'} <= set(tensors)
    assert 'scale_d' not in tensors


def test_lac_export_token_dynamic_skips_activation_scale():
    linear = nn.Linear(8, 4, bias=False)
    config = _auto_clip_config(strategy='token', dynamic=True)
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lac = LAC(_lac_args(is_per_tensor=False), context=context)

    tensors, _ = lac.export_deploy_params()

    assert 'scale_w' in tensors
    assert 'scale_d' not in tensors


def test_lac_export_weight_only_has_no_activation_scale():
    linear = nn.Linear(8, 4, bias=False)
    config = _auto_clip_config(enable_quant=False)
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    lac = LAC(_lac_args(is_per_tensor=True), context=context)

    tensors, _ = lac.export_deploy_params()

    assert 'scale_w' in tensors
    assert 'scale_d' not in tensors

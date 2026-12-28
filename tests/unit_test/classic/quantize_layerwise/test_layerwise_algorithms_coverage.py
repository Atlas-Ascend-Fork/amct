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
"""Targeted coverage for the private layerwise algorithm wrappers."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amct_pytorch.classic.quantize_layerwise.algorithms.auto_clip import LAC, LWC
from amct_pytorch.classic.quantize_layerwise.algorithms.base import WeightAlgoContext
from amct_pytorch.classic.quantize_layerwise.algorithms.gptq import GPTQ
from amct_pytorch.classic.quantize_layerwise.algorithms.let import LET


def _weights_cfg(
    quant_type='int8', symmetric=True, strategy='channel', group_size=None
):
    return {
        'quant_type': quant_type,
        'symmetric': symmetric,
        'strategy': strategy,
        'group_size': group_size,
    }


def _inputs_cfg(
    enable_quant=True,
    quant_type='int8',
    symmetric=True,
    strategy='tensor',
    dynamic=None,
):
    return {
        'enable_quant': enable_quant,
        'quant_type': quant_type,
        'symmetric': symmetric,
        'strategy': strategy,
        'dynamic': dynamic,
    }


def _linear(shape=(4, 32)):
    return nn.Linear(shape[1], shape[0], bias=False)


def _lwc_args(shape=(4, 32), quant_dtype='int'):
    return SimpleNamespace(w_size=shape, quant_dtype=quant_dtype)


def _lac_args(is_per_tensor=False, strategy=None, dynamic=None):
    return SimpleNamespace(
        is_per_tensor=is_per_tensor,
        input_strategy=strategy,
        input_dynamic=dynamic,
    )


def test_lwc_export_general_asymmetric_path_includes_offset():
    linear = _linear()
    cfg = {
        'weights_cfg': _weights_cfg(quant_type='int4', symmetric=False),
        'inputs_cfg': _inputs_cfg(enable_quant=False),
        'algorithm': {'lwc': {}},
    }
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    lwc = LWC(_lwc_args(), w_bits=4, context=ctx)
    tensors, _ = lwc.export_deploy_params()
    assert 'offset_w' in tensors


def test_lac_apply_clip_and_range_accumulation_for_tensor_and_token():
    for strategy, args in (
        ('tensor', _lac_args(is_per_tensor=True, strategy='tensor')),
        ('token', _lac_args(is_per_tensor=False, strategy='token', dynamic=False)),
    ):
        lac = LAC(args)
        with torch.no_grad():
            lac.clip_factor_min.zero_()
            lac.clip_factor_max.zero_()
            lac.calib_forward(torch.tensor([[-2.0, 2.0]]))
        x = torch.tensor([[[-3.0, 0.5, 1.5, 3.0], [-1.0, 1.0, 2.0, -2.0]]])
        y = lac.forward(x)
        assert y.shape == x.shape
        data_max, data_min = lac._clipped_range()
        assert data_max.numel() > 0 and data_min.numel() > 0
        assert strategy in ('tensor', 'token')


def test_lac_no_strategy_skips_clipped_range_and_frozen_calib_is_noop():
    lac = LAC(_lac_args(is_per_tensor=False))
    assert lac._needs_clipped_range() is False
    x = torch.tensor([[1.0, -2.0]])
    assert lac.forward(x).shape == x.shape

    lac._observe_frozen = True
    before = lac.maxval.item()
    assert lac.calib_forward(x) is x
    assert lac.maxval.item() == before


def test_lac_clipped_range_token_shape_and_accumulation():
    lac = LAC(_lac_args(is_per_tensor=False, strategy='token', dynamic=True))
    assert lac._needs_clipped_range() is False
    lac.forward(torch.randn(2, 3, 4))
    lac = LAC(_lac_args(is_per_tensor=False, strategy='token', dynamic=False))
    lac._accumulate_clipped_range(torch.randn(2, 3, 4))
    first_max = lac._clipped_max.clone()
    lac._accumulate_clipped_range(torch.randn(2, 3, 4) * 3)
    assert lac._clipped_max.shape == first_max.shape
    assert lac._clipped_max.numel() == first_max.numel()


def test_lac_export_static_tensor_asymmetric_includes_offset():
    linear = _linear()
    cfg = {
        'weights_cfg': _weights_cfg(quant_type='int8', symmetric=True),
        'inputs_cfg': _inputs_cfg(
            quant_type='int8', symmetric=False, strategy='tensor'
        ),
        'algorithm': {'lac': {}},
    }
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    lac = LAC(_lac_args(is_per_tensor=True), context=ctx)
    with torch.no_grad():
        lac.calib_forward(torch.tensor([[-2.0, 2.0]]))
        lac.clip_factor_min.zero_()
        lac.clip_factor_max.zero_()
    tensors, _ = lac.export_deploy_params()
    assert {'scale_w', 'scale_d', 'offset_d', 'clip_factor_min'} <= set(tensors)


def test_lac_export_weight_only_and_token_dynamic_and_progressive(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.algorithms.auto_clip as auto_clip_mod

    monkeypatch.setattr(
        auto_clip_mod,
        'calculate_progressive_weights_scale_factor',
        lambda weight, group_size=None: (
            torch.ones(weight.shape[0]),
            torch.ones(weight.shape[0] * weight.shape[1] // 32, 1),
        ),
    )
    linear = _linear((4, 32))

    weight_only = LAC(
        _lac_args(is_per_tensor=True),
        context=WeightAlgoContext(
            ori_module=linear,
            layer_name='q_proj',
            quant_config={
                'weights_cfg': _weights_cfg(quant_type='int8'),
                'inputs_cfg': _inputs_cfg(enable_quant=False),
                'algorithm': {'lac': {}},
            },
        ),
    )
    tensors, _ = weight_only.export_deploy_params()
    assert 'scale_d' not in tensors

    dynamic = LAC(
        _lac_args(is_per_tensor=False),
        context=WeightAlgoContext(
            ori_module=linear,
            layer_name='q_proj',
            quant_config={
                'weights_cfg': _weights_cfg(quant_type='int8'),
                'inputs_cfg': _inputs_cfg(
                    strategy='token', dynamic=True, quant_type='int8'
                ),
                'algorithm': {'lac': {}},
            },
        ),
    )
    tensors, _ = dynamic.export_deploy_params()
    assert 'scale_d' not in tensors

    progressive = LAC(
        _lac_args(is_per_tensor=True),
        context=WeightAlgoContext(
            ori_module=linear,
            layer_name='q_proj',
            quant_config={
                'weights_cfg': _weights_cfg(quant_type='float4_e2m1', group_size=None),
                'inputs_cfg': _inputs_cfg(
                    enable_quant=False,
                    quant_type='float8_e4m3fn',
                    strategy='tensor',
                ),
                'algorithm': {'lac': {}},
            },
        ),
    )
    tensors, _ = progressive.export_deploy_params()
    assert {'scale_w1', 'scale_w2'} <= set(tensors)


def test_lac_export_without_context_returns_none():
    lac = LAC(_lac_args(is_per_tensor=True))
    assert lac.export_deploy_params() is None


def test_let_observe_freeze_and_calibration():
    args = SimpleNamespace()
    ctx = SimpleNamespace(dim_size=4)
    let = LET(args, ctx)
    x = torch.tensor([[1.0, -3.0, 2.0, 0.5]])
    assert let.calib_forward(x, inv_t=True) is x
    let._observe_frozen = True
    assert let.calib_forward(x) is x
    let._observe_frozen = False
    assert let.calib_forward(x) is x
    assert torch.all(let.log_scale > float('-inf'))


def _gptq_args(quant_dtype='int', w_size=(4, 64)):
    return SimpleNamespace(
        quant_dtype=quant_dtype,
        w_size=w_size,
        block_size_col=128,
        scale_dtype='fp32',
    )


def _gptq_recipe(
    quant_type='int4',
    strategy='channel',
    group_size=None,
    batch_num=2,
    inputs_enable=False,
):
    return {
        'batch_num': batch_num,
        'weights_cfg': _weights_cfg(
            quant_type=quant_type, strategy=strategy, group_size=group_size
        ),
        'inputs_cfg': _inputs_cfg(enable_quant=inputs_enable),
        'algorithm': {'gptq': {}},
    }


def test_gptq_init_rejects_invalid_dtype_shape_and_hif4_columns():
    with pytest.raises(ValueError, match='only HiFloat4'):
        GPTQ(_gptq_args('hifp', (4, 64)), w_bits=8)
    with pytest.raises(ValueError, match='unsupported quant_dtype'):
        GPTQ(_gptq_args('float', (4, 64)), w_bits=4)
    with pytest.raises(ValueError, match='2D weight tensors'):
        GPTQ(_gptq_args('int', (8,)), w_bits=4)
    with pytest.raises(ValueError, match='multiple'):
        GPTQ(_gptq_args('hifp', (4, 100)), w_bits=4)


def test_gptq_weight_shape_and_default_weights_cfg():
    no_weight = GPTQ(_gptq_args('int'), w_bits=4)
    assert no_weight._weights_cfg()['quant_type'] == 'int4'
    assert no_weight.batches_required == 0
    assert no_weight._weight_shape() == (4, 64)

    with pytest.raises(ValueError, match='weight shape'):
        GPTQ(
            SimpleNamespace(
                quant_dtype='int',
                w_size=None,
                block_size_col=128,
                scale_dtype='fp32',
            ),
            w_bits=4,
        )


def test_gptq_properties_and_solve_errors():
    linear = _linear((4, 64))
    cfg = _gptq_recipe(quant_type='int4', batch_num=3)
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    gptq = GPTQ(_gptq_args('int'), w_bits=4, context=ctx)
    assert gptq.wts_type == 'int4'
    assert gptq.is_hif4 is False
    assert gptq.group_size is None
    assert gptq.batches_required == 3
    assert gptq.weight is linear.weight
    with pytest.raises(RuntimeError, match='no calibration activation'):
        gptq._solve()

    empty = GPTQ(_gptq_args('int'), w_bits=4)
    with pytest.raises(RuntimeError, match='none was supplied'):
        empty._solve()


def test_gptq_deploy_params_offset_and_zero_nsamples_quantize():
    linear = _linear((4, 64))
    cfg = _gptq_recipe(quant_type='int4', batch_num=1)
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    gptq = GPTQ(_gptq_args('int'), w_bits=4, context=ctx)
    gptq._deploy_scale_w = torch.ones(4, 1)
    gptq._deploy_weight = linear.weight
    gptq._deploy_offset_w = torch.zeros(4, 1)
    tensors, _ = gptq._deploy_params()
    assert 'offset_w' in tensors
    out = gptq.quantize(linear.weight, lambda w: w * 2)
    assert torch.equal(out, linear.weight * 2)


def test_gptq_scale_offset_hif4_and_group_quant_weight(monkeypatch):
    linear = _linear((4, 64))
    cfg = _gptq_recipe(quant_type='hifloat4', batch_num=1)
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    gptq = GPTQ(_gptq_args('hifp'), w_bits=4, context=ctx)
    assert gptq._scale_offset(linear.weight) == (None, None)
    assert gptq._cal_scale_offset_static(linear.weight) == (None, None)

    import amct_pytorch.classic.quantize_layerwise.algorithms.gptq as gptq_mod

    seen = {}

    def fake_quant_dequant(tensor, wts_type, scale, offset, group_size=None):
        seen['args'] = (wts_type, group_size, scale.shape, offset)
        return tensor

    monkeypatch.setattr(gptq_mod, 'quant_dequant_tensor', fake_quant_dequant)
    w = torch.randn(4, 64)
    scale = torch.ones(4, 1)
    out = gptq._cal_quant_weight(
        w[:, 0], scale, None, column_index=0, wts_type='int4', group_size=64
    )
    assert out.shape == (4,)
    assert seen['args'][0] == 'int4'
    assert seen['args'][1] == 64


def test_gptq_accumulate_activation_and_hif4_quantize(monkeypatch):
    linear = _linear((4, 64))
    cfg = _gptq_recipe(
        quant_type='hifloat4', strategy='group', group_size=64, batch_num=1
    )
    ctx = WeightAlgoContext(ori_module=linear, layer_name='q_proj', quant_config=cfg)
    gptq = GPTQ(_gptq_args('hifp', (4, 64)), w_bits=4, context=ctx)
    gptq._accumulate_activation(torch.randn(2, 64), linear.weight)
    assert int(gptq.nsamples.item()) == 1
    gptq._accumulate_activation(torch.randn(2, 64), linear.weight)
    assert int(gptq.nsamples.item()) == 2
    assert torch.isfinite(gptq.hessian).all()

    monkeypatch.setattr(
        gptq, '_cal_quant_weight_group', lambda w_group: w_group.clone()
    )
    out = gptq.quantize(linear.weight, lambda w: w)
    assert out.shape == linear.weight.shape


def test_every_registered_layerwise_algorithm_has_the_context_protocol():
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        register_algorithms,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        LayerwiseAlgorithmMixin,
    )
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        LAYERWISE_ALGO_REGISTRY,
    )

    register_algorithms()
    for name, item in LAYERWISE_ALGO_REGISTRY.items().items():
        assert issubclass(item.target, LayerwiseAlgorithmMixin), name
        assert callable(getattr(item.target, 'set_context', None)), name
        assert hasattr(item.target, 'context'), name


def test_let_context_protocol_and_freeze():
    from amct_pytorch.classic.quantize_layerwise.algorithms import (
        WeightAlgoContext,
    )

    let = LET(SimpleNamespace(), SimpleNamespace(dim_size=4))
    assert let.context is None
    context = WeightAlgoContext(layer_name='l0')
    let.set_context(context)
    assert let.context is context

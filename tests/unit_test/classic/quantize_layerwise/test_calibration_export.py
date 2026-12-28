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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.algorithms import register_algorithms
from amct_pytorch.classic.quantize_layerwise.algorithms.base import WeightAlgoContext
from amct_pytorch.classic.quantize_layerwise.algorithms import (
    LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.gptq_module import GPTQuant
from amct_pytorch.classic.quantize_op.linear_awq_module import LinearAWQuant
from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant
from amct_pytorch.classic.quantize_op.smooth_quant_module import SmoothQuant
from amct_pytorch.quantization.dtypes import register_dtype

register_dtype()
register_algorithms()

HIDDEN = 32
OUT = 16
BATCH_NUM = 3

WEIGHT_ONLY = {
    'batch_num': BATCH_NUM,
    'inputs_cfg': {'enable_quant': False},
    'weights_cfg': {
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'channel',
        'group_size': None,
    },
    'algorithm': {},
}

ACTIVATION = {
    'batch_num': BATCH_NUM,
    'inputs_cfg': {
        'enable_quant': True,
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'token',
        'dynamic': True,
    },
    'weights_cfg': {
        'quant_type': 'int8',
        'symmetric': True,
        'strategy': 'channel',
        'group_size': None,
    },
    'algorithm': {},
}


def _seed():
    torch.manual_seed(0)
    weight = torch.randn(OUT, HIDDEN, dtype=torch.bfloat16)
    inputs = [torch.randn(2, 6, HIDDEN, dtype=torch.bfloat16) for _ in range(BATCH_NUM)]
    return weight, inputs


def _args():
    return SimpleNamespace(
        quant_dtype='int',
        w_bits=8,
        block_size_col=128,
        scale_dtype='fp32',
        w_size=(OUT, HIDDEN),
    )


def _classic(cls, config):
    weight, inputs = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    module = cls(linear, 'q_proj', config)
    for batch in inputs:
        module(batch)
    return module.export_quant_params()


def _cli(name, config):
    weight, inputs = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    algorithm = ALGO_REGISTRY.get_item(name).target(_args(), 8, context=context)
    algorithm.calibrate(linear.weight, inputs)
    return algorithm.export_deploy_params()


def _assert_same(tag, classic_out, cli_out, exact=True):
    classic_tensors, classic_meta = classic_out
    cli_tensors, cli_meta = cli_out
    assert sorted(classic_tensors) == sorted(cli_tensors), tag
    assert classic_meta == cli_meta, tag
    for key in classic_tensors:
        actual = cli_tensors[key]
        expected = classic_tensors[key]
        assert actual.dtype == expected.dtype, (tag, key, actual.dtype, expected.dtype)
        assert tuple(actual.shape) == tuple(expected.shape), (tag, key)
        if exact:
            assert torch.equal(actual, expected), (tag, key)
        else:
            assert torch.allclose(actual.float(), expected.float(), atol=1e-9), (
                tag,
                key,
            )


@pytest.mark.parametrize(
    'name, classic_cls, config',
    [
        ('minmax', MinMaxQuant, WEIGHT_ONLY),
        ('minmax', MinMaxQuant, ACTIVATION),
        ('awq', LinearAWQuant, {**WEIGHT_ONLY, 'algorithm': {'awq': {'grids_num': 4}}}),
        (
            'smoothquant',
            SmoothQuant,
            {**ACTIVATION, 'algorithm': {'smoothquant': {'smooth_strength': 0.5}}},
        ),
    ],
)
def test_the_export_matches_the_classic_module_bit_for_bit(name, classic_cls, config):
    """An exporter that drifts writes a model that quantizes differently."""
    _assert_same(name, _classic(classic_cls, config), _cli(name, config))


def test_gptq_exports_the_solved_weight_and_its_factors():
    """GPTQ is accepted to within float noise, for a reason worth recording."""
    _assert_same(
        'gptq', _classic(GPTQuant, WEIGHT_ONLY), _cli('gptq', WEIGHT_ONLY), exact=False
    )


def test_a_weight_only_recipe_needs_no_calibration_pass():
    """The exporter solves what the passes never saw."""
    weight, _ = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=WEIGHT_ONLY
    )
    algorithm = ALGO_REGISTRY.get_item('minmax').target(_args(), 8, context=context)
    algorithm.calibrate(linear.weight, [])

    tensors, _ = algorithm.export_deploy_params()
    assert 'scale_w' in tensors
    assert tensors['scale_w'].dtype == torch.float32


def test_an_activation_recipe_without_passes_is_rejected():
    """Silently exporting a scale_w-only unit would deploy an uncalibrated layer."""
    weight, _ = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=ACTIVATION
    )
    algorithm = ALGO_REGISTRY.get_item('minmax').target(_args(), 8, context=context)
    with pytest.raises(RuntimeError, match='under-calibrated'):
        algorithm.calibrate(linear.weight, [])


@pytest.mark.parametrize(
    'name, config',
    [
        ('minmax', {'inputs_cfg': {'enable_quant': False}}),
        ('gptq', {'inputs_cfg': {'enable_quant': False}}),
    ],
)
def test_a_recipe_without_inputs_cfg_is_not_mistaken_for_activation_quant(name, config):
    """``enable_quant`` absent means "no activation quantization" everywhere else."""
    full = {
        'batch_num': BATCH_NUM,
        'weights_cfg': WEIGHT_ONLY['weights_cfg'],
        'algorithm': {},
        **config,
    }
    weight, inputs = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=full
    )
    algorithm = ALGO_REGISTRY.get_item(name).target(_args(), 8, context=context)
    algorithm.calibrate(linear.weight, inputs if name == 'gptq' else [])
    tensors, _ = algorithm.export_deploy_params()
    assert 'scale_w' in tensors
    assert 'scale_d' not in tensors


def _fake_quant_tensor(tensor, dst_dtype, scale=None, offset=None, group_size=None):
    """CPU stand-in for the NPU-only fp8 cast used by the progressive path."""
    from amct_pytorch.common.utils.vars import FLOAT8_E4M3FN

    if dst_dtype == FLOAT8_E4M3FN:
        return (tensor / scale).to(torch.float8_e4m3fn).to(torch.float32), None
    raise AssertionError(dst_dtype)


def _fp8_fp4_config(name, group_size):
    if name == 'minmax':
        return {
            **WEIGHT_ONLY,
            'inputs_cfg': {
                'enable_quant': True,
                'quant_type': 'float8_e4m3fn',
                'symmetric': True,
                'strategy': 'tensor',
                'dynamic': None,
            },
            'weights_cfg': {
                'quant_type': 'float4_e2m1',
                'symmetric': True,
                'strategy': 'group',
                'group_size': group_size,
            },
        }
    return {
        **ACTIVATION,
        'inputs_cfg': {
            'enable_quant': True,
            'quant_type': 'float8_e4m3fn',
            'symmetric': True,
            'strategy': 'tensor',
            'dynamic': None,
        },
        'weights_cfg': {
            'quant_type': 'float4_e2m1',
            'symmetric': True,
            'strategy': 'group',
            'group_size': group_size,
        },
        'algorithm': {'smoothquant': {'smooth_strength': 0.5}},
    }


@pytest.mark.parametrize('group_size', [32, 64, 128, 256])
@pytest.mark.parametrize(
    'name, classic_cls',
    [('minmax', MinMaxQuant), ('smoothquant', SmoothQuant)],
)
def test_fp8_fp4_progressive_scales_match_classic_and_reload(
    monkeypatch, name, classic_cls, group_size
):
    """fp8 act x fp4 weight exports scale_w1/scale_w2, not a None scale_w."""
    from amct_pytorch.classic.quantize_op import utils as classic_utils
    from amct_pytorch.classic.quantize_layerwise.artifact_convert import (
        checked_export,
        load_reload_module,
    )

    config = _fp8_fp4_config(name, group_size)
    monkeypatch.setattr(classic_utils, 'quant_tensor', _fake_quant_tensor)
    classic_tensors, _ = _classic(classic_cls, config)
    cli_tensors, cli_non_tensor = _cli(name, config)
    expected_keys = ['scale_d', 'scale_w1', 'scale_w2']
    if name == 'smoothquant':
        expected_keys = ['scale', 'scale_d', 'scale_w1', 'scale_w2']
    assert sorted(classic_tensors) == sorted(cli_tensors) == sorted(expected_keys)
    expected_groups = (OUT * HIDDEN) // group_size
    assert tuple(cli_tensors['scale_w2'].shape) == (expected_groups, 1)
    for key in classic_tensors:
        assert torch.equal(classic_tensors[key], cli_tensors[key]), key

    weight, _ = _seed()
    linear = nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)
    linear.weight.data = weight.clone()
    tensors, non_tensor, _, reference = checked_export(
        (cli_tensors, cli_non_tensor),
        name,
        linear,
        'q_proj',
        config,
    )
    reloaded = load_reload_module(reference, tensors, non_tensor)
    assert reloaded.module.scale_w is None
    assert torch.equal(reloaded.module.scale_w1, cli_tensors['scale_w1'])


def test_awq_mxfp4_weights_skip_scale_w_and_export_scale_only():
    """mxfp4 self-scales: AWQ must not call the int scale/offset helper."""
    from amct_pytorch.classic.quantize_op.linear_awq_module import LinearAWQuant

    config = {
        'batch_num': BATCH_NUM,
        'inputs_cfg': {'enable_quant': False},
        'weights_cfg': {
            'quant_type': 'mxfp4_e2m1',
            'symmetric': True,
            'strategy': 'group',
            'group_size': 32,
        },
        'algorithm': {'awq': {'grids_num': 4}},
    }
    classic_tensors, classic_meta = _classic(LinearAWQuant, config)
    cli_tensors, cli_meta = _cli('awq', config)
    assert classic_meta == cli_meta
    assert sorted(classic_tensors) == sorted(cli_tensors) == ['scale']
    assert torch.equal(classic_tensors['scale'], cli_tensors['scale'])

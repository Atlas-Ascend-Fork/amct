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

from amct_pytorch.classic.quantize_layerwise.algorithms import register_algorithms
from amct_pytorch.classic.quantize_layerwise.algorithms.base import WeightAlgoContext
from amct_pytorch.classic.quantize_layerwise.algorithms import (
    LAYERWISE_ALGO_REGISTRY as ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.generic_linear_module import (
    GenericLinearQuant,
)
from amct_pytorch.common.utils.quant_util import quant_dequant_weight
from amct_pytorch.quantization.dtypes import register_dtype

register_dtype()
register_algorithms()

HIDDEN = 32
OUT = 16
CONFIG = {
    'batch_num': 2,
    'inputs_cfg': {'enable_quant': False},
    'weights_cfg': {
        'quant_type': 'int4',
        'symmetric': True,
        'strategy': 'channel',
        'group_size': None,
    },
    'algorithm': {},
}


def _linear():
    torch.manual_seed(0)
    return nn.Linear(HIDDEN, OUT, bias=False, dtype=torch.bfloat16)


def _args(linear):
    return SimpleNamespace(
        quant_dtype='int',
        w_bits=4,
        block_size_col=128,
        scale_dtype='fp32',
        w_size=tuple(linear.weight.shape),
    )


def _algorithm(linear, offset=0.7):
    """An AutoRound instance whose ``v`` is trained to a fixed offset."""
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=CONFIG
    )
    algorithm = ALGO_REGISTRY.get_item('autoround').target(
        _args(linear), 4, context=context
    )
    with torch.no_grad():
        algorithm.value.fill_(offset)
    return algorithm


def _dequantized(algorithm, linear):
    """The weight the deploy operator sees for this trained state."""
    clipped, v = algorithm.prepare_deploy_weight(linear.weight.data)
    qmax = 2 ** (algorithm.bits - 1) - 1
    scale = (torch.abs(clipped).max(dim=1, keepdim=True)[0] / qmax).clamp_min(1e-9)
    quantized = torch.round(clipped / scale + v).clamp(-qmax, qmax)
    return quantized * scale


def test_the_export_carries_the_rounded_weight():
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, non_tensor = algorithm.export_deploy_params()

    assert sorted(tensors) == ['scale_w', 'weight']
    assert non_tensor == {}
    assert torch.equal(tensors['weight'], _dequantized(algorithm, linear))
    assert not torch.equal(tensors['weight'], linear.weight.data)


def test_the_trained_offset_reaches_the_unit():
    """Guards the premise: the export really depends on what training learned."""
    linear = _linear()
    low, _ = _algorithm(linear, offset=-0.4).export_deploy_params()
    high, _ = _algorithm(linear, offset=0.6).export_deploy_params()
    assert not torch.equal(low['weight'], high['weight'])


def test_the_exported_weight_re_rounds_to_the_integers_training_chose():
    """The reload has no ``v``: it must read the decision back off the weight."""
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, _ = algorithm.export_deploy_params()

    qmax = 2 ** (algorithm.bits - 1) - 1
    clipped, v = algorithm.prepare_deploy_weight(linear.weight.data)
    step = (torch.abs(clipped).max(dim=1, keepdim=True)[0] / qmax).clamp_min(1e-9)
    trained = torch.round(clipped / step + v).clamp(-qmax, qmax)

    reloaded = torch.round(tensors['weight'].float() / tensors['scale_w']).clamp(
        -qmax, qmax
    )
    assert torch.equal(reloaded, trained)


def test_the_scale_is_the_grid_the_offset_rounded_on():
    """The reload re-rounds with this factor, so it must be the training grid.

    The classic symmetric helper widens the scope to ``2**(bits-1)`` when the
    negative side dominates; a reload using that factor would recover different
    integers than training chose.
    """
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, _ = algorithm.export_deploy_params()

    clipped, _ = algorithm.prepare_deploy_weight(linear.weight.data)
    qmax = 2 ** (algorithm.bits - 1) - 1
    expected = (clipped.abs().max(dim=1, keepdim=True)[0] / qmax).clamp_min(1e-9)
    assert torch.equal(tensors['scale_w'], expected.to(torch.float32))


def test_the_rounding_survives_a_reload():
    """The unit alone must reproduce the trained layer, from the float model."""
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, non_tensor = algorithm.export_deploy_params()

    module = GenericLinearQuant(
        linear, 'q_proj', dict(CONFIG, algorithm={'autoround': {}})
    )
    module.load_quant_params(tensors, non_tensor)
    assert torch.equal(module.weight.data, tensors['weight'])
    assert torch.equal(module.scale_w, tensors['scale_w'])

    inputs = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(
        inputs,
        quant_dequant_weight(
            tensors['weight'], 'int4', tensors['scale_w'], tensors.get('offset_w'), None
        ),
    )
    assert torch.equal(module(inputs), expected)


def test_an_algorithm_built_without_a_layer_exports_nothing():
    """The command-line path builds these before any layer exists.

    It reads ``export_ptq_params`` (the offsets) instead; returning ``None``
    keeps the two paths from being confused for each other.
    """
    algorithm = ALGO_REGISTRY.get_item('autoround').target(_args(_linear()), 4)
    assert algorithm.export_deploy_params() is None


def test_export_without_a_recipe_is_rejected():
    """The dtype and granularity decide the scale, so the recipe must be present."""
    linear = _linear()
    context = WeightAlgoContext(ori_module=linear, layer_name='q_proj')
    algorithm = ALGO_REGISTRY.get_item('autoround').target(
        _args(linear), 4, context=context
    )
    with pytest.raises(RuntimeError, match='per-layer recipe'):
        algorithm.export_deploy_params()


def test_an_asymmetric_weight_recipe_is_rejected():
    """Its offset is the quant zero point, which the reload cannot re-derive."""
    linear = _linear()
    config = dict(
        CONFIG,
        weights_cfg=dict(CONFIG['weights_cfg'], symmetric=False),
    )
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    algorithm = ALGO_REGISTRY.get_item('autoround').target(
        _args(linear), 4, context=context
    )
    with pytest.raises(RuntimeError, match='symmetric'):
        algorithm.export_deploy_params()


def test_a_reload_without_a_unit_refuses_to_fake_quant():
    """A silent pass would deploy an untrained layer and look successful."""
    linear = _linear()
    module = GenericLinearQuant(
        linear, 'q_proj', dict(CONFIG, algorithm={'autoround': {}})
    )
    with pytest.raises(RuntimeError, match='trains with gradients'):
        module(torch.randn(2, HIDDEN, dtype=torch.bfloat16))

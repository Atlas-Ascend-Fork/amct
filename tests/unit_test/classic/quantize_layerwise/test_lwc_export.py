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


def _algorithm(linear, min_factor=1.2, max_factor=0.9):
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=CONFIG
    )
    algorithm = ALGO_REGISTRY.get_item('lwc').target(_args(linear), 4, context=context)
    with torch.no_grad():
        algorithm.clip_factor_min.fill_(min_factor)
        algorithm.clip_factor_max.fill_(max_factor)
    return algorithm


def test_the_export_carries_the_clipped_weight():
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, non_tensor = algorithm.export_deploy_params()

    assert sorted(tensors) == ['scale_w', 'weight']
    assert non_tensor == {}
    expected = algorithm.apply_clip(linear.weight.data)
    assert torch.equal(tensors['weight'], expected)
    assert not torch.equal(tensors['weight'], linear.weight.data)


def test_the_scale_is_measured_on_the_clipped_weight():
    """Measuring the source weight would deploy a scale the clip invalidated."""
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, _ = algorithm.export_deploy_params()

    expected = (
        (tensors['weight'].abs().max(dim=1, keepdim=True)[0] / 7)
        .clamp_min(1e-9)
        .to(torch.float32)
    )
    assert torch.equal(tensors['scale_w'], expected)

    source_scale = (linear.weight.data.abs().max(dim=1, keepdim=True)[0] / 7).clamp_min(
        1e-9
    )
    assert not torch.equal(tensors['scale_w'], source_scale)


def test_the_clipping_survives_a_reload():
    """The unit alone must reproduce the trained layer, from the float model."""
    linear = _linear()
    algorithm = _algorithm(linear)
    tensors, non_tensor = algorithm.export_deploy_params()

    module = GenericLinearQuant(linear, 'q_proj', dict(CONFIG, algorithm={'lwc': {}}))
    module.load_quant_params(tensors, non_tensor)
    assert torch.equal(module.scale_w, tensors['scale_w'])
    assert torch.equal(module.weight.data, tensors['weight'])

    inputs = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(
        inputs,
        quant_dequant_weight(
            tensors['weight'], 'int4', tensors['scale_w'], tensors.get('offset_w'), None
        ),
    )
    assert torch.equal(module(inputs), expected)


def test_an_untrained_algorithm_still_exports_the_initial_clip():
    """Stated, not hidden: an untrained unit is a valid (soft) clip.

    ``sigmoid(4.0)`` is 0.98, so the initial factors clip almost nothing. This
    is what the CLI does too -- it does not check whether training ran -- so
    refusing here would make the two paths disagree about the same factors.
    What must not happen is this unit being mistaken for a trained one; that is
    the caller's decision, and the pipeline only exports after a solve.
    """
    linear = _linear()
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=CONFIG
    )
    untrained = ALGO_REGISTRY.get_item('lwc').target(_args(linear), 4, context=context)
    tensors, _ = untrained.export_deploy_params()
    clipped = tensors['weight']
    # Soft clip: the range narrows slightly but nothing is removed outright.
    assert not torch.equal(clipped, linear.weight.data)
    assert float(clipped.abs().max()) <= float(linear.weight.data.abs().max())


def test_an_algorithm_built_without_a_layer_exports_nothing():
    """The command-line path builds these before any layer exists.

    It reads ``export_ptq_params`` (clip factors) instead; returning ``None``
    keeps the two paths from being confused for each other.
    """
    algorithm = ALGO_REGISTRY.get_item('lwc').target(_args(_linear()), 4)
    assert algorithm.export_deploy_params() is None


def test_export_without_a_recipe_is_rejected():
    """The granularity and dtype decide the scale, so the recipe must be present."""
    linear = _linear()
    context = WeightAlgoContext(ori_module=linear, layer_name='q_proj')
    algorithm = ALGO_REGISTRY.get_item('lwc').target(_args(linear), 4, context=context)
    with pytest.raises(RuntimeError, match='per-layer recipe'):
        algorithm.export_deploy_params()


@pytest.mark.parametrize('min_factor, max_factor', [(1.2, 0.9), (0.5, 0.5), (3.0, 1.0)])
def test_different_clip_factors_produce_different_units(min_factor, max_factor):
    """Guards the premise: the export really does depend on the trained state."""
    linear = _linear()
    tensors, _ = _algorithm(linear, min_factor, max_factor).export_deploy_params()
    baseline, _ = _algorithm(linear, 1.2, 0.9).export_deploy_params()
    if (min_factor, max_factor) == (1.2, 0.9):
        assert torch.equal(tensors['weight'], baseline['weight'])
    else:
        assert not torch.equal(tensors['weight'], baseline['weight'])

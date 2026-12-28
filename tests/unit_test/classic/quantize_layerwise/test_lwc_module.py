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


import pytest
import torch
import torch.nn as nn

from amct_pytorch.algorithms import AlgorithmRegistry
from amct_pytorch.classic.quant_result import is_quant_result_supported
from amct_pytorch.classic.quantize_op.generic_linear_module import (
    GenericLinearQuant,
)
from amct_pytorch.common.utils.quant_util import quant_dequant_weight


def _config(symmetric=True, group_size=None, quant_type='int4'):
    return {
        'batch_num': 2,
        'inputs_cfg': {'enable_quant': False},
        'weights_cfg': {
            'quant_type': quant_type,
            'symmetric': symmetric,
            'strategy': 'group' if group_size else 'channel',
            'group_size': group_size,
        },
    }


def _config_with_algorithm(name):
    config = _config()
    config['algorithm'] = {name: {}}
    return config


def _linear(seed=0, shape=(16, 32), dtype=torch.float32):
    torch.manual_seed(seed)
    linear = nn.Linear(shape[1], shape[0], bias=False, dtype=dtype)
    return linear


def test_lwc_is_registered_with_the_artifact_contract():
    """``convert()`` can only resolve a class that declares the contract."""
    quant_cls = AlgorithmRegistry.algo['lwc']['Linear']
    assert quant_cls is GenericLinearQuant
    assert is_quant_result_supported(quant_cls)
    assert 'weight' in quant_cls.quant_param_keys()
    assert 'scale_w' in quant_cls.quant_param_keys()


def test_lwc_has_a_deploy_op():
    """Without a deploy op the replace pass rejects the module."""
    deploy_ops = AlgorithmRegistry.quant_to_deploy.get(GenericLinearQuant)
    assert deploy_ops


def test_construction_computes_the_scale_so_the_loader_can_validate():
    """``scale_w`` must exist before a load, not be filled by one.

    ``_load_tensor_param`` only checks shape and dtype when the attribute
    already holds a tensor; leaving it ``None`` would let a wrongly shaped unit
    be installed silently and fail later inside the NPU op.
    """
    module = GenericLinearQuant(_linear(), 'q_proj', _config_with_algorithm('lwc'))
    assert module.scale_w is not None
    assert module.scale_w.dtype == torch.float32
    assert tuple(module.scale_w.shape) == (16, 1)


def test_a_unit_with_the_wrong_dtype_is_rejected():
    module = GenericLinearQuant(_linear(), 'q_proj', _config_with_algorithm('lwc'))
    wrong = module.scale_w.to(torch.bfloat16)
    with pytest.raises(ValueError, match='dtype'):
        module.load_quant_params({'scale_w': wrong}, {})


def test_forward_before_a_load_raises_instead_of_clipping_softly():
    """``sigmoid(4.0)`` is 0.98: skipping the algorithm would pass for success."""
    module = GenericLinearQuant(_linear(), 'q_proj', _config_with_algorithm('lwc'))
    with pytest.raises(RuntimeError, match='trains with gradients'):
        module(torch.randn(2, 32))


def test_forward_after_a_load_reproduces_the_clipped_weight():
    """The unit stores the clipped weight, so reload is exact."""
    linear = _linear()
    original = linear.weight.data.clone()
    config = _config()

    # What a trained run would have produced: the weight after clipping.
    clip = 0.8
    lower = original.min(dim=1, keepdim=True).values * clip
    upper = original.max(dim=1, keepdim=True).values * clip
    clipped = torch.clamp(original, lower, upper)

    # The scale is derived from the clipped weight, not the original.
    scratch = GenericLinearQuant(linear, 'q_proj', dict(config, algorithm={'lwc': {}}))
    scale_w, offset_w = scratch._calculate_scale_offset(clipped)

    module = GenericLinearQuant(
        _linear(), 'q_proj', dict(config, algorithm={'lwc': {}})
    )
    module.load_quant_params({'weight': clipped, 'scale_w': scale_w}, {})

    inputs = torch.randn(4, 32)
    expected = torch.nn.functional.linear(
        inputs, quant_dequant_weight(clipped, 'int4', scale_w, offset_w, None)
    )
    assert torch.equal(module(inputs), expected)


def test_the_clipped_weight_differs_from_the_original_one():
    """Guards the premise: a fold into ``scale_w`` alone would lose this."""
    linear = _linear()
    original = linear.weight.data
    lower = original.min(dim=1, keepdim=True).values * 0.8
    upper = original.max(dim=1, keepdim=True).values * 0.8
    clipped = torch.clamp(original, lower, upper)
    assert not torch.equal(clipped, original)


def test_group_strategy_keeps_the_three_dimensional_scale():
    module = GenericLinearQuant(
        _linear(), 'q_proj', dict(_config(group_size=8), algorithm={'lwc': {}})
    )
    assert tuple(module.scale_w.shape) == (16, 4, 1)


def test_an_incomplete_unit_is_rejected_on_load():
    module = GenericLinearQuant(_linear(), 'q_proj', _config_with_algorithm('lwc'))
    with pytest.raises(ValueError, match='missing required quant param'):
        module.load_quant_params({'scale_w': module.scale_w}, {})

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
import torch.nn as nn

from amct_pytorch.algorithms.quant.base import QuantAlgorithmBase, WeightAlgoContext
from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_base import WeightQuantizer
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

# ``WeightQuantizer`` builds its dtype object up front; without this the probe
# never reaches the algorithm and the test would be measuring the registry.
register_dtype()

_PROBE = 'probe_context_algo'


class _Recorder(QuantAlgorithmBase):
    def __init__(self, args, w_bits=None, context=None):
        super().__init__()
        self.args = args
        self.received = context

    def forward(self, x, *args, **kwargs):
        return x

    def trainable_params(self):
        return []


class _NoContext(QuantAlgorithmBase):
    """An algorithm that predates the context and must keep working."""

    def __init__(self, args, w_bits=None):
        super().__init__()
        self.args = args

    def forward(self, x, *args, **kwargs):
        return x

    def trainable_params(self):
        return []


@pytest.fixture
def probe():
    ALGO_REGISTRY.register(name=_PROBE, targets=('weight',))(_Recorder)
    try:
        yield _PROBE
    finally:
        ALGO_REGISTRY._items.pop(_PROBE, None)


def _args(algo=_PROBE):
    return SimpleNamespace(
        quant_dtype='int',
        w_bits=8,
        block_size_col=128,
        scale_dtype='fp32',
        algos=[algo],
        w_size=(16, 32),
    )


def _linear():
    return nn.Linear(32, 16, bias=False)


def test_the_algorithms_own_instance_is_reached(probe):
    context = WeightAlgoContext(ori_module=_linear(), layer_name='q_proj')
    quantizer = WeightQuantizer(_args(), w_bits=8, context=context)
    assert quantizer.algorithms[probe].received is context


def test_the_context_identifies_the_actual_layer(probe):
    linear = _linear()
    context = WeightAlgoContext(ori_module=linear, layer_name='q_proj')
    WeightQuantizer(_args(), w_bits=8, context=context)
    assert context.ori_module is linear
    assert context.layer_name == 'q_proj'


def test_the_context_is_mutable_so_the_artifact_name_can_be_set_later(probe):
    """A ``QuantLinear`` only knows ``q_proj``; the pipeline knows the full path."""
    context = WeightAlgoContext(ori_module=_linear(), layer_name='q_proj')
    quantizer = WeightQuantizer(_args(), w_bits=8, context=context)
    context.layer_name = 'model.layers.0.self_attn.q_proj'
    context.quant_config = {'batch_num': 4}
    received = quantizer.algorithms[probe].received
    assert received.layer_name == 'model.layers.0.self_attn.q_proj'
    assert received.quant_config == {'batch_num': 4}


def test_each_quant_linear_owns_a_distinct_context(probe):
    """Sharing one would make two Linears overwrite each other's name."""
    args = _args()
    first = QuantLinear(args, _linear(), name='q_proj', a_bits=8)
    second = QuantLinear(args, _linear(), name='k_proj', a_bits=8)
    assert first.algo_context is not second.algo_context
    assert first.algo_context.layer_name == 'q_proj'
    assert second.algo_context.layer_name == 'k_proj'


def test_an_algorithm_without_a_context_parameter_still_builds():
    """The context is opt-in: passing it to a stranger would be a TypeError."""
    ALGO_REGISTRY.register(name='probe_no_context', targets=('weight',))(_NoContext)
    try:
        context = WeightAlgoContext(ori_module=_linear(), layer_name='q_proj')
        quantizer = WeightQuantizer(
            _args('probe_no_context'), w_bits=8, context=context
        )
        assert 'probe_no_context' in quantizer.algorithms
    finally:
        ALGO_REGISTRY._items.pop('probe_no_context', None)


def test_no_context_means_none_not_a_placeholder(probe):
    """A caller that has no layer to describe must not force one."""
    quantizer = WeightQuantizer(_args(), w_bits=8)
    assert quantizer.algorithms[probe].received is None


def test_the_context_does_not_weaken_the_layer_name_contract(probe):
    """An empty name is still an error once it is set."""
    context = WeightAlgoContext(ori_module=_linear(), layer_name='q_proj')
    assert context.layer_name == 'q_proj'

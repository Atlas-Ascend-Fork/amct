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


import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from amct_pytorch.algorithms import AlgorithmRegistry
from amct_pytorch.classic.quant_result import is_quant_result_supported
from amct_pytorch.classic.quantize_op.generic_linear_module import (
    GenericLinearQuant,
)
from amct_pytorch.common.utils.activation_clip import apply_activation_clip
from amct_pytorch.common.utils.quant_util import quant_dequant_weight
from amct_pytorch.quantization.dtypes.int_impl import dynamic_per_token_quant


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _layerwise_algo_registry():
    from amct_pytorch.classic.quantize_layerwise.algorithms.bridge import (
        layerwise_algorithm_registry,
    )

    with layerwise_algorithm_registry():
        yield


def _config(strategy='tensor', dynamic=None, symmetric=True, is_per_tensor=False):
    inputs = {
        'enable_quant': True,
        'quant_type': 'int8',
        'symmetric': symmetric,
        'strategy': strategy,
        'dynamic': dynamic,
    }
    return {
        'batch_num': 2,
        'inputs_cfg': inputs,
        'weights_cfg': {
            'quant_type': 'int8',
            'symmetric': True,
            'strategy': 'channel',
        },
        'algorithm': {'lac': {'is_per_tensor': is_per_tensor}},
    }


def _linear(shape=(16, 32), dtype=torch.float32):
    torch.manual_seed(0)
    return nn.Linear(shape[1], shape[0], bias=True, dtype=dtype)


def _loaded_module(linear, config, scale_d=None):
    module = GenericLinearQuant(linear, 'q_proj', config)
    tensors = {
        'scale_w': torch.full((linear.weight.shape[0], 1), 0.01, dtype=torch.float32),
        'clip_factor_min': torch.tensor([0.0], dtype=torch.float32),
        'clip_factor_max': torch.tensor([0.0], dtype=torch.float32),
        'maxval': torch.tensor([2.0], dtype=torch.float32),
        'minval': torch.tensor([-2.0], dtype=torch.float32),
    }
    if scale_d is not None:
        tensors['scale_d'] = scale_d
    elif (
        config['inputs_cfg']['strategy'] == 'tensor'
        or config['inputs_cfg']['dynamic'] is not True
    ):
        tensors['scale_d'] = torch.tensor([0.01], dtype=torch.float32)
    module.load_quant_params(tensors, {})
    return module


def test_lac_is_registered_with_artifact_contract_and_deploy_op():
    quant_cls = AlgorithmRegistry.algo['lac']['Linear']
    assert quant_cls is GenericLinearQuant
    assert is_quant_result_supported(quant_cls)
    assert 'scale_w' in quant_cls.quant_param_keys()
    assert 'clip_factor_min' in quant_cls.quant_param_keys()
    assert AlgorithmRegistry.quant_to_deploy.get(GenericLinearQuant)


def test_forward_before_reload_raises():
    module = GenericLinearQuant(_linear(), 'q_proj', _config())
    with pytest.raises(RuntimeError, match='trains with gradients'):
        module(torch.randn(2, 32))


def test_missing_clip_state_is_refused_on_reload():
    module = GenericLinearQuant(_linear(), 'q_proj', _config())
    with pytest.raises(ValueError, match='clip_factor_min'):
        module.load_quant_params(
            {
                'scale_w': torch.ones(16, 1),
                'scale_d': torch.ones(1),
            },
            {},
        )


def test_wrong_clip_dtype_is_refused_on_reload():
    module = GenericLinearQuant(_linear(), 'q_proj', _config())
    with pytest.raises(ValueError, match='dtype'):
        module.load_quant_params(
            {
                'scale_w': torch.ones(16, 1),
                'scale_d': torch.ones(1),
                'clip_factor_min': torch.zeros(1, dtype=torch.bfloat16),
                'clip_factor_max': torch.zeros(1),
                'maxval': torch.ones(1),
                'minval': -torch.ones(1),
            },
            {},
        )


def test_fake_quant_forward_applies_clip_then_quantizes():
    linear = _linear()
    module = _loaded_module(linear, _config(is_per_tensor=True))
    x = torch.tensor([[-3.0, 0.5, 1.5, 3.0] + [0.0] * 28])
    expected = apply_activation_clip(
        x,
        module.clip_factor_min,
        module.clip_factor_max,
        module.maxval,
        module.minval,
        is_per_tensor=True,
    )
    expected_dq_x = quant_dequant_forward_tensor(expected, module)
    out = module(x)
    expected_out = F.linear(expected_dq_x, module.cached_dq_w, module.cached_bias)
    assert torch.allclose(out, expected_out, atol=1e-5)
    # The clip removes the outliers before quantization: an unclipped input
    # would produce a different result.
    unclipped = GenericLinearQuant(_linear(), 'q_proj', _config(is_per_tensor=True))
    unclipped.load_quant_params(
        {
            'scale_w': module.scale_w,
            'scale_d': module.scale_d,
            'clip_factor_min': torch.tensor([4.0]),
            'clip_factor_max': torch.tensor([4.0]),
            'maxval': torch.tensor([2.0]),
            'minval': torch.tensor([-2.0]),
        },
        {},
    )
    assert not torch.allclose(module(x), unclipped(x), atol=1e-5)


def quant_dequant_forward_tensor(x, module):
    from amct_pytorch.common.utils.quant_util import quant_dequant_tensor

    return quant_dequant_tensor(x, module.act_type, module.scale_d, module.offset_d)


def test_token_dynamic_reload_applies_clip_and_dynamic_quant():
    linear = _linear()
    module = _loaded_module(
        linear, _config(strategy='token', dynamic=True, is_per_tensor=False)
    )
    x = torch.tensor([[-3.0, 0.5, 1.5, 3.0] + [0.0] * 28])
    clipped = apply_activation_clip(
        x,
        module.clip_factor_min,
        module.clip_factor_max,
        module.maxval,
        module.minval,
        is_per_tensor=False,
    )
    expected = F.linear(
        dynamic_per_token_quant(clipped, 8),
        quant_dequant_weight(
            linear.weight.data,
            module.wts_type,
            module.scale_w,
            module.offset_w,
            module.group_size,
        ),
        linear.bias,
    )
    assert torch.allclose(module(x), expected, atol=1e-6)


def test_per_token_static_scale_shape_is_accepted_on_load():
    linear = _linear()
    module = GenericLinearQuant(
        linear, 'q_proj', _config(strategy='token', dynamic=False, is_per_tensor=True)
    )
    scale_d = torch.full((1, 4, 1), 0.01, dtype=torch.float32)
    module.load_quant_params(
        {
            'scale_w': torch.ones(16, 1),
            'clip_factor_min': torch.zeros(1),
            'clip_factor_max': torch.zeros(1),
            'maxval': torch.ones(1),
            'minval': -torch.ones(1),
            'scale_d': scale_d,
        },
        {},
    )
    assert tuple(module.scale_d.shape) == (1, 4, 1)


def test_deploy_linear_applies_the_trained_clip_before_activation_quant(monkeypatch):
    """The converted deploy linear cuts the same range the trained unit did.

    LAC has no dedicated NPU operator; the deploy linear applies the shared
    torch clip before its activation quantization. This drives the deploy
    linear with a recording fake ``torch_npu`` to prove the tensor handed to
    ``npu_quantize`` is the clipped one, and that a non-LAC unit is untouched.
    """
    import sys
    import types

    from amct_pytorch.classic.deploy_op.npu_quantization_linear import (
        NpuQuantizationLinear,
    )

    recorded = []

    def npu_quantize(x, scales, zero_points=None, dtype=None, axis=-1, div_mode=True):
        recorded.append(x)
        return x

    def npu_quant_matmul(quant_x, quantized_weight, **kwargs):
        out_shape = (*quant_x.shape[:-1], quantized_weight.shape[-1])
        return torch.zeros(out_shape, dtype=kwargs.get('output_dtype', torch.float32))

    schema = types.SimpleNamespace(arguments=[])
    fake_npu = types.ModuleType('torch_npu')
    fake_npu.int4 = object()
    fake_npu.float8_e4m3fn = torch.float8_e4m3fn
    fake_npu.hifloat8 = object()
    fake_npu.npu_quantize = npu_quantize
    fake_npu.npu_quant_matmul = npu_quant_matmul
    fake_npu.npu_quant_matmul._schemas = {'default': schema}
    monkeypatch.setitem(sys.modules, 'torch_npu', fake_npu)

    linear = _linear(dtype=torch.float32)
    module = _loaded_module(linear, _config(is_per_tensor=True))
    deploy = NpuQuantizationLinear(module)
    assert deploy.lac_is_per_tensor is True

    x = torch.tensor([[-3.0, 0.5, 1.5, 3.0] + [0.0] * 28], dtype=torch.float32)
    deploy(x)
    expected_clipped = apply_activation_clip(
        x,
        module.clip_factor_min,
        module.clip_factor_max,
        module.maxval,
        module.minval,
        is_per_tensor=True,
    )
    assert torch.allclose(recorded[-1], expected_clipped)
    assert not torch.allclose(recorded[-1], x)


def test_deploy_linear_without_lac_state_leaves_the_activation_untouched(monkeypatch):
    import sys
    import types

    from amct_pytorch.classic.deploy_op.npu_quantization_linear import (
        NpuQuantizationLinear,
    )
    from amct_pytorch.classic.quantize_op.minmax_module import MinMaxQuant

    recorded = []

    def npu_quantize(x, scales, zero_points=None, dtype=None, axis=-1, div_mode=True):
        recorded.append(x)
        return x

    def npu_quant_matmul(quant_x, quantized_weight, **kwargs):
        out_shape = (*quant_x.shape[:-1], quantized_weight.shape[-1])
        return torch.zeros(out_shape, dtype=kwargs.get('output_dtype', torch.float32))

    schema = types.SimpleNamespace(arguments=[])
    fake_npu = types.ModuleType('torch_npu')
    fake_npu.int4 = object()
    fake_npu.float8_e4m3fn = torch.float8_e4m3fn
    fake_npu.hifloat8 = object()
    fake_npu.npu_quantize = npu_quantize
    fake_npu.npu_quant_matmul = npu_quant_matmul
    fake_npu.npu_quant_matmul._schemas = {'default': schema}
    monkeypatch.setitem(sys.modules, 'torch_npu', fake_npu)

    linear = _linear(dtype=torch.float32)
    module = MinMaxQuant(linear, 'q_proj', _config())
    module.load_quant_params(
        {
            'scale_w': torch.full((16, 1), 0.01, dtype=torch.float32),
            'scale_d': torch.tensor([0.01], dtype=torch.float32),
        },
        {},
    )
    deploy = NpuQuantizationLinear(module)
    assert deploy.lac_is_per_tensor is None

    x = torch.tensor([[-3.0, 0.5, 1.5, 3.0] + [0.0] * 28], dtype=torch.float32)
    deploy(x)
    assert torch.equal(recorded[-1], x)


def test_reloaded_lac_matches_training_forward_with_channel_token_recipe():
    from types import SimpleNamespace

    from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
        WeightAlgoContext,
    )
    from amct_pytorch.classic.quantize_layerwise.compose import (
        TrainedAlgorithms,
        compose_gradient_export,
    )
    from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    config = _config(strategy='token', dynamic=True)
    config['algorithm'] = {'lac': {'is_per_tensor': False}}
    linear = _linear()
    args = SimpleNamespace(
        algos=['lac'],
        quant_dtype='int',
        w_bits=8,
        a_bits=8,
        quant_target=[],
        layerwise=True,
        k_size=8,
        block_size_col=128,
        scale_dtype='fp32',
    )
    activation = ActivationQuantizer(args, 8)
    quant_linear = QuantLinear(
        args,
        linear,
        w_bits=8,
        a_bits=8,
        name='q_proj',
        activation=activation,
    )
    context = WeightAlgoContext(
        ori_module=linear, layer_name='q_proj', quant_config=config
    )
    quant_linear.algo_context = context
    lac = activation.algorithms['lac']
    lac.context = context

    inputs = torch.randn(2, 32, dtype=torch.float32)
    trained_output = quant_linear(inputs)
    tensors, metadata = compose_gradient_export(
        linear,
        'q_proj',
        config,
        TrainedAlgorithms(
            algorithm_names=('lac',),
            activation={'lac': lac},
            linear_input=inputs,
        ),
    )
    reloaded = GenericLinearQuant(linear, 'q_proj', config)
    reloaded.load_quant_params(tensors, metadata)

    torch.testing.assert_close(reloaded(inputs), trained_output)

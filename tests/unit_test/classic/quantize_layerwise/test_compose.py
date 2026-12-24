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

from amct_pytorch.classic.quantize_layerwise.compose import (
    TrainedAlgorithms,
    compose_gradient_export,
)


def _linear(shape=(4, 8), dtype=torch.float32):
    torch.manual_seed(0)
    return nn.Linear(shape[1], shape[0], bias=False, dtype=dtype)


def _weight_config(symmetric=True, quant_type='int4', group_size=None):
    return {
        'weights_cfg': {
            'quant_type': quant_type,
            'symmetric': symmetric,
            'strategy': 'group' if group_size else 'channel',
            'group_size': group_size,
        },
        'inputs_cfg': {'enable_quant': False},
        'algorithm': {},
    }


def _activation_config(
    strategy='tensor',
    dynamic=None,
    symmetric=True,
    quant_type='int8',
    weights_quant_type='int8',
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
            'enable_quant': True,
            'quant_type': quant_type,
            'symmetric': symmetric,
            'strategy': strategy,
            'dynamic': dynamic,
        },
        'algorithm': {},
    }


class _ClipAlgorithm:
    def apply_clip(self, weight):
        return weight * 0.5


class _AutoRoundAlgorithm:
    def export_deploy_for_weight(self, weight, quant_config):
        return weight * 0.5, torch.ones((weight.shape[0], 1))


class _StructureTransform:
    def _get_scale(self, dtype=None, device=None):
        return torch.full((1, 8), 2.0, dtype=dtype or torch.float32, device=device)


class _ClipState:
    def _clip_state(self):
        return {
            'clip_factor_min': torch.tensor([1.0]),
            'clip_factor_max': torch.tensor([2.0]),
            'maxval': torch.tensor([3.0]),
            'minval': torch.tensor([-3.0]),
        }

    def _clipped_range(self):
        return torch.tensor([2.0]), torch.tensor([-2.0])


def test_compose_lwc_exports_clipped_weight_and_scale():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('lwc',), weight={'lwc': _ClipAlgorithm()}
    )

    tensors, metadata = compose_gradient_export(
        linear, 'q_proj', _weight_config(), trained
    )

    assert metadata == {}
    assert torch.equal(tensors['weight'], linear.weight.data * 0.5)
    assert 'scale_w' in tensors


def test_compose_lwc_asymmetric_exports_offset():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('lwc',), weight={'lwc': _ClipAlgorithm()}
    )

    tensors, _ = compose_gradient_export(
        linear, 'q_proj', _weight_config(symmetric=False), trained
    )

    assert 'offset_w' in tensors


def test_compose_lwc_missing_algorithm_raises():
    with pytest.raises(RuntimeError, match='holds no lwc instance'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _weight_config(),
            TrainedAlgorithms(algorithm_names=('lwc',)),
        )


def test_compose_autoround_exports_final_weight_and_scale():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('autoround',),
        weight={'autoround': _AutoRoundAlgorithm()},
    )

    tensors, _ = compose_gradient_export(linear, 'q_proj', _weight_config(), trained)

    assert torch.equal(tensors['weight'], linear.weight.data * 0.5)
    assert 'scale_w' in tensors


def test_compose_autoround_missing_algorithm_raises():
    with pytest.raises(RuntimeError, match='holds no autoround instance'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _weight_config(),
            TrainedAlgorithms(algorithm_names=('autoround',)),
        )


def test_compose_autoround_rejects_asymmetric_recipe():
    trained = TrainedAlgorithms(
        algorithm_names=('autoround',),
        weight={'autoround': _AutoRoundAlgorithm()},
    )

    with pytest.raises(RuntimeError, match='asymmetric weight recipe'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _weight_config(symmetric=False),
            trained,
        )


def test_compose_rejects_unknown_gradient_algorithm():
    with pytest.raises(RuntimeError, match='has no deploy composition rule'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _weight_config(),
            TrainedAlgorithms(algorithm_names=('unknown',)),
        )


def test_compose_progressive_fp8_fp4_exports_two_scales(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.compose as compose_module

    monkeypatch.setattr(
        compose_module,
        'calculate_progressive_weights_scale_factor',
        lambda weight, group_size=None: (
            torch.ones((weight.shape[0], 1)),
            torch.ones((1, 1)),
        ),
    )
    linear = _linear(shape=(16, 32))
    config = _activation_config(
        quant_type='float8_e4m3fn',
        weights_quant_type='float4_e2m1',
        group_size=16,
    )
    config['inputs_cfg']['enable_quant'] = False

    tensors, _ = compose_gradient_export(linear, 'q_proj', config, TrainedAlgorithms())

    assert 'scale_w1' in tensors
    assert 'scale_w2' in tensors
    assert 'scale_w' not in tensors


def test_compose_let_unpaired_exports_identity_scale():
    linear = _linear()
    trained = TrainedAlgorithms(algorithm_names=('let',), structure_unpaired=True)

    tensors, _ = compose_gradient_export(linear, 'q_proj', _weight_config(), trained)

    assert torch.equal(tensors['scale'], torch.ones((1, 8)))
    assert 'scale_w' in tensors


def test_compose_let_missing_transform_raises():
    with pytest.raises(RuntimeError, match='no structure transform was paired'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _weight_config(),
            TrainedAlgorithms(algorithm_names=('let',)),
        )


def test_compose_let_exports_learned_scale_and_scales_weight():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('let',), structure=_StructureTransform()
    )

    tensors, _ = compose_gradient_export(linear, 'q_proj', _weight_config(), trained)

    assert torch.equal(tensors['scale'], torch.full((1, 8), 2.0))


def test_compose_lac_exports_clip_state_and_static_activation_scale():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('lac',), activation={'lac': _ClipState()}
    )

    tensors, _ = compose_gradient_export(
        linear, 'q_proj', _activation_config(), trained
    )

    assert {'clip_factor_min', 'clip_factor_max', 'maxval', 'minval'} <= set(tensors)
    assert 'scale_d' in tensors


def test_compose_lac_token_dynamic_skips_static_activation_scale():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=('lac',), activation={'lac': _ClipState()}
    )

    tensors, _ = compose_gradient_export(
        linear,
        'q_proj',
        _activation_config(strategy='token', dynamic=True),
        trained,
    )

    assert 'maxval' in tensors
    assert 'scale_d' not in tensors


def test_compose_static_activation_derives_scale_from_captured_input():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=(),
        linear_input=torch.tensor([[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]]),
    )

    tensors, _ = compose_gradient_export(
        linear, 'q_proj', _activation_config(), trained
    )

    assert 'scale_d' in tensors


def test_compose_token_activation_uses_per_token_extremes():
    linear = _linear()
    trained = TrainedAlgorithms(
        algorithm_names=(),
        linear_input=torch.randn(2, 3, 8),
    )

    tensors, _ = compose_gradient_export(
        linear,
        'q_proj',
        _activation_config(strategy='token', dynamic=False),
        trained,
    )

    assert 'scale_d' in tensors


def test_compose_static_activation_without_capture_raises():
    with pytest.raises(RuntimeError, match='no captured activation'):
        compose_gradient_export(
            _linear(),
            'q_proj',
            _activation_config(),
            TrainedAlgorithms(algorithm_names=()),
        )


def test_compose_token_dynamic_without_lac_skips_scale_d():
    tensors, _ = compose_gradient_export(
        _linear(),
        'q_proj',
        _activation_config(strategy='token', dynamic=True),
        TrainedAlgorithms(algorithm_names=()),
    )

    assert 'scale_d' not in tensors

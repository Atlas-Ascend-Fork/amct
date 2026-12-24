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

from dataclasses import dataclass, field

import torch

from amct_pytorch.classic.quantize_op.utils import (
    calculate_int_channel_scale,
    calculate_progressive_weights_scale_factor,
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)

__all__ = ['TrainedAlgorithms', 'compose_gradient_export']


@dataclass
class TrainedAlgorithms:
    """The trained algorithm instances behind one planned Linear."""

    algorithm_names: tuple = ()
    weight: dict = field(default_factory=dict)
    activation: dict = field(default_factory=dict)
    structure: object = None
    structure_unpaired: bool = False
    linear_input: object = None


def _activation_extremes(activation, strategy):
    """Per-tensor or per-token ``(max, min)`` as the classic MinMax module does."""
    if strategy == 'tensor':
        return (
            torch.max(activation).reshape(-1),
            torch.min(activation).reshape(-1),
        )
    axes = list(range(activation.dim()))
    axes.pop(-2)
    return (
        torch.amax(activation, dim=tuple(axes), keepdim=True),
        torch.amin(activation, dim=tuple(axes), keepdim=True),
    )


@torch.no_grad()
def compose_gradient_export(linear, layer_name, quant_config, trained):
    """Return ``(tensors, non_tensor)`` composing every algorithm of one Linear."""
    names = tuple(trained.algorithm_names)
    weights_cfg = quant_config.get('weights_cfg') or {}
    inputs_cfg = quant_config.get('inputs_cfg') or {}
    weight = linear.weight.data
    weight_dtype = weight.dtype
    scale = None
    stored_weight = None

    has_let = 'let' in names
    if has_let:
        transform = trained.structure
        if transform is None and trained.structure_unpaired:
            # Unpaired structure Linear: identity scale keeps the schema valid.
            scale = torch.ones(
                (1, weight.shape[1]), dtype=weight_dtype, device=weight.device
            )
        elif transform is None:
            raise RuntimeError(
                "layer '{}' selects let but no structure transform was paired "
                'with it; the learned scale could not be read.'.format(layer_name)
            )
        else:
            scale = transform._get_scale(dtype=weight_dtype, device=weight.device)
            scale = scale.to(device=weight.device, dtype=weight_dtype)
            weight = weight * scale

    auto_round_algo = None
    for name in names:
        if name == 'lwc':
            algorithm = trained.weight.get(name)
            if algorithm is None:
                raise RuntimeError(
                    "layer '{}' selects lwc but its weight quantizer holds no "
                    'lwc instance.'.format(layer_name)
                )
            weight = algorithm.apply_clip(weight)
            stored_weight = weight
        elif name == 'autoround':
            algorithm = trained.weight.get(name)
            if algorithm is None:
                raise RuntimeError(
                    "layer '{}' selects autoround but its weight quantizer "
                    'holds no autoround instance.'.format(layer_name)
                )
            auto_round_algo = algorithm
        elif name in ('lac', 'let'):
            continue
        else:
            raise RuntimeError(
                "layer '{}' uses gradient algorithm '{}', which has no deploy "
                'composition rule.'.format(layer_name, name)
            )

    tensors = {}
    if scale is not None:
        tensors['scale'] = scale.detach().cpu()
    if auto_round_algo is not None:
        final_weight, scale_w = auto_round_algo.export_deploy_for_weight(
            weight, quant_config
        )
        stored_weight = final_weight.to(device=weight.device, dtype=weight_dtype)
        tensors['scale_w'] = scale_w.detach().cpu()
        if weights_cfg.get('symmetric') is False:
            # AutoRound refuses asymmetric weight recipes before returning.
            raise RuntimeError(
                "layer '{}' combines autoround with an asymmetric weight recipe, "
                'which the reload cannot re-round on.'.format(layer_name)
            )
    elif (quant_config.get('inputs_cfg') or {}).get(
        'quant_type'
    ) == 'float8_e4m3fn' and weights_cfg.get('quant_type') == 'float4_e2m1':
        scale_w1, scale_w2 = calculate_progressive_weights_scale_factor(
            weight, group_size=weights_cfg.get('group_size')
        )
        tensors['scale_w1'] = scale_w1.detach().cpu()
        tensors['scale_w2'] = scale_w2.detach().cpu()
    else:
        quant_type = weights_cfg.get('quant_type')
        if (
            weights_cfg.get('strategy') == 'channel'
            and weights_cfg.get('symmetric') is True
            and quant_type in ('int4', 'int8')
        ):
            bits = 4 if quant_type == 'int4' else 8
            scale_w = calculate_int_channel_scale(weight, bits).to(torch.float32)
            offset_w = None
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                weight, quant_config
            )
            scale_w, offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg.get('symmetric'),
                quant_type,
            )
        tensors['scale_w'] = scale_w.detach().cpu()
        if offset_w is not None:
            tensors['offset_w'] = offset_w.detach().cpu()

    if stored_weight is not None:
        tensors['weight'] = stored_weight.detach().cpu()

    inputs_cfg = quant_config.get('inputs_cfg') or {}
    activation_enabled = bool(inputs_cfg) and (
        inputs_cfg.get('enable_quant') is not False
    )
    if not activation_enabled:
        # No activation quantization: no clip point, export the weight unit.
        return tensors, {}

    strategy = inputs_cfg.get('strategy')
    dynamic = inputs_cfg.get('dynamic')
    lac = trained.activation.get('lac')
    if lac is not None:
        state = lac._clip_state()
        for key, value in state.items():
            tensors[key] = value.detach().float().cpu().reshape(1)
        if strategy == 'token' and dynamic is True:
            return tensors, {}
        data_max, data_min = lac._clipped_range()
    else:
        if strategy == 'token' and dynamic is True:
            return tensors, {}
        if trained.linear_input is None:
            raise RuntimeError(
                "layer '{}' has static activation quantization but no captured "
                'activation reached the composition; its scale_d cannot be '
                'derived.'.format(layer_name)
            )
        activation = trained.linear_input
        if scale is not None:
            smooth_x = scale.to(device=activation.device, dtype=activation.dtype)
            activation = activation / smooth_x
        data_max, data_min = _activation_extremes(activation, strategy)

    scale_d, offset_d = calculate_scale_offset(
        data_max,
        data_min,
        inputs_cfg.get('symmetric'),
        inputs_cfg.get('quant_type'),
    )
    tensors['scale_d'] = scale_d.detach().cpu()
    if offset_d is not None:
        tensors['offset_d'] = offset_d.detach().cpu()
    return tensors, {}

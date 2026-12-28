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

import torch

from amct_pytorch.algorithms.quant.auto_clip import LAC as _PublicLAC
from amct_pytorch.algorithms.quant.auto_clip import LWC as _PublicLWC
from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
    LayerwiseAlgorithmMixin,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.utils import (
    calculate_int_channel_scale,
    calculate_progressive_weights_scale_factor,
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)
from amct_pytorch.common.utils.activation_clip import apply_activation_clip


@LAYERWISE_ALGO_REGISTRY.register(
    name="lwc",
    description="Learnable weight clipping",
    targets=("weight",),
    classic_algorithm="lwc",
    requires_activations=False,
    requires_training=True,
)
class LWC(LayerwiseAlgorithmMixin, _PublicLWC):
    """Layerwise LWC wrapper exporting its clipped weight and scale."""

    def __init__(self, args, w_bits=None, context=None):
        super().__init__(args, w_bits=w_bits)
        self.context = context
        self._observe_frozen = False

    def export_deploy_params(self):
        weight = self._current_weight()
        if weight is None:
            return None
        clipped = self.apply_clip(weight)
        quant_config = self._quant_config()
        weights_cfg = quant_config['weights_cfg']
        quant_type = weights_cfg.get('quant_type')
        if (
            weights_cfg.get('strategy') == 'channel'
            and weights_cfg.get('symmetric') is True
            and quant_type in ('int4', 'int8')
        ):
            bits = 4 if quant_type == 'int4' else 8
            scale_w = calculate_int_channel_scale(clipped, bits).to(torch.float32)
            offset_w = None
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                clipped, quant_config
            )
            scale_w, offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg.get('symmetric'),
                quant_type,
            )
        tensors = {'weight': clipped.detach().cpu(), 'scale_w': scale_w}
        if offset_w is not None:
            tensors['offset_w'] = offset_w
        return tensors, {}


@LAYERWISE_ALGO_REGISTRY.register(
    name="lac",
    description="Learnable activation clipping",
    targets=("activation",),
    classic_algorithm="lac",
    requires_activations=True,
    requires_training=True,
)
class LAC(LayerwiseAlgorithmMixin, _PublicLAC):
    """Layerwise LAC wrapper keeping float32 clip state and export metadata."""

    def __init__(self, args, context=None):
        torch.nn.Module.__init__(self)
        self.args = args
        self.is_observe = False
        self.context = context
        self._observe_frozen = False
        self.is_per_tensor = bool(getattr(args, 'is_per_tensor', False))
        self.init_value = 4.0
        self.sigmoid = torch.nn.Sigmoid()
        self.clip_factor_max = torch.nn.Parameter(
            torch.ones((1,)) * self.init_value, requires_grad=True
        )
        self.clip_factor_min = torch.nn.Parameter(
            torch.ones((1,)) * self.init_value, requires_grad=True
        )
        self.register_buffer('maxval', torch.zeros((1,), dtype=torch.float32))
        self.register_buffer('minval', torch.zeros((1,), dtype=torch.float32))
        self._clipped_max = None
        self._clipped_min = None

    def _quant_config(self):
        return getattr(self.context, 'quant_config', None) if self.context else None

    def _bounds(self, device, detach=True):
        factor_min = self.clip_factor_min.detach() if detach else self.clip_factor_min
        factor_max = self.clip_factor_max.detach() if detach else self.clip_factor_max
        return (
            factor_min.float().to(device),
            factor_max.float().to(device),
            self.maxval.detach().float().to(device),
            self.minval.detach().float().to(device),
        )

    def apply_clip(self, x, detach_factors=True):
        factor_min, factor_max, maxval, minval = self._bounds(
            x.device, detach=detach_factors
        )
        return apply_activation_clip(
            x,
            factor_min,
            factor_max,
            maxval,
            minval,
            is_per_tensor=self.is_per_tensor,
        )

    def forward(self, x):
        if x.numel() and self._needs_clipped_range():
            self._accumulate_clipped_range(x.detach())
        return self.apply_clip(x, detach_factors=False)

    def _input_strategy(self):
        inputs_cfg = (self._quant_config() or {}).get('inputs_cfg') or {}
        strategy = inputs_cfg.get('strategy')
        dynamic = inputs_cfg.get('dynamic')
        if strategy is None:
            strategy = getattr(self.args, 'input_strategy', None)
        if dynamic is None:
            dynamic = getattr(self.args, 'input_dynamic', None)
        return strategy, dynamic

    def _needs_clipped_range(self):
        strategy, dynamic = self._input_strategy()
        if strategy is None:
            return False
        return not (strategy == 'token' and dynamic is True)

    def _accumulate_clipped_range(self, activation):
        strategy, _ = self._input_strategy()
        activation = activation.to(torch.float32)
        if strategy == 'tensor':
            batch_max = activation.max().reshape(1)
            batch_min = activation.min().reshape(1)
        else:
            axes = list(range(activation.dim()))
            axes.pop(-2)
            batch_max = activation.amax(dim=tuple(axes), keepdim=True)
            batch_min = activation.amin(dim=tuple(axes), keepdim=True)
        if self._clipped_max is None or tuple(self._clipped_max.shape) != tuple(
            batch_max.shape
        ):
            self._clipped_max = batch_max
            self._clipped_min = batch_min
        else:
            self._clipped_max = torch.maximum(
                self._clipped_max.to(batch_max.device), batch_max
            )
            self._clipped_min = torch.minimum(
                self._clipped_min.to(batch_min.device), batch_min
            )

    @torch.no_grad()
    def calib_forward(self, x, *args, **kwargs):
        if getattr(self, '_observe_frozen', False) or not x.numel():
            return x
        return super().calib_forward(x, *args, **kwargs)

    def _clip_state(self):
        return {
            'clip_factor_min': self.clip_factor_min.detach().float().cpu().reshape(1),
            'clip_factor_max': self.clip_factor_max.detach().float().cpu().reshape(1),
            'maxval': self.maxval.detach().float().cpu().reshape(1),
            'minval': self.minval.detach().float().cpu().reshape(1),
        }

    def _clipped_range(self):
        state = self._clip_state()
        if self.is_per_tensor or self._clipped_max is None:
            data_max = state['maxval'] * torch.sigmoid(state['clip_factor_max'])
            data_min = state['minval'] * torch.sigmoid(state['clip_factor_min'])
            return data_max, data_min
        raw_max = self._clipped_max.detach().to(torch.float32).cpu()
        raw_min = self._clipped_min.detach().to(torch.float32).cpu()
        data_max = torch.maximum(raw_max, torch.zeros_like(raw_max)) * torch.sigmoid(
            state['clip_factor_max']
        )
        data_min = torch.minimum(raw_min, torch.zeros_like(raw_min)) * torch.sigmoid(
            state['clip_factor_min']
        )
        return data_max, data_min

    def export_deploy_params(self):
        linear = getattr(self.context, 'ori_module', None)
        quant_config = getattr(self.context, 'quant_config', None)
        if linear is None or quant_config is None:
            return None
        weights_cfg = quant_config['weights_cfg']
        weight = linear.weight
        tensors = self._clip_state()
        if (
            weights_cfg.get('quant_type') == 'float4_e2m1'
            and (quant_config.get('inputs_cfg') or {}).get('quant_type')
            == 'float8_e4m3fn'
        ):
            scale_w1, scale_w2 = calculate_progressive_weights_scale_factor(
                weight.data, group_size=weights_cfg.get('group_size')
            )
            tensors['scale_w1'] = scale_w1
            tensors['scale_w2'] = scale_w2
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                weight.data, quant_config
            )
            scale_w, offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg.get('symmetric'),
                weights_cfg.get('quant_type'),
            )
            tensors['scale_w'] = scale_w
            if offset_w is not None:
                tensors['offset_w'] = offset_w

        inputs_cfg = quant_config.get('inputs_cfg') or {}
        if inputs_cfg.get('enable_quant') is False or not inputs_cfg:
            return tensors, {}
        if inputs_cfg.get('strategy') == 'token' and inputs_cfg.get('dynamic') is True:
            return tensors, {}
        data_max, data_min = self._clipped_range()
        scale_d, offset_d = calculate_scale_offset(
            data_max,
            data_min,
            inputs_cfg.get('symmetric'),
            inputs_cfg.get('quant_type'),
        )
        tensors['scale_d'] = scale_d
        if offset_d is not None:
            tensors['offset_d'] = offset_d
        return tensors, {}

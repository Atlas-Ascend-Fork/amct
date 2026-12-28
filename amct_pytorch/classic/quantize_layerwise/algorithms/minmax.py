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
import torch

from amct_pytorch.classic.quantize_layerwise.algorithms.calibration import (
    CalibrationAlgorithm,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.utils import (
    calculate_progressive_weights_scale_factor,
    calculate_scale_offset,
    get_weight_min_max_by_granularity,
)
from amct_pytorch.common.utils.vars import FLOAT4_E2M1, FLOAT8_E4M3FN


@LAYERWISE_ALGO_REGISTRY.register(
    name="minmax",
    description="Min/max calibration over weights and, when enabled, activations.",
    targets=("weight",),
    classic_algorithm="minmax",
    requires_activations=False,
    layerwise_only=True,
)
class MinMax(CalibrationAlgorithm):
    """Plain min/max. Weight-only recipes need no calibration pass at all."""

    def __init__(self, args, w_bits=None, context=None):
        super().__init__(args, w_bits=w_bits, context=context)
        self.data_max = None
        self.data_min = None
        self.scale_w = None
        self.offset_w = None
        self.scale_d = None
        self.offset_d = None
        self.scale_w1 = None
        self.scale_w2 = None
        self._weight_solved = False

    @property
    def _inputs_cfg(self):
        return (self.quant_config or {}).get('inputs_cfg') or {}

    @property
    def _weight_only(self):
        enable = self._inputs_cfg.get('enable_quant')
        return enable is False or not self._inputs_cfg

    @property
    def batches_required(self):
        """A weight-only recipe needs none; an activation recipe needs the budget."""
        if not self.has_recipe or self._weight_only:
            return 0
        return (self.quant_config or {}).get('batch_num') or 1

    def _solve_weight(self):
        if self._weight_solved:
            return
        weight = self.weight
        if weight is None:
            raise RuntimeError(
                "layer '{}' selects minmax, which needs the layer weight but was "
                'built without one.'.format(self.layer_name or '<unknown>')
            )
        weights_cfg = self.quant_config['weights_cfg']
        if (
            self._inputs_cfg.get('quant_type') == FLOAT8_E4M3FN
            and weights_cfg.get('quant_type') == FLOAT4_E2M1
        ):
            # Mirror classic MinMaxQuant: fp8 act x fp4 weight uses the
            # two-level progressive scales instead of scale_w/offset_w.
            self.scale_w1, self.scale_w2 = calculate_progressive_weights_scale_factor(
                weight.data, group_size=weights_cfg.get('group_size')
            )
        else:
            weight_min, weight_max = get_weight_min_max_by_granularity(
                weight, self.quant_config
            )
            self.scale_w, self.offset_w = calculate_scale_offset(
                weight_max,
                weight_min,
                weights_cfg['symmetric'],
                weights_cfg['quant_type'],
            )
        self._weight_solved = True

    def _accumulate_weight(self, weight):
        """Observe a pass; solve the weight factors the first time."""
        if not self.has_recipe:
            return
        self._layer_weight = weight
        self._solve_weight()

    def _accumulate_activation(self, activation, weight):
        if self._weight_only:
            return
        batch_max, batch_min = self._activation_extremes(activation)
        if self.data_max is None:
            self.data_max, self.data_min = batch_max, batch_min
        else:
            self.data_max = torch.where(
                batch_max > self.data_max, batch_max, self.data_max
            )
            self.data_min = torch.where(
                batch_min < self.data_min, batch_min, self.data_min
            )

    def _solve(self):
        self._solve_weight()
        if self._weight_only:
            return
        if self.data_max is None:
            raise RuntimeError(
                "layer '{}' asks for activation quantization but no calibration "
                'pass ever reached it.'.format(self.layer_name or '<unknown>')
            )
        self.scale_d, self.offset_d = calculate_scale_offset(
            self.data_max,
            self.data_min,
            self._inputs_cfg['symmetric'],
            self._inputs_cfg['quant_type'],
        )

    def _deploy_params(self):
        tensors = {}
        if self.scale_w1 is not None or self.scale_w2 is not None:
            tensors['scale_w1'] = self.scale_w1
            tensors['scale_w2'] = self.scale_w2
        else:
            if self.scale_w is not None:
                tensors['scale_w'] = self.scale_w
            if self.offset_w is not None:
                tensors['offset_w'] = self.offset_w
        if self.scale_d is not None:
            tensors['scale_d'] = self.scale_d
            if self.offset_d is not None:
                tensors['offset_d'] = self.offset_d
        return tensors, {}

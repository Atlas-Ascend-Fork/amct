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

import copy

from amct_pytorch.algorithms.quant.awq import (
    apply_scale,
    calculate_scale_offset_by_granularity,
    search_scale,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.calibration import (
    CalibrationAlgorithm,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)
from amct_pytorch.common.utils.vars import FLOAT4_E2M1, INT4, INT8


@LAYERWISE_ALGO_REGISTRY.register(
    name="awq",
    description="Search a per-channel scale that protects salient weights.",
    targets=("weight",),
    classic_algorithm="awq",
    requires_activations=True,
    layerwise_only=True,
)
class AWQ(CalibrationAlgorithm):
    """Runs the AWQ grid search once, on the first calibration input."""

    def __init__(self, args, w_bits=None, context=None):
        super().__init__(args, w_bits=w_bits, context=context)
        self.scale = None
        self.scale_w = None
        self.offset_w = None
        self._first_input = None
        self._searched = False

    def _accumulate_weight(self, weight):
        """Nothing per pass: the search reads the weight when it runs."""

    def _accumulate_activation(self, activation, weight):
        if self._first_input is None:
            self._first_input = activation.detach().clone()

    def _solve(self):
        if self._searched:
            return
        module = getattr(self.context, 'ori_module', None)
        if module is None or self._first_input is None:
            raise RuntimeError(
                "layer '{}' selects awq, whose grid search needs the layer input "
                'and the original module; one of them never arrived.'.format(
                    getattr(self.context, 'layer_name', '<unknown>')
                )
            )
        module_copy = copy.deepcopy(module)
        inputs = self._first_input.detach().clone().to(self.weight.device)
        scale_awq = search_scale(inputs, [module_copy], module_copy, self.quant_config)
        apply_scale(scale_awq, module_copy, inputs)
        self.scale = 1 / scale_awq.detach()
        wts_type = (self.quant_config or {}).get('weights_cfg', {}).get('quant_type')
        if wts_type in (INT4, INT8, FLOAT4_E2M1):
            self.scale_w, self.offset_w = calculate_scale_offset_by_granularity(
                module_copy.weight.data, self.quant_config
            )
        self._searched = True

    def _deploy_params(self):
        tensors = {'scale': self.scale}
        if self.scale_w is not None:
            tensors['scale_w'] = self.scale_w
        if self.offset_w is not None:
            tensors['offset_w'] = self.offset_w
        return tensors, {}

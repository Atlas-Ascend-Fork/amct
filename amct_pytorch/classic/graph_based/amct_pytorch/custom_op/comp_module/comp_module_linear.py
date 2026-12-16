#!/usr/bin/env python3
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
import torch  # pylint: disable=E0401
import torch.nn.functional as F  # pylint: disable=E0401

from ....amct_pytorch.custom_op.comp_module.comp_module_base import CompModuleBase
from ....amct_pytorch.common.shift_value.const import FP16_INT8
from ....amct_pytorch.common.shift_value.ste import apply_shift_value_fake_quant


class CompModuleLinear(CompModuleBase):  # pylint: disable=R0903
    """
    Function: Quantization module class after linear encapsulation.
    APIs: __init__, forward
    """

    def __init__(self, *args, **kwargs):
        super(CompModuleLinear, self).__init__(*args, **kwargs)
        if not self.wts_config.get('channel_wise'):
            self.num_scales = 1
        else:
            self.num_scales = self.replaced_module.weight.size(0)
        self._init_output()

    def forward(self, inputs):
        """
        Defines the computation performed at every call.
        Should be overridden by all subclasses.
        """
        compressed_inputs, compressed_weights = super(CompModuleLinear, self).forward(
            inputs
        )

        # Forward
        with torch.enable_grad():
            output = F.linear(
                compressed_inputs, compressed_weights, self.replaced_module.bias
            )

        # shift-value-aware QAT: insert the fixed shift error via STE;
        # the simulation consumes the compressed weight (prune mask /
        # fake quant included), the same operand the proxy forward
        # above was computed with
        shift_value_regime = self.common_config.get('shift_value_regime')
        if shift_value_regime is not None:
            output = apply_shift_value_fake_quant(
                self.replaced_module,
                inputs,
                output,
                shift_value_regime,
                self.common_config.get('fixed_shift_value'),
                weight_quant_info=(
                    self._shift_value_weight_quant_info()
                    if shift_value_regime == FP16_INT8
                    else None
                ),
                sim_weight=compressed_weights,
            )

        return output

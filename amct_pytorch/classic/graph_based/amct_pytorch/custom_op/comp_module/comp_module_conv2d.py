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
import torch
import torch.nn.functional as F

from ....amct_pytorch.custom_op.comp_module.comp_module_base import CompModuleBase
from ....amct_pytorch.common.shift_value.const import FP16_INT8
from ....amct_pytorch.common.shift_value.ste import apply_shift_value_fake_quant


class CompModuleConv2d(CompModuleBase):
    """
    Function: Quantization module class after conv2d encapsulation.
    APIs: __init__, forward
    """

    def __init__(self, *args, **kwargs):
        super(CompModuleConv2d, self).__init__(*args, **kwargs)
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
        compressed_inputs, compressed_weights = super(CompModuleConv2d, self).forward(
            inputs
        )

        # amct_pytorch only support Conv2d with padding_mode 'zeros'
        padding_mode = self.replaced_module.padding_mode
        if 'quant' in self.comp_algs and padding_mode != 'zeros':
            raise RuntimeError(
                'Do not support Conv2d with padding mode {}!'.format(padding_mode)
            )

        # Forward
        with torch.enable_grad():
            output = F.conv2d(
                compressed_inputs,
                compressed_weights,
                self.replaced_module.bias,
                self.replaced_module.stride,
                self.replaced_module.padding,
                self.replaced_module.dilation,
                self.replaced_module.groups,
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

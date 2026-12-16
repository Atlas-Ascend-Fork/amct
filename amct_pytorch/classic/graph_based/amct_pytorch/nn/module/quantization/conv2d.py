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
import torch.nn as nn
from torch.nn import functional as F

from .....amct_pytorch.nn.module.quantization.qat_base import QATBase
from .....amct_pytorch.common.utils.vars_util import INT4, INT8
from .....amct_pytorch.common.shift_value.const import FP16_INT8
from .....amct_pytorch.custom_op.qdq_symbolic import (
    is_dynamo_export,
)


from .....amct_pytorch.common.shift_value.ste import apply_shift_value_fake_quant
from .....amct_pytorch.utils.vars import DST_TYPE

SUPPORTED_DATA_DIMS = 4


class Conv2dQAT(nn.Conv2d, QATBase):
    _float_module = nn.Conv2d
    _supported_weight_dst_types = (INT8, INT4)
    _required_params = (
        "in_channels",
        "out_channels",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "groups",
        "bias",
        "padding_mode",
    )

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode='zeros',
        device=None,
        dtype=None,
        config=None,
    ):
        nn.Conv2d.__init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )
        self.to(device, dtype)
        QATBase.__init__(self, 'Conv2d', device=device, config=config)

    def check_quantifiable(self):
        if self.retrain_enable and self.padding_mode != 'zeros':
            raise ValueError(
                f'Do not support Conv2d with padding mode {self.padding_mode}'
            )
        if (
            self.retrain_weight_config.get(DST_TYPE, INT8) == INT4
            and self.weight.shape[-1] % 2 == 1
        ):
            raise ValueError(
                'Conv2d INT4 weight shape {} has pack axis W (size {}) that is odd.'.format(
                    list(self.weight.shape), self.weight.shape[-1]
                )
            )

    def forward(self, inputs):
        if inputs.dim() != SUPPORTED_DATA_DIMS:
            raise RuntimeError(
                f"Only {SUPPORTED_DATA_DIMS}-dimensional input data is supported."
            )
        quantized_acts, quantized_wts = self.forward_qat(inputs)
        output = F.conv2d(
            quantized_acts,
            quantized_wts,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.shift_value_regime is not None and not is_dynamo_export():
            output = apply_shift_value_fake_quant(
                self,
                inputs,
                output,
                self.shift_value_regime,
                self.fixed_shift_value,
                weight_quant_info=(
                    self._shift_value_weight_quant_info()
                    if self.shift_value_regime == FP16_INT8
                    else None
                ),
            )
        return output

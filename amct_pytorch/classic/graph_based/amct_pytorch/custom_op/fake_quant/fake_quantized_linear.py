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

import numpy as np
import torch  # pylint: disable=E0401
from torch import nn  # pylint: disable=E0401
from torch.nn import functional as F  # pylint: disable=E0401

from .fake_quant import FakeQuant
from .fake_dequant import FakeDeQuant


class FakeQuantizedLinear(nn.Module):  # pylint: disable=R0903, R0902
    """
    Function: Customized torch.nn.Module of the fake quantized linear operator.
    APIs: forward

    For per-group weight quantization, the output is simulated as grouped
    partial sums:

        out[m, n] = data_scale * sum_g( scale_w[n, g]
                     * sum_{k in group g} q_a[m, k] * q_w[n, k] ) + bias[n]

    The bias is added in float *after* the grouped dequantization, because a
    single int32 pre-scaled bias cannot represent a per-group (K-varying)
    dequant scale.
    """

    def __init__(
        self,  # pylint: disable=R0913
        sub_module,
        quant_params,
        layer_name,
        num_bits=8,
    ):
        super().__init__()
        self.sub_module = sub_module
        self.quant_params = quant_params
        self.layer_name = layer_name
        self.fake_quant = FakeQuant(
            scale_d=quant_params['data_scale'],
            offset_d=quant_params['data_offset'],
            num_bits=num_bits,
            layer_name=layer_name,
        )

        strategy = (quant_params or {}).get('quantization_strategy')
        if strategy == 'PER_GROUP':
            group_size = int((quant_params or {}).get('group_size') or 0)
            if group_size <= 0:
                # A PER_GROUP record without a valid group_size cannot be
                # simulated per-group (would divide by zero); fail loudly
                # instead of silently falling back with wrong semantics.
                raise ValueError(
                    "Per-group fakequant layer '{}' requires a positive "
                    'group_size, got {}.'.format(
                        layer_name, (quant_params or {}).get('group_size')
                    )
                )
            self.group_size = group_size
            self.is_per_group = True
        else:
            self.group_size = 0
            self.is_per_group = False

        if self.is_per_group:
            weight_scale = np.asarray(quant_params['weight_scale'], dtype=np.float32)
            num_channels, k = sub_module.weight.shape
            num_groups = (k + self.group_size - 1) // self.group_size
            if weight_scale.ndim == 1:
                if weight_scale.size != num_channels * num_groups:
                    raise ValueError(
                        "Per-group fakequant layer '{}': flattened "
                        'weight_scale size {} does not match '
                        'num_channels*num_groups ({}*{}={}).'.format(
                            layer_name,
                            weight_scale.size,
                            num_channels,
                            num_groups,
                            num_channels * num_groups,
                        )
                    )
                weight_scale = weight_scale.reshape(num_channels, num_groups)
            elif weight_scale.shape != (num_channels, num_groups):
                raise ValueError(
                    "Per-group fakequant layer '{}': weight_scale shape {} "
                    'does not match expected {}.'.format(
                        layer_name,
                        weight_scale.shape,
                        (num_channels, num_groups),
                    )
                )
            # weight_scale: [N, S], one scale per (output channel, group)
            self.register_buffer(
                'weight_scale_pg', torch.from_numpy(weight_scale.copy())
            )
            self.data_scale_pg = float(
                np.asarray(quant_params['data_scale']).reshape(-1)[0]
            )
            self.fake_dequant = None
        else:
            self.fake_dequant = FakeDeQuant(
                scale_d=quant_params['data_scale'],
                scale_w=quant_params['weight_scale'],
                deq_shape=(1, -1),
                layer_name=layer_name,
            )

    def forward(self, inputs):  # pylint: disable=W0221
        """
        Function: fake quantized linear forward function.
        Inputs:
            inputs: input data in torch.tensor.
        """
        int8_out = self.fake_quant(inputs)
        if self.is_per_group:
            return self._forward_per_group(int8_out, inputs.dtype)
        int32_out = self.sub_module(int8_out)
        dequant_out = self.fake_dequant(int32_out).to(inputs.dtype)
        return dequant_out

    def _forward_per_group(self, quant_input, out_dtype):
        """Grouped partial-sum dequantization (方案 A)."""
        weight = self.sub_module.weight.to(dtype=quant_input.dtype)
        k = weight.shape[1]
        group_size = self.group_size
        num_groups = (k + group_size - 1) // group_size
        weight_scale = self.weight_scale_pg.to(
            device=weight.device, dtype=quant_input.dtype
        )
        grouped_out = None
        for group in range(num_groups):
            k_begin = group * group_size
            k_end = min((group + 1) * group_size, k)
            partial = F.linear(
                quant_input[..., k_begin:k_end],
                weight[:, k_begin:k_end],
                None,
            )
            term = partial * weight_scale[:, group]
            grouped_out = term if grouped_out is None else grouped_out + term
        grouped_out = grouped_out * self.data_scale_pg
        if self.sub_module.bias is not None:
            grouped_out = grouped_out + self.sub_module.bias.to(dtype=grouped_out.dtype)
        return grouped_out.to(out_dtype)

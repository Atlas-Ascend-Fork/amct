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

try:
    import hifloat8_cast
except ImportError as e:
    print(f'{e}, please check it')
from amct_pytorch.classic.quantize_op.utils import (
    HIFLOAT8,
    QUANT_SCOPE,
    process_scale,
)
from amct_pytorch.quantize_op.base_quant_module import BaseQuantizeModule


class Hifloat8FakequantLinear(BaseQuantizeModule):
    '''
    input cast to hifloat8
    weight quantize to hifloat8, per-tensor
    '''

    def __init__(self, ori_module, layer_name, quant_config):
        super().__init__(ori_module, layer_name, quant_config)
        self.layer_name = layer_name

        # quantize weight, per-tensor, abs-max scale with zero guard
        # (mirrors calculate_hifloat8_weight_scale in classic quantize_op)
        weight = ori_module.weight
        scale_w = weight.abs().max() / QUANT_SCOPE[HIFLOAT8]
        scale_w, _ = process_scale(scale_w, None, symmetric=True)
        hif8_weight = hifloat8_cast.float_to_hifloat8((weight / scale_w).cpu())
        self.register_buffer(
            'fakequant_weight',
            hifloat8_cast.hifloat8_to_float32(hif8_weight).to(weight) * scale_w,
        )

        # keep bias unchanged
        self.bias = ori_module.bias

    @torch.no_grad()
    def forward(self, x):
        # input cast to hifloat8
        quantized_x = hifloat8_cast.float_to_hifloat8(x.cpu())
        fakequant_x = hifloat8_cast.hifloat8_to_float32(quantized_x).to(x)
        return F.linear(fakequant_x, self.fakequant_weight, self.bias)

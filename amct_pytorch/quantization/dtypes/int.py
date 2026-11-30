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

from __future__ import annotations

import torch
from torch import Tensor
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY
from amct_pytorch.quantization.dtypes.int_impl import (
    weight_quant,
    dynamic_per_token_quant,
)
from amct_pytorch.common.utils.quant_util import (
    INT_4,
    INT_8,
    quant_format_supported,
)


@DTYPE_REGISTRY.register(name="int", description="quant dequant for int")
class QuantDequantInt(torch.nn.Module):
    def __init__(self, bits=8, is_act=False, *args):
        super(QuantDequantInt, self).__init__()
        self.bits = bits
        self.is_act = is_act
        self.is_observe = False
        self._deploy_mod = False

    def fake_quant(self, x: Tensor, v: Tensor = 0.0) -> Tensor:
        if self.is_act:
            x = dynamic_per_token_quant(x, self.bits)
        else:
            x = weight_quant(x, self.bits, v=v)
        return x

    def forward(self, x: Tensor, v: Tensor = 0.0) -> Tensor:
        if self.is_observe or self.bits == 16:
            return x
        quant_type = INT_4 if self.bits == 4 else INT_8
        if (
            x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (self.bits != 4 or x.shape[-1] % 8 == 0)
            and quant_format_supported(quant_type, x.device)
            and not torch.is_grad_enabled()
            and torch.count_nonzero(torch.as_tensor(v)).item() == 0
        ):
            import torch_npu

            ori_dtype = x.dtype
            ori_shape = x.shape
            x = x.reshape(-1, x.shape[-1])
            if ori_dtype == torch.float32:
                x = x.to(torch.float16)
            x_int8, x_pertoken_scale = torch_npu.npu_dynamic_quant(
                x, dst_type=quant_type
            )
            unit_scale = torch.ones(1, dtype=torch.float32, device=x.device)
            x_unpacked_raw = torch_npu.npu_anti_quant(
                x_int8,
                unit_scale,
                dst_dtype=torch.float16,
                src_dtype=quant_type,
            )

            x_dequant = x_unpacked_raw.to(torch.float32) * x_pertoken_scale.unsqueeze(
                -1
            )
            return x_dequant.reshape(ori_shape).to(ori_dtype)

        return self.fake_quant(x, v=v)

    def export_deploy(self, x: Tensor, v: Tensor | float = 0.0):
        qx, scale, bias = weight_quant(x, self.bits, real_quant=True, v=v)
        return {
            "qweight": qx.detach().cpu(),
            "weight_scale": scale.detach().cpu(),
            "weight_bias": bias.detach().cpu() if bias is not None else None,
        }

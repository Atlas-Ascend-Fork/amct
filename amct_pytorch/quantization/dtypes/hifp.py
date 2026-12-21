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

from __future__ import annotations

import torch
from torch import Tensor

from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY
from amct_pytorch.quantization.dtypes.hifp_impl import (
    HIF4_SCALE_FORMAT_E6M2,
    format_from_scale_mbits,
    hifloat8_fake_quant,
    hifloat4_fake_quant,
    scale_mbits_from_format,
)


@DTYPE_REGISTRY.register(name="hifp", description="quant dequant for hifloat")
class QuantDequantHifp(torch.nn.Module):
    def __init__(self, bits=8, is_act=False, *args):
        super(QuantDequantHifp, self).__init__()
        self.bits = bits
        self.is_act = is_act
        self.is_observe = False
        self._deploy_mod = False
        # Optional trailing args from WeightQuantizer / quant_payload:
        # (block_size_col, scale_dtype, hif4_scale_format)
        hif4_scale_format = args[2] if len(args) >= 3 else HIF4_SCALE_FORMAT_E6M2
        self.scale_mbits = scale_mbits_from_format(hif4_scale_format)
        self.hif4_scale_format = format_from_scale_mbits(self.scale_mbits)

    def fake_quant(self, x: Tensor, v: Tensor = 0.0) -> Tensor:
        if self.bits == 8:
            dq = hifloat8_fake_quant(x)
            return dq.detach() + (x - x.detach())
        elif self.bits == 4:
            quant_dtype = (
                x.dtype
                if x.dtype in (torch.float16, torch.bfloat16)
                else torch.bfloat16
            )
            dq = hifloat4_fake_quant(
                x.to(quant_dtype), scale_mbits=self.scale_mbits
            ).to(x.dtype)
            return dq.detach() + (x - x.detach())
        else:
            raise ValueError(f"HiFloat {self.bits}-bit not supported.")

    def forward(self, x: Tensor, v: Tensor = 0.0) -> Tensor:
        if self.is_observe or self.bits == 16:
            return x
        elif self.bits in (8, 4):
            return self.fake_quant(x, v=v)
        else:
            raise ValueError(f"HiFloat only supports 16/8/4-bit, got {self.bits}.")

    def export_deploy(self, x: Tensor, v: Tensor | float = 0.0):
        if self.bits == 4:
            value, scale = self.deploy(x)
            return {"qweight": value, "scale": scale}
        raise NotImplementedError(
            f"HiFloat-{self.bits} export_deploy is not supported yet."
        )

    def deploy(self, x: Tensor, qdim: int = -1, v: Tensor | float = 0.0):
        if self.bits == 4:
            if self.scale_mbits == 0:
                raise NotImplementedError(
                    "HiF4 E6M0 deploy requires original MXFP4 E8M0 scales; "
                    "use tensorwise deploy with --hif4_scale_format e6m0 "
                    "(see amct_pytorch.quantization.dtypes.hifx4_convert)."
                )
            from amct_pytorch.quantization.dtypes.hifp_impl import hif4_pack

            # Quantize in fp32 (same as pre-pack_bf16 path); avoid truncating
            # rare fp32 Linear weights to bf16 before hif4_pack.
            mat = x.reshape(-1, x.shape[-1]).to(torch.float32)
            scale, value = hif4_pack(mat, scale_mbits=self.scale_mbits)
            return value.contiguous().cpu(), scale.contiguous().cpu()
        raise NotImplementedError(f"HiFloat-{self.bits} deploy is not supported yet.")

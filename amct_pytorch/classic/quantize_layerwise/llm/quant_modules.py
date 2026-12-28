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

import torch.nn as nn

from amct_pytorch.classic.quantize_layerwise.llm.helpers import shared_expert_args
from amct_pytorch.common.models.llm.deepseek.deepseek_v4.quant_module import (
    QuantV4Attention,
)
from amct_pytorch.common.models.llm.hyv3.quant_module import (
    QuantHYV3MLP,
    QuantHYV3MoE,
)


class LayerwiseQuantV4Attention(QuantV4Attention):
    """DeepSeek V4 attention without an unplanned ``wo_a`` quantizer."""

    def __init__(self, quant_args, module):
        super().__init__(quant_args, module)
        if getattr(quant_args, "layerwise", False):
            self.wo_a_weight_quantizer = None


class LayerwiseQuantHYV3MoE(QuantHYV3MoE):
    """HyV3 MoE wrapper preserving layerwise shared-expert algorithms."""

    def __init__(self, args, moe_module):
        # Build the same submodules as the public wrapper, but keep routed
        # experts as-is and pass the layerwise recipe to shared experts.
        nn.Module.__init__(self)
        self.args = args
        self.top_k = moe_module.top_k
        self.gate = moe_module.gate
        self.experts = moe_module.experts
        self.register_buffer(
            "e_score_correction_bias", moe_module.e_score_correction_bias
        )
        self.enable_moe_fp32_combine = moe_module.enable_moe_fp32_combine
        self.shared_experts = QuantHYV3MLP(
            shared_expert_args(args),
            moe_module.shared_experts,
            group="moe.shared",
        )

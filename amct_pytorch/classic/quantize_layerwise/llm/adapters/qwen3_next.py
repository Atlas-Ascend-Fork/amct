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

from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.classic.quantize_layerwise.llm.helpers import (
    log_packed_experts,
    shared_expert_args,
    wrap_shared_expert_gate,
)
from amct_pytorch.classic.quantize_layerwise.llm.quant_apply import apply_quant_to_attn
from amct_pytorch.common.models.llm.common.moe_unpack import find_moe_module
from amct_pytorch.common.models.llm.qwen.moe_common import is_packed_experts
from amct_pytorch.common.models.llm.qwen.qwen3_next.qwen3_next import Qwen3Next
from amct_pytorch.common.models.llm.qwen.qwen3_next.quant_module import (
    QuantQwen3NextAttn,
    QuantQwen3NextLinearAttn,
    QuantQwen3NextMLP,
)


class LayerwiseQwen3Next(LayerwiseAdapterMixin, Qwen3Next):
    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            self.apply_quant_attn(decoder_layer)

        if "moe" in self.quant_target:
            quant_moe = find_moe_module(decoder_layer)
            if quant_moe is not None:
                experts = getattr(quant_moe, "experts", None)
                if experts is not None and is_packed_experts(experts):
                    log_packed_experts(layer_idx)
                shared_expert = getattr(quant_moe, "shared_expert", None)
                if shared_expert is not None and not isinstance(
                    shared_expert, QuantQwen3NextMLP
                ):
                    quant_moe.shared_expert = QuantQwen3NextMLP(
                        shared_expert_args(self.args),
                        shared_expert,
                        group="moe.shared",
                    )
                wrap_shared_expert_gate(self.args, quant_moe)
        return decoder_layer

    def apply_quant_attn(self, decoder_layer):
        layer_type = getattr(decoder_layer, "layer_type", None) or getattr(
            decoder_layer, "block_type", None
        )
        if layer_type == "linear_attention":
            attn_cls = QuantQwen3NextLinearAttn
            quant_attn = getattr(decoder_layer, "linear_attn", None)
            if quant_attn is not None:
                quant_attn.config = self.config
        else:
            attn_cls = QuantQwen3NextAttn
        return apply_quant_to_attn(self.args, decoder_layer, attn_cls)

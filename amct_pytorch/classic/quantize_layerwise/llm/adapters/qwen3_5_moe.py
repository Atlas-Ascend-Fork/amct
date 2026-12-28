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

import torch
from compressed_tensors.utils.safetensors_load import get_weight_mappings
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeTextConfig,
)

from amct_pytorch.classic.quantize_layerwise.llm.adapters.qwen3_5 import (
    LayerwiseQwen35,
)
from amct_pytorch.classic.quantize_layerwise.llm.helpers import (
    log_packed_experts,
    shared_expert_args,
    wrap_shared_expert_gate,
)
from amct_pytorch.common.models.llm.common.base import BaseModel
from amct_pytorch.common.models.llm.common.moe_unpack import find_moe_module
from amct_pytorch.common.models.llm.qwen.moe_common import (
    is_packed_experts,
    pack_gated_expert_weights,
)
from amct_pytorch.common.models.llm.qwen.qwen3_5.qwen3_5 import QuantQwen35MLP
from amct_pytorch.common.models.llm.qwen.qwen3_5.qwen3_5_moe import Qwen3_5Moe


class LayerwiseQwen35Moe(LayerwiseQwen35, Qwen3_5Moe):
    def __init__(self, args):
        self.model_dtype = getattr(args, "model_dtype", None) or torch.bfloat16
        BaseModel.__init__(self, args)
        self.raw_config = self.config
        self.textconfig = Qwen3_5MoeTextConfig
        self._update_config()
        self.num_layers = self.config.num_hidden_layers
        self.cls = Qwen3_5MoeDecoderLayer
        self.model = self.empty_weights_model()
        self._weight_map = get_weight_mappings(self.model_path)
        self.parse_quant_mode()

    def load_layer_weight(self, prefix):
        state_dict = super().load_layer_weight(prefix)
        return pack_gated_expert_weights(state_dict, expert_prefix="mlp.experts")

    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            self.apply_quant_attn(decoder_layer)

        if "moe" not in self.quant_target:
            return decoder_layer
        quant_moe = find_moe_module(decoder_layer)
        if quant_moe is None:
            return decoder_layer

        experts = getattr(quant_moe, "experts", None)
        if experts is not None and is_packed_experts(experts):
            log_packed_experts(layer_idx)
        shared_expert = getattr(quant_moe, "shared_expert", None)
        if shared_expert is not None and not isinstance(shared_expert, QuantQwen35MLP):
            quant_moe.shared_expert = QuantQwen35MLP(
                shared_expert_args(self.args),
                shared_expert,
                group="moe.shared",
            )
        wrap_shared_expert_gate(self.args, quant_moe)
        return decoder_layer

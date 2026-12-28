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
from amct_pytorch.classic.quantize_layerwise.llm.quant_apply import (
    apply_quant_to_attn,
    apply_quant_to_moe_mlp,
)
from amct_pytorch.common.models.llm.qwen.qwen3_5.qwen3_5 import (
    Qwen3_5,
    QuantQwen35MLP,
)
from amct_pytorch.common.models.llm.qwen.qwen3_5.quant_module import (
    QuantQwen35Attn,
    QuantQwen35LinearAttn,
)


class LayerwiseQwen35(LayerwiseAdapterMixin, Qwen3_5):
    def _update_config(self):
        self.raw_config = self.config
        source = getattr(self.config, "text_config", self.config)
        self.config = self.textconfig(**source.to_dict())

    @property
    def _is_multimodal_checkpoint(self):
        return hasattr(getattr(self, "raw_config", None), "text_config")

    def get_layer_weight_prefix(self, layer_idx):
        if self._is_multimodal_checkpoint:
            return f"model.language_model.layers.{layer_idx}."
        return f"model.layers.{layer_idx}."

    def module_prefix(self, layer_idx):
        return f"model.layers.{layer_idx}."

    def _embed_base_prefix(self):
        if self._is_multimodal_checkpoint:
            return "model.language_model."
        return "model."

    def apply_quant_attn(self, decoder_layer):
        layer_type = getattr(decoder_layer, "layer_type", None) or getattr(
            decoder_layer, "block_type", None
        )
        if layer_type == "linear_attention":
            attn_cls = QuantQwen35LinearAttn
            quant_attn = getattr(decoder_layer, "linear_attn", None)
            if quant_attn is not None:
                quant_attn.config = self.config
        else:
            attn_cls = QuantQwen35Attn
        return apply_quant_to_attn(self.args, decoder_layer, attn_cls)

    def apply_quant_moe_mlp(self, decoder_layer):
        return apply_quant_to_moe_mlp(self.args, decoder_layer, cls=QuantQwen35MLP)

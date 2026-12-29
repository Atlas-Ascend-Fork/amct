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
    apply_quant_to_moe_mlp,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.deepseekv3_2 import (
    DeepseekV32,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module import (
    QuantDeepseekV3MLP,
)


class LayerwiseDeepseekV32Mixin(LayerwiseAdapterMixin):
    """Layerwise behavior shared by DeepseekV3.2 and GLM5."""

    _RAW_ATTN_PROJECTIONS = frozenset(
        {
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.kv_b_proj",
            "self_attn.indexer.wk",
            "self_attn.indexer.weights_proj",
        }
    )

    def module_prefix(self, layer_idx):
        """Model-side prefix for matching ``named_modules()`` names."""
        model = getattr(self.model, "model", None)
        if model is not None and hasattr(model, "layers"):
            return f"model.layers.{layer_idx}."
        return f"layers.{layer_idx}."

    def block(self, layer_idx):
        decoder_layer = self.cls(layer_idx, self.config)
        state_dict = self.load_layer_weight(self.get_layer_weight_prefix(layer_idx))
        decoder_layer.load_state_dict(state_dict, strict=True)
        decoder_layer.eval().to(self.model_dtype)
        return decoder_layer

    def layerwise_unit_filter(self, layer_idx, relative_name):
        return relative_name not in self._RAW_ATTN_PROJECTIONS

    def validate_layerwise_recipe(self, algorithm_names):
        if "let" in algorithm_names:
            raise ValueError(
                "algorithm 'let' is not supported by the deepseek_v3_2 adapter: "
                'its quant attention calls the structure transforms manually and '
                'passes structure_transform=None to the projections, so the '
                'learned scale cannot be paired with a per-Linear unit.'
            )
        return None

    def apply_quant_moe_mlp(self, decoder_layer):
        """Wrap MoE MLPs, keeping the layerwise recipe on shared experts."""
        return apply_quant_to_moe_mlp(self.args, decoder_layer, cls=QuantDeepseekV3MLP)

    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            self.apply_quant_attn(decoder_layer)
        if "moe" in self.quant_target:
            self.apply_quant_moe_mlp(decoder_layer)
        if "mlp" in self.quant_target:
            mlp = getattr(decoder_layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "experts"):
                if "moe" in self.quant_target:
                    return decoder_layer
                raise ValueError(
                    "Layer {} of this Deepseek V32 model is a moe layer, which does "
                    "not support quant_target='mlp'.".format(layer_idx)
                )
            if mlp is None:
                raise ValueError(
                    "Layer {} of this Deepseek V32 model has no mlp, which does "
                    "not support quant_target='mlp'.".format(layer_idx)
                )
            self.apply_quant_moe_mlp(decoder_layer)
        return decoder_layer


class LayerwiseDeepseekV32(LayerwiseDeepseekV32Mixin, DeepseekV32):
    pass


__all__ = ['LayerwiseDeepseekV32', 'LayerwiseDeepseekV32Mixin']

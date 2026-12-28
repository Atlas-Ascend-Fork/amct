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
from amct_pytorch.classic.quantize_layerwise.llm.helpers import log_packed_experts
from amct_pytorch.classic.quantize_layerwise.llm.quant_apply import (
    apply_quant_to_attn,
)
from amct_pytorch.common.models.llm.qwen.qwen3.qwen3_moe import Qwen3Moe
from amct_pytorch.common.models.llm.qwen.qwen3.quant_module import (
    QuantQwen3Attn,
    QuantQwen3MLP,
)


class LayerwiseQwen3Moe(LayerwiseAdapterMixin, Qwen3Moe):
    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            apply_quant_to_attn(self.args, decoder_layer, QuantQwen3Attn)
        if "moe" in self.quant_target:
            mlp = getattr(decoder_layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "experts"):
                log_packed_experts(layer_idx)
            elif mlp is not None:
                decoder_layer.mlp = QuantQwen3MLP(self.args, mlp)
        return decoder_layer

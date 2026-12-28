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

from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.common.models.llm.common.moe_unpack import find_moe_module
from amct_pytorch.common.models.llm.common.ptq_units import iter_indexed_units
from amct_pytorch.common.models.llm.longcat.longcat_lite.longcat_lite import (
    LongcatLite,
)
from amct_pytorch.common.models.llm.longcat.longcat_lite.quant_module import (
    QuantLongcatMLA,
    QuantLongcatMLP,
)
from amct_pytorch.common.models.llm.longcat.moe_common import QuantLongcatExperts
from amct_pytorch.common.utils.log import LOGGER


class LayerwiseLongcatLite(LayerwiseAdapterMixin, LongcatLite):
    _PLAIN_MLP_PROJECTIONS = frozenset({"mlp.router.classifier"})

    def layerwise_unit_filter(self, layer_idx, relative_name):
        return relative_name not in self._PLAIN_MLP_PROJECTIONS

    def block(self, layer_idx):
        decoder_layer = self.cls(self.config, layer_idx)
        state_dict = self._load_longcat_layer_weight(layer_idx)
        decoder_layer.load_state_dict(state_dict, strict=True)
        decoder_layer.eval().to(self.model_dtype)
        return decoder_layer

    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            decoder_layer.self_attn = nn.ModuleList(
                [
                    QuantLongcatMLA(self.args, module)
                    for module in decoder_layer.self_attn
                ]
            )
        if "mlp" in self.quant_target:
            decoder_layer.mlps = nn.ModuleList(
                [QuantLongcatMLP(self.args, module) for module in decoder_layer.mlps]
            )
        if "moe" in self.quant_target:
            quant_moe = find_moe_module(decoder_layer)
            if quant_moe is None:
                raise TypeError(
                    "LongCat MoE quantization expects a module with 'experts'."
                )
            if getattr(self.args, "layerwise", False):
                LOGGER.logi(
                    "layer {}: routed MoE experts are packed 3D parameters "
                    "(no per-Linear module); layerwise quantization leaves "
                    "them in float.".format(layer_idx),
                    "layerwise",
                )
            else:
                quant_moe.experts = QuantLongcatExperts(
                    self.args,
                    quant_moe.experts,
                    quant_mlp_cls=QuantLongcatMLP,
                )
        return decoder_layer

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            yield from iter_indexed_units(
                kind="attn",
                name_prefix="self_attn",
                layer_idx=layer_idx,
                items=block.self_attn,
                metadata_fn=lambda index, _: {"input_name": f"attn_{index}"},
            )
            return
        if "moe" in self.quant_target:
            quant_moe = find_moe_module(block)
            experts = getattr(quant_moe, "experts", None)
            if not for_load and hasattr(experts, "iter_ptq_expert_modules"):
                items = experts.iter_ptq_expert_modules()
            elif hasattr(experts, "expert_modules"):
                items = experts.expert_modules
            else:
                return
            yield from iter_indexed_units(
                kind="moe",
                name_prefix="expert",
                layer_idx=layer_idx,
                items=items,
                metadata_fn=lambda index, _: {
                    "expert_idx": index,
                    "input_name": "moe",
                },
            )
            return
        if "mlp" in self.quant_target:
            yield from iter_indexed_units(
                kind="mlp",
                name_prefix="mlp",
                layer_idx=layer_idx,
                items=block.mlps,
                metadata_fn=lambda index, _: {"input_name": f"mlp_{index}"},
            )

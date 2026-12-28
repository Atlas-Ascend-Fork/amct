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
from accelerate import init_empty_weights
from transformers import AutoModelForCausalLM
from tqdm import tqdm

from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.classic.quantize_layerwise.llm.helpers import Catcher
from amct_pytorch.classic.quantize_layerwise.llm.quant_apply import (
    apply_quant_to_moe_mlp,
)
from amct_pytorch.common.models.llm.common.ptq_units import (
    iter_indexed_units,
    make_ptq_unit,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v4.deepseekv4 import (
    DeepseekV4,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_v4.quant_module import (
    QuantV4Expert,
)
from amct_pytorch.classic.quantize_layerwise.llm.quant_modules import (
    LayerwiseQuantV4Attention,
)


class LayerwiseDeepseekV4(LayerwiseAdapterMixin, DeepseekV4):
    _UNIT_TARGET_MARKERS = (
        ("expert", "moe"),
        ("self_attn", "attn-linear"),
        ("linear_attn", "attn-linear"),
        ("attn.", "attn-linear"),
    )
    _RAW_ATTN_PROJECTIONS = frozenset({"attn.wo_a"})
    _EXPERT_BLOCK_PATHS = {
        ".w1": ".gate_proj",
        ".w3": ".up_proj",
        ".w2": ".down_proj",
    }

    def layerwise_unit_filter(self, layer_idx, relative_name):
        return relative_name not in self._RAW_ATTN_PROJECTIONS

    def layerwise_block_path(self, relative_name, layer_idx):
        for source, target in self._EXPERT_BLOCK_PATHS.items():
            if relative_name.endswith(source):
                return relative_name[: -len(source)] + target
        return relative_name

    def block(self, layer_idx):
        if getattr(self, "sharded_block", False):
            return DeepseekV4.block(self, layer_idx)
        return LayerwiseAdapterMixin.block(self, layer_idx)

    def apply_quant_attn(self, decoder_layer):
        decoder_layer.attn = LayerwiseQuantV4Attention(self.args, decoder_layer.attn)
        return decoder_layer

    def apply_quant_moe_mlp(self, decoder_layer):
        # Layerwise keeps shared-expert recipes; public drops them.
        return apply_quant_to_moe_mlp(self.args, decoder_layer.ffn, cls=QuantV4Expert)

    def do_embedding_forward(self, samples, dtype=None, hook_name=None):
        dtype = self.model_dtype if dtype is None else dtype
        outputs = []
        self.load_embed_state_dict()
        layers = self.model.layers
        layers[0] = self.block(0).to(dtype)
        layers[0] = Catcher(layers[0], outputs)
        embed = self.model.embed
        hc_mult = self.model.hc_mult
        with torch.no_grad():
            for inputs in tqdm(
                samples, total=len(samples), desc="Embedding Processing..."
            ):
                try:
                    hidden = embed(inputs)
                    hidden = hidden.unsqueeze(2).repeat(1, 1, hc_mult, 1)
                    layers[0](hidden, start_pos=0, input_ids=inputs)
                except ValueError:
                    pass
        layers[0] = layers[0].module
        self.input_ids = list(samples)
        return outputs

    def empty_weights_model(self):
        with init_empty_weights(include_buffers=True):
            model = AutoModelForCausalLM.from_config(
                self.config,
                trust_remote_code=self.trust_remote_code,
                torch_dtype=self.model_dtype,
            )
        from amct_pytorch.common.models.llm.deepseek.deepseek_v4.modeling.modeling_deepseek_v4 import (
            precompute_freqs_cis,
        )

        precompute_freqs_cis.cache_clear()
        return model

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            yield make_ptq_unit("attn", "attn", layer_idx, block.attn)
            return
        ffn = getattr(block, "ffn", None)
        if ffn is None:
            raise ValueError(f"Unsupported quant target '{self.quant_target}'.")
        if "moe" in self.quant_target:
            yield from iter_indexed_units(
                kind="moe",
                name_prefix="expert",
                layer_idx=layer_idx,
                items=getattr(ffn, "experts", []),
                metadata_fn=lambda expert_idx, _: {"expert_idx": expert_idx},
            )

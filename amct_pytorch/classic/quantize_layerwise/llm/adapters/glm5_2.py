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

import functools

import torch

from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.classic.quantize_layerwise.llm.helpers import (
    log_packed_experts,
    shared_expert_args,
)
from amct_pytorch.classic.quantize_layerwise.llm.quant_apply import (
    apply_quant_to_attn,
)
from amct_pytorch.common.models.llm.common.quant_apply import QuantGatedMLP
from amct_pytorch.common.models.llm.glm.glm5_2.glm5_2 import GLM5_2
from amct_pytorch.common.models.llm.glm.glm5_2.quant_module import (
    QuantGlmMoeDsaAttention,
)
from amct_pytorch.common.models.llm.qwen.moe_common import is_packed_experts


class LayerwiseGLM52(LayerwiseAdapterMixin, GLM5_2):
    _PLAIN_INT_PROJECTIONS = frozenset(
        {
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.indexer.wk",
        }
    )
    _ALWAYS_PLAIN_PROJECTIONS = frozenset(
        {
            "self_attn.kv_b_proj",
            "self_attn.indexer.weights_proj",
        }
    )

    def layerwise_unit_filter(self, layer_idx, relative_name):
        if relative_name in self._ALWAYS_PLAIN_PROJECTIONS:
            return False
        if relative_name in self._PLAIN_INT_PROJECTIONS:
            return getattr(self.args, "quant_dtype", None) == "mxfp"
        return True

    def validate_layerwise_recipe(self, algorithm_names):
        if "let" in algorithm_names:
            raise ValueError(
                "algorithm 'let' is not supported by the glm5_2 adapter: its "
                "attention path cannot pair the learned scale with a per-Linear unit."
            )

    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            apply_quant_to_attn(self.args, decoder_layer, QuantGlmMoeDsaAttention)
        if "moe" in self.quant_target or "mlp" in self.quant_target:
            mlp = getattr(decoder_layer, "mlp", None)
            if mlp is None:
                raise ValueError(f"MLP not found on decoder layer {layer_idx}")
            if hasattr(mlp, "experts") and is_packed_experts(mlp.experts):
                log_packed_experts(layer_idx)
                if hasattr(mlp, "shared_experts"):
                    mlp.shared_experts = QuantGatedMLP(
                        shared_expert_args(self.args),
                        mlp.shared_experts,
                        group="moe.shared",
                    )
            else:
                decoder_layer.mlp = QuantGatedMLP(self.args, mlp, group="mlp")
        return decoder_layer

    def _build_block_for_forward(self, layer_idx, use_quant_block=False):
        block = LayerwiseAdapterMixin._build_block_for_forward(
            self, layer_idx, use_quant_block=use_quant_block
        )
        original_forward = block.forward
        previous_indices = self._dsa_topk_indices
        current_indices = []

        @functools.wraps(original_forward)
        def capture(*args, **kwargs):
            sample_idx = len(current_indices)
            if previous_indices:
                if sample_idx >= len(previous_indices):
                    raise ValueError(
                        f"Missing indexer state for sample {sample_idx} in block {layer_idx}."
                    )
                hidden_states = args[0] if args else kwargs["hidden_states"]
                kwargs["prev_topk_indices"] = previous_indices[sample_idx].to(
                    hidden_states.device
                )
            output = original_forward(*args, **kwargs)
            indices = (
                output[1]
                if isinstance(output, (tuple, list)) and len(output) >= 2
                else None
            )
            if not isinstance(indices, torch.Tensor):
                raise TypeError(f"Block {layer_idx} did not return indexer indices.")
            current_indices.append(indices.detach().cpu())
            self._dsa_topk_indices = current_indices
            return output

        block.forward = capture
        self._active_dsa_pass = current_indices
        return block

    def begin_block_forward_pass(self):
        active = getattr(self, "_active_dsa_pass", None)
        if active is not None:
            active.clear()
            self._dsa_topk_indices = active

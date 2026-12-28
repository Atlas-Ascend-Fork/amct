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
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from amct_pytorch.classic.quantize_layerwise.llm.helpers import Catcher
from amct_pytorch.common.models.llm.common.ptq_units import (
    iter_indexed_units,
    make_ptq_unit,
)


class LayerwiseAdapterMixin:
    """Layerwise-only behavior shared by the model-specific adapters.

    This mixin is intentionally imported by ``classic.quantize_layerwise`` only.
    The public LLM adapters continue to inherit the baseline ``BaseModel``.
    """

    _UNIT_TARGET_MARKERS = (
        ("expert", "moe"),
        ("self_attn", "attn-linear"),
        ("linear_attn", "attn-linear"),
    )

    def __init__(self, args):
        self.model_dtype = getattr(args, "model_dtype", None) or torch.bfloat16
        super().__init__(args)

    def unit_target_markers(self):
        return self._UNIT_TARGET_MARKERS

    def layerwise_unit_filter(self, layer_idx, relative_name):
        return True

    def layerwise_block_path(self, relative_name, layer_idx):
        return relative_name

    def validate_layerwise_recipe(self, algorithm_names):
        return None

    def source_model_type(self, raw_model_config):
        model_config = getattr(getattr(self, "model", None), "config", None)
        model_type = getattr(model_config, "model_type", None)
        if not isinstance(model_type, str) or not model_type.strip():
            if isinstance(raw_model_config, dict):
                model_type = raw_model_config.get("model_type")
        return model_type

    def embed_prefix(self, kind):
        """Return the checkpoint prefix for an embedding-side module."""
        base = self._embed_base_prefix()
        if kind == "embed_tokens":
            return base + "embed_tokens."
        if kind == "norm":
            return base + "norm."
        if kind == "lm_head":
            if bool(getattr(self.config, "tie_word_embeddings", False)):
                return base + "embed_tokens."
            return "lm_head."
        raise ValueError(
            "kind must be one of embed_tokens/norm/lm_head, got {!r}".format(kind)
        )

    def float_model(self):
        return AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self.model_dtype,
        )

    def empty_weights_model(self):
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                self.config,
                trust_remote_code=self.trust_remote_code,
                torch_dtype=self.model_dtype,
            )
        return model

    def block(self, layer_idx):
        decoder_layer = self.cls(self.config, layer_idx)
        state_dict = self.load_layer_weight(self.get_layer_weight_prefix(layer_idx))
        decoder_layer.load_state_dict(state_dict, strict=True)
        decoder_layer.eval().to(self.model_dtype)
        return decoder_layer

    def do_embedding_forward(self, samples, dtype=None, hook_name=None):
        dtype = self.model_dtype if dtype is None else dtype
        outputs = []
        self.load_embed_state_dict()
        layers = getattr(getattr(self.model, "model", None), "layers", None)
        if layers is None:
            layers = self.model.layers
        layers[0] = self.block(0).to(dtype)
        layers[0] = Catcher(layers[0], outputs)
        with torch.no_grad():
            for inputs in tqdm(
                samples, total=len(samples), desc="Embedding Processing..."
            ):
                try:
                    self.model(inputs)
                except ValueError:
                    pass
        catcher = layers[0]
        self.position_ids = catcher.position_ids
        self.position_embeddings = catcher.position_embeddings
        self.attention_mask = catcher.attention_mask
        layers[0] = catcher.module
        return outputs

    def module_prefix(self, layer_idx):
        prefix = self.get_layer_weight_prefix(layer_idx)
        if not isinstance(prefix, str) or not prefix:
            raise NotImplementedError(
                "{} must implement get_layer_weight_prefix() or module_prefix().".format(
                    type(self).__name__
                )
            )
        return prefix

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            layer_type = getattr(block, "layer_type", None) or getattr(
                block, "block_type", None
            )
            attn_name = (
                "linear_attn" if layer_type == "linear_attention" else "self_attn"
            )
            if not hasattr(block, attn_name) and hasattr(block, "attn"):
                attn_name = "attn"
            yield make_ptq_unit("attn", attn_name, layer_idx, getattr(block, attn_name))
            return

        mlp = getattr(block, "mlp", None)
        if mlp is None:
            raise ValueError(f"Unsupported quant target '{self.quant_target}'.")
        if "moe" in self.quant_target:
            experts = getattr(mlp, "experts", [])
            if not for_load and hasattr(experts, "iter_ptq_expert_modules"):
                experts = experts.iter_ptq_expert_modules()
            elif hasattr(experts, "expert_modules"):
                experts = experts.expert_modules
            elif getattr(self.args, "layerwise", False) and not hasattr(
                experts, "__iter__"
            ):
                return
            yield from iter_indexed_units(
                kind="moe",
                name_prefix="expert",
                layer_idx=layer_idx,
                items=experts,
                metadata_fn=lambda expert_idx, _: {"expert_idx": expert_idx},
            )
            return
        if "mlp" in self.quant_target:
            yield make_ptq_unit("mlp", "mlp", layer_idx, mlp)

    def _build_block_for_forward(self, layer_idx, use_quant_block=False):
        if use_quant_block:
            return self.build_quant_block(layer_idx)
        return self.block(layer_idx)

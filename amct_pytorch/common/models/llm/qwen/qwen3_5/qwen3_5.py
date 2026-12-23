# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextConfig,
)

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.base import BaseModel, PtqUnit
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    PLATFORM_QUANT_DTYPES,
)
from amct_pytorch.common.models.llm.common.quant_apply import (
    apply_quant_to_attn,
    apply_quant_to_moe_mlp,
)
from amct_pytorch.common.models.llm.qwen.qwen3_5.quant_module import (
    QuantQwen35Attn,
    QuantQwen35LinearAttn,
    QuantQwen35MLP,
)


# for reference, qwen3.5-4b ppl is 9.5375
@MODEL_REGISTRY.register(
    name="qwen3_5",
    task="llm",
    family="qwen",
    description="Qwen3.5 dense model adapter",
)
class Qwen3_5(BaseModel):
    _LAYER_RE = re.compile(r"model\.(?:language_model\.)?layers\.(\d+)\.(.+)")
    _LINEAR_ATTN_PROJECTIONS = frozenset(
        {
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
            "linear_attn.out_proj",
        }
    )

    def __init__(self, args):
        super().__init__(args)
        self.raw_config = self.config
        self.textconfig = Qwen3_5TextConfig
        self._update_config()
        self.num_layers = self.config.num_hidden_layers
        self.cls = Qwen3_5DecoderLayer
        self.model = self.empty_weights_model()
        self.parse_quant_mode()

    def parse_quant_mode(self):
        if "moe" in self.quant_target:
            raise ValueError(
                "Qwen3.5 < 7B is a dense model and does not support quant_target='moe'."
            )

    @staticmethod
    def get_deploy_capabilities():
        return dict(PLATFORM_QUANT_DTYPES)

    def _is_full_attention_layer(self, layer_idx: int) -> bool:
        layer_types = getattr(self.config, "layer_types", ())
        return (
            layer_idx < len(layer_types) and layer_types[layer_idx] == "full_attention"
        )

    def _is_linear_attention_layer(self, layer_idx: int) -> bool:
        layer_types = getattr(self.config, "layer_types", ())
        return (
            layer_idx < len(layer_types)
            and layer_types[layer_idx] == "linear_attention"
        )

    def _deploy_role(self, name: str) -> str | None:
        match = self._LAYER_RE.fullmatch(name)
        if match is None:
            return None
        layer_idx, suffix = int(match[1]), match[2]
        if not 0 <= layer_idx < int(self.config.num_hidden_layers):
            return None
        if suffix in {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}:
            return "mlp"
        if self._is_full_attention_layer(layer_idx) and suffix in {
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        }:
            return "attn-linear"
        if (
            self._is_linear_attention_layer(layer_idx)
            and suffix in self._LINEAR_ATTN_PROJECTIONS
        ):
            return "attn-linear"
        return None

    def get_deploy_candidates(self, module_names: set[str]) -> set[str]:
        return {name for name in module_names if self._deploy_role(name) is not None}

    def validate_deploy_selection(self, selected: set[str]) -> None:
        unsupported = sorted(
            name for name in selected if self._deploy_role(name) is None
        )
        if unsupported:
            raise ValueError(f"Unsupported Deployment modules: {unsupported}")
        for layer_idx in range(int(self.config.num_hidden_layers)):
            layer_prefix = f"{self.get_layer_weight_prefix(layer_idx)}"
            mlp = {
                layer_prefix + "mlp." + projection
                for projection in ("gate_proj", "up_proj", "down_proj")
            }
            if selected & mlp and not mlp <= selected:
                raise ValueError(
                    f"{type(self).__name__} MLP projections must be selected together at "
                    f"layer {layer_idx}"
                )
            attn = {
                layer_prefix + "self_attn." + projection
                for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
            }
            if (
                self._is_full_attention_layer(layer_idx)
                and selected & attn
                and not attn <= selected
            ):
                raise ValueError(
                    f"{type(self).__name__} full-attention QKVO must be selected together at "
                    f"layer {layer_idx}"
                )

    @cached_property
    def _checkpoint_keys(self):
        """All tensor names in the checkpoint (header/index read, cached)."""
        model_dir = Path(self.model_path)
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, encoding="utf-8") as f:
                return frozenset(json.load(f)["weight_map"])
        with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
            return frozenset(f.keys())

    def get_scale_name(self, weight_name):
        """Return (scale_prefix, scale_inv_name) for locating scale tensors during dequantization."""
        scale_prefix = "_scale"
        base_name = weight_name
        if base_name.endswith("_scale_2"):
            base_name = base_name[: -len("_scale_2")]
        elif base_name.endswith("_scale"):
            base_name = base_name[: -len("_scale")]
        if f"{base_name}_scale_2" in self._checkpoint_keys:
            return scale_prefix, (f"{base_name}_scale", f"{base_name}_scale_2")
        return scale_prefix, f"{base_name}_scale"

    def float_model(self):
        return super().float_model()

    def empty_weights_model(self):
        return super().empty_weights_model()

    @property
    def _is_multimodal_checkpoint(self) -> bool:
        """Whether config.json is the multimodal wrapper (has a text_config)."""
        raw = getattr(self, "raw_config", None)
        if raw is not None:
            return hasattr(raw, "text_config")
        return True

    def get_layer_weight_prefix(self, layer_idx: int) -> str:
        if self._is_multimodal_checkpoint:
            return f"model.language_model.layers.{layer_idx}."
        return f"model.layers.{layer_idx}."

    def module_prefix(self, layer_idx: int) -> str:
        """Module path prefix differs from the checkpoint prefix here."""
        return f"model.layers.{layer_idx}."

    def load_layer_weight(self, prefix):
        return super().load_layer_weight(prefix)

    def load_embed_state_dict(self):
        return super().load_embed_state_dict()

    def block(self, layer_idx):
        return super().block(layer_idx)

    def do_embedding_forward(self, samples, dtype=None, hook_name=None):
        return super().do_embedding_forward(samples, dtype=dtype, hook_name=hook_name)

    def do_block_forward(
        self,
        layer_idx,
        samples,
        hook_name=None,
        use_quant_block=False,
        enable_quant=False,
    ):
        return super().do_block_forward(
            layer_idx,
            samples,
            hook_name=hook_name,
            use_quant_block=use_quant_block,
            enable_quant=enable_quant,
        )

    def do_head_forward(self, inps):
        return super().do_head_forward(inps)

    def build_quant_block(self, layer_idx):
        decoder_layer = self.block(layer_idx)

        if "attn-linear" in self.quant_target or "attn-cache" in self.quant_target:
            self.apply_quant_attn(decoder_layer)
        if "mlp" in self.quant_target:
            self.apply_quant_moe_mlp(decoder_layer)
        return decoder_layer

    def apply_quant_attn(self, decoder_layer):
        # transformers >= 5.20 renamed the per-layer attribute from
        # ``layer_type`` to ``block_type``; both name the same layer_types entry.
        layer_type = getattr(decoder_layer, "layer_type", None) or getattr(
            decoder_layer, "block_type", None
        )
        if layer_type == "linear_attention":
            attn_cls = QuantQwen35LinearAttn
            quant_attn = getattr(decoder_layer, "linear_attn", None)
            quant_attn.config = self.config
        else:
            attn_cls = QuantQwen35Attn
        return apply_quant_to_attn(self.args, decoder_layer, attn_cls)

    def apply_quant_moe_mlp(self, decoder_layer):
        return apply_quant_to_moe_mlp(
            self.args,
            decoder_layer,
            cls=QuantQwen35MLP,
        )

    def iter_ptq_units(self, layer_idx, block, *, for_load=False):
        yield from super().iter_ptq_units(layer_idx, block, for_load=for_load)

    def iter_deploy_bindings(self, layer_idx, block):
        yield from super().iter_deploy_bindings(layer_idx, block)

    def load_unit_inputs(self, data_dir, unit: PtqUnit):
        return super().load_unit_inputs(data_dir, unit)

    def get_block_attention_mask(self, block):
        return None

    def _update_config(self):
        # Multimodal top-level configs nest the text config; text-only
        # checkpoints carry the text config fields directly.
        source = getattr(self.config, "text_config", self.config)
        self.config = self.textconfig(**source.to_dict())

    def _embed_base_prefix(self) -> str:
        if self._is_multimodal_checkpoint:
            return "model.language_model."
        return "model."

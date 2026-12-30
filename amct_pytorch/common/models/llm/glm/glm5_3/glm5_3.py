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
from collections.abc import Mapping
from pathlib import Path

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    validate_deploy_output_dir,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    QuantScheme,
    configured_schemes,
)
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
)

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

_GLM53_QUANT_DTYPES = {
    "A3": frozenset({"int"}),
    "ascend950": frozenset({"int", "mxfp"}),
}


@MODEL_REGISTRY.register(
    name="glm5_3",
    task="llm",
    family="glm",
    description="GLM-5.3 FP8 tensor deployment only",
)
class GLM5_3:
    """Lightweight GLM5.3-Flash (glm5_next) deployment-only adapter."""

    def __init__(self, args):
        self.validate_deploy_args(args)
        self.args = args
        self.model_path = Path(args.model)
        self.output_dir = Path(args.output_dir)
        validate_deploy_output_dir(
            self.model_path, self.output_dir, label="GLM5.3 deployment"
        )
        self.config = json.loads(
            (self.model_path / "config.json").read_text(encoding="utf-8")
        )
        self.safetensors_files = collect_safetensors_files(self.model_path)

    @staticmethod
    def validate_deploy_args(args):
        if getattr(args, "granularity", None) != "tensor":
            raise NotImplementedError("GLM5.3 supports tensor deployment only")
        selection = getattr(args, "deploy_selection", None)
        if selection is not None and selection.uses_structured_rules:
            for scheme in configured_schemes(selection):
                if scheme.quant_dtype == "hifp":
                    raise NotImplementedError(
                        "GLM5.3 tensor deployment does not support hifp yet"
                    )

    @staticmethod
    def get_deploy_capabilities():
        return _GLM53_QUANT_DTYPES

    def _text_config(self):
        return self.config.get("text_config", self.config)

    def _num_layers(self):
        return int(self._text_config().get("num_hidden_layers", 0))

    def _first_dense(self):
        return int(self._text_config().get("first_k_dense_replace", 0))

    def _is_mtp(self, module):
        match = _LAYER_RE.match(module)
        return bool(match and int(match[1]) >= self._num_layers()) or module.startswith(
            "mtp."
        )

    def _is_full_attention_layer(self, layer_idx):
        text_config = self._text_config()
        full = text_config.get("linear_attn_config", {}).get("full_attn_layers", ())
        if layer_idx in full:
            return True
        layer_types = text_config.get("layer_types", ())
        return (
            layer_idx < len(layer_types)
            and layer_types[layer_idx] == "deepseek_sparse_attention"
        )

    def _deploy_role(self, name: str) -> tuple[str, str] | None:
        match = _LAYER_RE.fullmatch(name)
        if match is None:
            return None
        layer_idx, suffix = int(match[1]), match[2]
        if layer_idx >= self._num_layers():
            return None
        if self._is_full_attention_layer(layer_idx) and suffix in {
            "self_attn.q_a_proj",
            "self_attn.q_b_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.o_proj",
        }:
            return "attn-linear", suffix.rsplit(".", 1)[1]
        dense = layer_idx < self._first_dense()
        if dense and suffix in {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}:
            return "mlp", suffix.rsplit(".", 1)[1]
        if not dense:
            if self._text_config().get("n_shared_experts", 0) and suffix in {
                "mlp.shared_experts.gate_proj",
                "mlp.shared_experts.up_proj",
                "mlp.shared_experts.down_proj",
            }:
                return "moe.shared", suffix.rsplit(".", 1)[1]
            expert = re.fullmatch(
                r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)", suffix
            )
            if expert and int(expert[1]) < int(
                self._text_config().get("n_routed_experts", 0)
            ):
                return "moe.routed", expert[2]
        return None

    def get_deploy_candidates(self, module_names: set[str]) -> set[str]:
        return {name for name in module_names if self._deploy_role(name) is not None}

    def validate_deploy_selection(self, selected: set[str]) -> None:
        unsupported = sorted(
            name for name in selected if self._deploy_role(name) is None
        )
        if unsupported:
            raise ValueError(
                f"Unsupported GLM5.3 deployment modules: {unsupported[:20]}"
            )

        def require_pair(first, second):
            if (first in selected) != (second in selected):
                raise ValueError(
                    f"Fused modules must share quantization: {first}, {second}"
                )

        for layer_idx in range(self._num_layers()):
            prefix = f"model.language_model.layers.{layer_idx}."
            if self._is_full_attention_layer(layer_idx):
                require_pair(
                    prefix + "self_attn.q_a_proj",
                    prefix + "self_attn.kv_a_proj_with_mqa",
                )
            mlp = prefix + "mlp."
            if layer_idx < self._first_dense():
                require_pair(mlp + "gate_proj", mlp + "up_proj")
                continue
            require_pair(
                mlp + "shared_experts.gate_proj", mlp + "shared_experts.up_proj"
            )
            expert_prefix = mlp + "experts."
            expected = {
                expert_prefix + f"{expert}.{projection}"
                for expert in range(int(self._text_config().get("n_routed_experts", 0)))
                for projection in ("gate_proj", "up_proj", "down_proj")
            }
            if selected & expected and not expected <= selected:
                raise ValueError(
                    f"Deployment requires all experts and projections in {expert_prefix}"
                )

    def validate_deploy_quant_specs(
        self, module_schemes: Mapping[str, QuantScheme]
    ) -> None:
        """Ensure fused linear pairs and grouped MoE projections share a QuantSpec."""

        def require_same_spec(first: str, second: str) -> None:
            if first in module_schemes and second in module_schemes:
                if module_schemes[first].spec != module_schemes[second].spec:
                    raise ValueError(
                        "Fused modules must share identical QuantSpec: "
                        f"{first}={module_schemes[first].spec}, "
                        f"{second}={module_schemes[second].spec}"
                    )

        num_experts = int(self._text_config().get("n_routed_experts", 0))
        for layer_idx in range(self._num_layers()):
            prefix = f"model.language_model.layers.{layer_idx}."
            if self._is_full_attention_layer(layer_idx):
                require_same_spec(
                    prefix + "self_attn.q_a_proj",
                    prefix + "self_attn.kv_a_proj_with_mqa",
                )
            mlp = prefix + "mlp."
            if layer_idx < self._first_dense():
                require_same_spec(mlp + "gate_proj", mlp + "up_proj")
                continue
            require_same_spec(
                mlp + "shared_experts.gate_proj", mlp + "shared_experts.up_proj"
            )
            expert_prefix = mlp + "experts."
            w13_specs = {
                module_schemes[expert_prefix + f"{expert}.{projection}"].spec
                for expert in range(num_experts)
                for projection in ("gate_proj", "up_proj")
                if expert_prefix + f"{expert}.{projection}" in module_schemes
            }
            if len(w13_specs) > 1:
                raise ValueError(
                    f"Routed expert gate_proj/up_proj in {expert_prefix} must share "
                    f"identical QuantSpec, got {sorted(w13_specs, key=str)}"
                )
            w2_specs = {
                module_schemes[expert_prefix + f"{expert}.down_proj"].spec
                for expert in range(num_experts)
                if expert_prefix + f"{expert}.down_proj" in module_schemes
            }
            if len(w2_specs) > 1:
                raise ValueError(
                    f"Routed expert down_proj in {expert_prefix} must share "
                    f"identical QuantSpec, got {sorted(w2_specs, key=str)}"
                )

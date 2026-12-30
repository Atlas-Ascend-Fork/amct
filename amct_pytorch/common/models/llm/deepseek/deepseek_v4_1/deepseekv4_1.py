# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek V4.1 tensor deployment; no model construction or PTQ support."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.deploy_selection import (
    validate_deploy_output_dir,
)
from amct_pytorch.common.models.llm.common.deployment.schemes import QuantScheme
from amct_pytorch.common.models.llm.common.weight_path_validation import (
    collect_safetensors_files,
)
from amct_pytorch.common.models.llm.deepseek.deepseek_deploy_common import (
    DeepSeekTensorwiseDeployCommon,
)

_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)$")
_ATTN_CANDIDATES = frozenset(
    {
        "attn.wkv",
        "attn.wq_a",
        "attn.wq_b",
        "attn.indexer.wq_b",
    }
)
_SHARED_EXPERT_CANDIDATES = frozenset(
    {
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w2",
        "ffn.shared_experts.w3",
    }
)
_DENSE_FFN_CANDIDATES = frozenset({"ffn.w1", "ffn.w2", "ffn.w3"})
_DEEPSEEK_V41_CAPABILITIES = {
    "A3": frozenset({"int"}),
    "ascend950": frozenset({"int", "mxfp", "hifp"}),
}


@MODEL_REGISTRY.register(
    name="deepseek_v4_1",
    task="llm",
    family="deepseek",
    description="DeepSeek V4.1 tensor deployment only",
)
class DeepseekV41(DeepSeekTensorwiseDeployCommon):
    """Lightweight registry entry, deliberately independent of BaseModel/PTQ."""

    # DeepSeek V4.1 allows mixing non-HiFP8 schemes (e.g. INT8 + MXFP);
    # HiFP8 remains exclusive and cannot be mixed with other quant_dtypes.
    _allow_mixed_non_hifp = True

    def __init__(self, args):
        self.validate_deploy_args(args)
        self.args = args
        self.quant_dtype = args.quant_dtype
        self.model_path = Path(args.model)
        self.output_dir = Path(args.output_dir)
        validate_deploy_output_dir(
            self.model_path, self.output_dir, label="DeepSeek V4.1"
        )
        with open(self.model_path / "config.json", encoding="utf-8") as stream:
            self.config = json.load(stream)
        self.safetensors_files = collect_safetensors_files(self.model_path)

    @staticmethod
    def get_deploy_capabilities():
        return _DEEPSEEK_V41_CAPABILITIES

    def _text_config(self) -> dict:
        text = self.config.get("text_config")
        return text if isinstance(text, dict) else self.config

    def _num_routed_experts(self) -> int:
        value = self._text_config().get(
            "n_routed_experts", self.config.get("n_routed_experts", 0)
        )
        return (
            int(value) if isinstance(value, int) and not isinstance(value, bool) else 0
        )

    def supports_mtp_quantization(self, name):
        return self._is_hif8() and bool(re.fullmatch(r"mtp\.\d+\.attn\.wo_[ab]", name))

    def _is_candidate_module(self, name: str) -> bool:
        if self._is_hif8() and re.fullmatch(
            r"(?:layers|mtp)\.\d+\.attn\.wo_[ab]", name
        ):
            return True
        match = _LAYER_RE.fullmatch(name)
        if match is None:
            return False
        suffix = match[2]
        if (
            suffix in _ATTN_CANDIDATES
            or suffix in _SHARED_EXPERT_CANDIDATES
            or suffix in _DENSE_FFN_CANDIDATES
        ):
            return True
        expert = _EXPERT_RE.fullmatch(suffix)
        if expert is None:
            return False
        num_experts = self._num_routed_experts()
        return num_experts <= 0 or int(expert[1]) < num_experts

    def get_deploy_candidates(self, module_names: set[str]) -> set[str]:
        return {name for name in module_names if self._is_candidate_module(name)}

    @staticmethod
    def _selected_layers(module_names: set[str]) -> list[int]:
        layers = set()
        for name in module_names:
            match = _LAYER_RE.fullmatch(name)
            if match is not None:
                layers.add(int(match[1]))
        return sorted(layers)

    def validate_deploy_selection(self, selected: set[str]) -> None:
        unsupported = sorted(
            name for name in selected if not self._is_candidate_module(name)
        )
        if unsupported:
            raise ValueError(
                f"Unsupported DeepSeek V4.1 deployment modules: {unsupported[:20]}"
            )

        def require_pair(first: str, second: str) -> None:
            if (first in selected) != (second in selected):
                raise ValueError(
                    f"Fused modules must share quantization: {first}, {second}"
                )

        num_experts = self._num_routed_experts()
        for layer_idx in self._selected_layers(selected):
            prefix = f"layers.{layer_idx}."
            require_pair(prefix + "attn.wq_a", prefix + "attn.wkv")
            require_pair(
                prefix + "ffn.shared_experts.w1", prefix + "ffn.shared_experts.w3"
            )
            require_pair(prefix + "ffn.w1", prefix + "ffn.w3")

            expert_prefix = prefix + "ffn.experts."
            layer_experts = {
                name for name in selected if name.startswith(expert_prefix)
            }
            if not layer_experts:
                continue
            if num_experts > 0:
                expected = {
                    f"{expert_prefix}{expert}.{projection}"
                    for expert in range(num_experts)
                    for projection in ("w1", "w2", "w3")
                }
                if not expected <= selected:
                    raise ValueError(
                        "Deployment requires all routed experts and w1/w2/w3 "
                        f"projections in {expert_prefix}"
                    )
            else:
                expert_ids = {
                    int(_EXPERT_RE.fullmatch(name[len(prefix) :])[1])
                    for name in layer_experts
                }
                for expert in sorted(expert_ids):
                    expected = {
                        f"{expert_prefix}{expert}.{projection}"
                        for projection in ("w1", "w2", "w3")
                    }
                    if not expected <= selected:
                        raise ValueError(
                            "Deployment requires complete w1/w2/w3 projections "
                            f"for {expert_prefix}{expert}"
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

        for layer_idx in self._selected_layers(set(module_schemes)):
            prefix = f"layers.{layer_idx}."
            require_same_spec(prefix + "attn.wq_a", prefix + "attn.wkv")
            require_same_spec(
                prefix + "ffn.shared_experts.w1", prefix + "ffn.shared_experts.w3"
            )
            require_same_spec(prefix + "ffn.w1", prefix + "ffn.w3")

            expert_prefix = prefix + "ffn.experts."
            w13_specs = {
                scheme.spec
                for name, scheme in module_schemes.items()
                if name.startswith(expert_prefix) and name.endswith((".w1", ".w3"))
            }
            if len(w13_specs) > 1:
                raise ValueError(
                    f"Routed expert w1/w3 in {expert_prefix} must share identical "
                    f"QuantSpec, got {sorted(w13_specs, key=str)}"
                )
            w2_specs = {
                scheme.spec
                for name, scheme in module_schemes.items()
                if name.startswith(expert_prefix) and name.endswith(".w2")
            }
            if len(w2_specs) > 1:
                raise ValueError(
                    f"Routed expert w2 in {expert_prefix} must share identical "
                    f"QuantSpec, got {sorted(w2_specs, key=str)}"
                )

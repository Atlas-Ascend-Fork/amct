# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

"""HY4 model-specific selection for the common BF16 tensor deploy path."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm.common.deployment.schemes import (
    PLATFORM_QUANT_DTYPES,
)

_LAYER_RE = re.compile(r"model\.layers\.(0|[1-9]\d*)\.(.+)")
_EXPERT_RE = re.compile(r"mlp\.experts\.(0|[1-9]\d*)\.(gate_proj|up_proj|down_proj)")
_PROJECTIONS = {"gate_proj", "up_proj", "down_proj"}


@MODEL_REGISTRY.register(
    name="hy_v4", task="llm", family="hy", description="HY4 tensor deployment only"
)
class HyV4:
    """Expose HY4 module boundaries to the shared BF16 tensor deploy workflow."""

    def __init__(self, args):
        self.args = args
        self.model_path = Path(args.model)
        config = json.loads(
            (self.model_path / "config.json").read_text(encoding="utf-8")
        )
        if not isinstance(config, dict) or config.get("model_type") != "hy_v4":
            actual = config.get("model_type") if isinstance(config, dict) else config
            raise ValueError(f"HY4 config.model_type={actual!r}: expected 'hy_v4'")
        # The common planner and packed-expert helper use attribute access, as do
        # the existing BaseModel adapters. No model is constructed for deploy.
        self.config = SimpleNamespace(**config)

    @staticmethod
    def get_deploy_capabilities():
        return dict(PLATFORM_QUANT_DTYPES)

    def _deploy_role(self, module):
        match = _LAYER_RE.fullmatch(module)
        if match is None:
            return None
        layer, suffix = int(match[1]), match[2]
        if not 0 <= layer < int(getattr(self.config, "num_hidden_layers", 0)):
            return None
        layer_types = getattr(self.config, "mlp_layer_types", ()) or ()
        if layer < len(layer_types) and layer_types[layer] == "dense":
            return "dense" if suffix in {f"mlp.{p}" for p in _PROJECTIONS} else None
        if getattr(self.config, "n_shared_experts", 1) and suffix in {
            f"mlp.shared_experts.{p}" for p in _PROJECTIONS
        }:
            return "shared_expert"
        expert = _EXPERT_RE.fullmatch(suffix)
        if expert and int(expert[1]) < int(getattr(self.config, "n_routed_experts", 0)):
            return "routed_expert"
        return None

    def get_deploy_candidates(self, module_names):
        return {name for name in module_names if self._deploy_role(name) is not None}

    def validate_deploy_selection(self, selected):
        unsupported = sorted(
            name for name in selected if self._deploy_role(name) is None
        )
        if unsupported:
            raise ValueError(f"Unsupported HY4 deployment modules: {unsupported}")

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
"""Deploy declaration contracts produced by model adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from amct_pytorch.common.models.llm.common.deployment.vllm_adapter import (
    VLLMQuantTypeSpec,
)
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul

__all__ = [
    "DeployNode",
    "NodeKind",
]


NodeKind = Literal["weight", "cache"]


@dataclass(frozen=True)
class DeployNode:
    """One weight or cache output unit and how to export it."""

    key: str
    module: nn.Module
    quant_dtype: str
    # Source checkpoint tensor replaced by this output; None means `key` itself.
    source_checkpoint_name: str | None = None
    side: Literal["left", "right"] | None = None

    @property
    def kind(self) -> NodeKind:
        """Return weight or cache based on the node's module type."""
        if isinstance(self.module, QuantizedMatmul):
            return "cache"
        if isinstance(self.module, QuantLinear):
            return "weight"
        raise RuntimeError(
            f"{self.key}: Unsupported module for deploy: "
            f"{type(self.module).__name__}; expected QuantLinear or QuantizedMatmul"
        )

    def get_weight(self) -> torch.Tensor:
        if not isinstance(self.module, QuantLinear):
            raise RuntimeError(
                f"{self.key}: Unsupported weight module for deploy: "
                f"{type(self.module).__name__}; expected QuantLinear"
            )
        return self.module.linear.weight

    def quant_spec(self) -> VLLMQuantTypeSpec:
        """Describe this node's deploy quantization metadata."""
        if self.kind == "cache":
            return VLLMQuantTypeSpec(
                quant_dtype=self.quant_dtype,
                w_bits=None,
                a_bits=self.module.deploy_a_bits(self.side),
                algo_names=self.module.algo_names(self.side),
            )

        return VLLMQuantTypeSpec(
            quant_dtype=self.quant_dtype,
            w_bits=int(self.module.w_bits),
            a_bits=self.module.deploy_a_bits(),
            algo_names=self.module.algo_names(),
        )

    def export_deploy(self) -> dict[str, torch.Tensor]:
        if self.kind == "cache":
            return self.module.export_deploy(self.side)
        return self.module.export_deploy()

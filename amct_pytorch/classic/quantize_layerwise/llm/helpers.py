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

"""Layerwise-only adapter helpers (not part of the public LLM layer)."""

from copy import copy

import torch.nn as nn

from amct_pytorch.common.models.llm.common.capture import (
    Catcher as _PublicCatcher,
)
from amct_pytorch.common.utils.log import LOGGER
from amct_pytorch.quantization.bit_policy import ensure_bit_policy
from amct_pytorch.quantization.modules.quant_linear import QuantLinear

__all__ = [
    'Catcher',
    'log_packed_experts',
    'shared_expert_args',
    'wrap_shared_expert_gate',
]


def shared_expert_args(args):
    """Keep the layerwise recipe on shared experts."""
    return copy(args)


def log_packed_experts(layer_idx):
    """Report routed experts that stay in float because they are packed 3D."""
    LOGGER.logi(
        "layer {}: routed MoE experts are packed 3D parameters "
        "(no per-Linear module); layerwise quantization leaves "
        "them in float.".format(layer_idx),
        "layerwise",
    )


def wrap_shared_expert_gate(args, quant_moe):
    """Quantize a shared-expert gate Linear under the shared-expert group."""
    shared_gate = getattr(quant_moe, 'shared_expert_gate', None)
    if not isinstance(shared_gate, nn.Linear):
        return
    policy = ensure_bit_policy(args)
    gate_w, gate_a = policy.linear_bits(name='shared_expert_gate', group='moe.shared')
    gate_args = copy(args)
    gate_args.w_size = tuple(shared_gate.weight.shape)
    quant_moe.shared_expert_gate = QuantLinear(
        gate_args,
        shared_gate,
        w_bits=gate_w,
        a_bits=gate_a,
        name='shared_expert_gate',
    )


class Catcher(_PublicCatcher):
    """Public block-input catcher, also handling ``block_type`` layers."""

    def __init__(self, module, dataset):
        super().__init__(module, dataset)
        self.layer_type = (
            getattr(module, "layer_type", None)
            or getattr(module, "block_type", None)
            or "linear_attention"
        )

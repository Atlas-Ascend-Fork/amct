# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright 2025 The Tencent Hunyuan Team and The HuggingFace Inc. team. All rights reserved.
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Adapted from transformers.models.hy_v3.modeling_hy_v3
# (Tencent HunYuan V3 / Hy3-preview).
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

from typing import Optional

import torch
import torch.nn as nn

from transformers.models.hy_v3.modeling_hy_v3 import (
    HYV3Attention,
    HYV3MoE,
    apply_rotary_pos_emb,
)

from amct_pytorch.common.models.llm.common.attention_forward import (
    scaled_dot_product_attention,
)
from amct_pytorch.common.models.llm.common.quant_apply import (
    QuantGatedMLP,
    shared_expert_args,
)
from amct_pytorch.common.models.llm.qwen.moe_common import QuantGatedExperts
from amct_pytorch.algorithms.quant import AlgoBuildContext
from amct_pytorch.quantization.modules.quant_base import (
    ActivationQuantizer,
    build_algorithms_by_target,
)
from amct_pytorch.quantization.modules.quant_linear import QuantLinear
from amct_pytorch.quantization.modules.quant_matmul import QuantizedMatmul
from amct_pytorch.quantization.bit_policy import ensure_bit_policy


class QuantHYV3MLP(QuantGatedMLP):
    pass


class QuantHYV3Attn(HYV3Attention):
    def __init__(self, quant_args, attn_module: HYV3Attention):
        super().__init__(attn_module.config, attn_module.layer_idx)
        self.quant_args = quant_args
        ensure_bit_policy(quant_args)
        self.enable_attn_linear = "attn-linear" in self.quant_args.quant_target
        self.enable_attn_cache = "attn-cache" in self.quant_args.quant_target
        self.hidden_size = attn_module.config.hidden_size
        self.value_dim = self.head_dim * attn_module.config.num_attention_heads

        bits = quant_args.bit_policy["attn-linear"]
        q, k, v, o = bits["q_proj"], bits["k_proj"], bits["v_proj"], bits["o_proj"]
        if self.enable_attn_linear:
            self._init_structure_transforms()
            self.inp_afq = ActivationQuantizer(quant_args, q.a)
            self.o_proj_afq = ActivationQuantizer(quant_args, o.a)
        else:
            self.input_transform = None
            self.out_transform = None
            self.inp_afq = nn.Identity()
            self.o_proj_afq = nn.Identity()

        self.q_proj = (
            QuantLinear(
                quant_args,
                attn_module.q_proj,
                w_bits=q.w,
                a_bits=q.a,
                name="q_proj",
                structure=self.input_transform,
                activation=self.inp_afq,
            )
            if self.enable_attn_linear
            else attn_module.q_proj
        )

        self.k_proj = (
            QuantLinear(
                quant_args,
                attn_module.k_proj,
                w_bits=k.w,
                a_bits=k.a,
                name="k_proj",
                structure=self.input_transform,
                activation=self.inp_afq,
            )
            if self.enable_attn_linear
            else attn_module.k_proj
        )

        self.v_proj = (
            QuantLinear(
                quant_args,
                attn_module.v_proj,
                w_bits=v.w,
                a_bits=v.a,
                name="v_proj",
                structure=self.input_transform,
                activation=self.inp_afq,
            )
            if self.enable_attn_linear
            else attn_module.v_proj
        )

        self.o_proj = (
            QuantLinear(
                quant_args,
                attn_module.o_proj,
                w_bits=o.w,
                a_bits=o.a,
                name="o_proj",
                structure=self.out_transform,
                activation=self.o_proj_afq,
            )
            if self.enable_attn_linear
            else attn_module.o_proj
        )

        self.q_norm = attn_module.q_norm
        self.k_norm = attn_module.k_norm

        self.qk_matmul = QuantizedMatmul(
            self.quant_args,
            l_bits=quant_args.bit_policy.cache_bits("q"),
            r_bits=quant_args.bit_policy.cache_bits("k"),
            left_dim=self.head_dim,
            right_dim=self.head_dim,
        )

        self.pv_matmul = QuantizedMatmul(
            self.quant_args,
            l_bits=quant_args.bit_policy.cache_bits("p"),
            r_bits=quant_args.bit_policy.cache_bits("v"),
            right_dim=self.head_dim,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(
            self.q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        attn_output = scaled_dot_product_attention(
            self,
            query_states,
            key_states,
            value_states,
            attn_mask=None,
            is_causal=True,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, None

    def _init_structure_transforms(self):
        ctx = AlgoBuildContext(
            matrix_size=self.quant_args.k_size,
            dim_size=self.hidden_size,
        )
        self.input_transform = build_algorithms_by_target(
            self.quant_args, "structure", ctx
        )
        ctx = AlgoBuildContext(
            matrix_size=self.quant_args.k_size,
            dim_size=self.value_dim,
        )
        self.out_transform = build_algorithms_by_target(
            self.quant_args, "structure", ctx
        )


class QuantHYV3MoE(nn.Module):
    def __init__(self, args, moe_module: HYV3MoE):
        super().__init__()
        self.args = args
        self.top_k = moe_module.top_k
        self.gate = moe_module.gate
        if getattr(args, "layerwise", False):
            # Packed 3D experts stay in float under layerwise.
            self.experts = moe_module.experts
        else:
            self.experts = QuantGatedExperts(
                args, moe_module.experts, group="moe.routed"
            )
        self.register_buffer(
            "e_score_correction_bias", moe_module.e_score_correction_bias
        )
        self.enable_moe_fp32_combine = moe_module.enable_moe_fp32_combine
        shared_args = shared_expert_args(args)
        self.shared_experts = QuantHYV3MLP(
            shared_args, moe_module.shared_experts, group="moe.shared"
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        _, top_k_weights, top_k_index = self.gate(
            hidden_states, self.e_score_correction_bias
        )
        routed_output = self.experts(hidden_states, top_k_index, top_k_weights)

        if self.enable_moe_fp32_combine:
            hidden_states = (
                routed_output.float() + self.shared_experts(hidden_states).float()
            ).to(hidden_states.dtype)
        else:
            hidden_states = routed_output + self.shared_experts(hidden_states)

        return hidden_states.reshape(batch_size, seq_len, hidden_dim)

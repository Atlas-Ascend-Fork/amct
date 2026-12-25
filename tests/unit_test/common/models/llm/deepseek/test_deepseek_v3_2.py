#!/usr/bin/env python3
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

from types import SimpleNamespace

import pytest
from torch import nn

from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.deepseekv3_2 import (
    DeepseekV32,
)


def _build_fake_v32_model():
    model = nn.Module()
    model.embed = nn.Embedding(8, 4)
    model.norm = nn.LayerNorm(4)
    model.head = nn.Linear(4, 8, bias=False)
    return model


def _build_adapter(tie_word_embeddings=None):
    adapter = object.__new__(DeepseekV32)
    if tie_word_embeddings is None:
        adapter.config = SimpleNamespace()
    else:
        adapter.config = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
    adapter.model = _build_fake_v32_model()
    return adapter


def test_get_embed_load_specs_uses_lm_head_prefix_when_untied():
    adapter = _build_adapter(tie_word_embeddings=False)

    specs = adapter.get_embed_load_specs()

    assert [prefix for _, prefix in specs] == [
        "model.embed_tokens.",
        "model.norm.",
        "lm_head.",
    ]
    assert specs[0][0] is adapter.model.embed
    assert specs[1][0] is adapter.model.norm
    assert specs[2][0] is adapter.model.head


def test_get_embed_load_specs_uses_embed_prefix_when_tied():
    adapter = _build_adapter(tie_word_embeddings=True)

    specs = adapter.get_embed_load_specs()

    assert [prefix for _, prefix in specs] == [
        "model.embed_tokens.",
        "model.norm.",
        "model.embed_tokens.",
    ]


def test_get_embed_load_specs_falls_back_to_untied_when_attr_missing():
    adapter = _build_adapter()

    specs = adapter.get_embed_load_specs()

    assert specs[2][1] == "lm_head."


def _block_with_mlp(mlp):
    block = nn.Module()
    block.mlp = mlp
    return block


def test_build_quant_block_wraps_a_dense_layer_asked_for_by_mlp(monkeypatch):
    """``first_k_dense_replace > 0`` leaves ordinary dense FFNs in the prefix."""
    adapter = object.__new__(DeepseekV32)
    adapter.quant_target = ['mlp']
    dense = nn.Module()
    dense.gate_proj = nn.Linear(4, 8, bias=False)
    block = _block_with_mlp(dense)
    monkeypatch.setattr(DeepseekV32, 'block', lambda self, layer_idx: block)
    wrapped = []

    def record(self, decoder_layer):
        wrapped.append(decoder_layer)

    monkeypatch.setattr(DeepseekV32, 'apply_quant_moe_mlp', record)

    assert adapter.build_quant_block(0) is block
    assert wrapped == [block]


def test_build_quant_block_still_refuses_mlp_on_a_moe_layer(monkeypatch):
    """A MoE layer's ``mlp`` owns its experts; ``mlp`` did not select them."""
    adapter = object.__new__(DeepseekV32)
    adapter.quant_target = ['mlp']
    moe = nn.Module()
    moe.experts = nn.ModuleList([nn.Module()])
    block = _block_with_mlp(moe)
    monkeypatch.setattr(DeepseekV32, 'block', lambda self, layer_idx: block)

    with pytest.raises(ValueError, match="does not support quant_target='mlp'"):
        adapter.build_quant_block(7)


def test_build_quant_block_with_moe_and_mlp_targets_does_not_raise(monkeypatch):
    """A layer plan may carry both targets; the moe branch already wrapped it."""
    adapter = object.__new__(DeepseekV32)
    adapter.quant_target = ['moe', 'mlp']
    moe = nn.Module()
    moe.experts = nn.ModuleList([nn.Module()])
    block = _block_with_mlp(moe)
    monkeypatch.setattr(DeepseekV32, 'block', lambda self, layer_idx: block)
    wrapped = []

    def record(self, decoder_layer):
        wrapped.append(decoder_layer)

    monkeypatch.setattr(DeepseekV32, 'apply_quant_moe_mlp', record)

    assert adapter.build_quant_block(7) is block
    assert wrapped == [block]


def test_init_requires_trust_remote_code():
    args = SimpleNamespace(
        model_name="deepseek_v3_2",
        trust_remote_code=False,
    )

    with pytest.raises(
        ValueError,
        match="deepseek_v3_2 requires --trust_remote_code",
    ):
        DeepseekV32(args)


def test_layerwise_filter_drops_raw_attention_projections():
    adapter = _build_adapter()
    for name in (
        'self_attn.q_a_proj',
        'self_attn.kv_a_proj_with_mqa',
        'self_attn.kv_b_proj',
        'self_attn.indexer.wk',
        'self_attn.indexer.weights_proj',
    ):
        assert adapter.layerwise_unit_filter(0, name) is False
    assert adapter.layerwise_unit_filter(0, 'self_attn.q_b_proj') is True
    assert adapter.layerwise_unit_filter(0, 'mlp.gate_proj') is True


def test_layerwise_recipe_refuses_let():
    adapter = _build_adapter()
    with pytest.raises(ValueError, match="'let'"):
        adapter.validate_layerwise_recipe(['let', 'lwc'])
    assert adapter.validate_layerwise_recipe(['lwc']) is None

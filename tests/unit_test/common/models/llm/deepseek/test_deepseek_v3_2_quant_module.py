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
"""Tests for DeepSeek V3.2 quant modules with tiny CPU-only fakes."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module import (
    QuantDeepseekV3Attention,
    QuantIndexer,
)
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype
from amct_pytorch.quantization.modules.quant_linear import QuantLinear


register_algorithms()
register_dtype()


def _quant_args(quant_target=(), algos=()):
    return SimpleNamespace(
        algos=list(algos),
        quant_dtype="int",
        w_bits=8,
        a_bits=8,
        quant_target=list(quant_target),
        k_size=128,
        bit_policy=BitPolicy(
            {
                "attn-linear": {
                    "wq_b": {"w_bits": 8, "a_bits": 8},
                    "q_b_proj": {"w_bits": 8, "a_bits": 8},
                    "o_proj": {"w_bits": 8, "a_bits": 8},
                },
                "attn-cache": {"q": 8, "k": 8, "p": 8, "v": 8},
            }
        ),
    )


class _FakeIndexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_lora_rank = 8
        self.n_heads = 2
        self.head_dim = 4
        self.rope_head_dim = 2
        self.index_topk = 1
        self.softmax_scale = 1.0
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.wk = nn.Linear(6, self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.weights_proj = nn.Linear(6, self.n_heads)


class _FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_lora_rank = 8
        self.n_heads = 2
        self.n_local_heads = 2
        self.v_head_dim = 2
        self.qk_nope_head_dim = 2
        self.qk_rope_head_dim = 2
        self.qk_head_dim = 4
        self.kv_lora_rank = 4
        self.softmax_scale = 1.0
        self.q_a_proj = nn.Linear(6, 8, bias=False)
        self.q_a_layernorm = nn.LayerNorm(8)
        self.q_b_proj = nn.Linear(8, 8, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(6, 6, bias=False)
        self.kv_a_layernorm = nn.LayerNorm(4)
        self.kv_b_proj = nn.Linear(4, 8, bias=False)
        self.o_proj = nn.Linear(4, 6, bias=False)
        self.freqs_cis = torch.zeros(4, 1, dtype=torch.complex64)
        self.indexer = _FakeIndexer()


def _make_attention():
    return QuantDeepseekV3Attention(
        _quant_args(["attn-linear"], algos=["let"]), _FakeAttention()
    )


def _run_indexer_forward(quant_indexer):
    x = torch.randn(1, 2, 6)
    qr = torch.randn(1, 2, 8)
    freqs_cis = torch.ones(2, 1, dtype=torch.complex64)

    return quant_indexer(x, qr, 0, freqs_cis, mask=None)


def test_quant_indexer_passthrough_forward_returns_topk_indices(monkeypatch):
    quant_indexer = QuantIndexer(_quant_args(), _FakeIndexer())
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.rotate_activation",
        lambda x: x,
    )

    topk_indices = _run_indexer_forward(quant_indexer)

    assert topk_indices.shape == (1, 2, 1)
    assert torch.all(topk_indices < 2)


def test_quant_indexer_attn_linear_forward_returns_topk_indices(monkeypatch):
    quant_indexer = QuantIndexer(
        _quant_args(["attn-linear"], algos=["let"]), _FakeIndexer()
    )
    assert quant_indexer.input_transform is not None
    assert quant_indexer.wq_b.algo_refs["structure"] is quant_indexer.input_transform
    assert quant_indexer.wq_b.algo_refs["activation"] is quant_indexer.wq_b_afq
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.rotate_activation",
        lambda x: x,
    )

    topk_indices = _run_indexer_forward(quant_indexer)

    assert topk_indices.shape == (1, 2, 1)
    assert torch.all(topk_indices < 2)


def test_attention_forward_passes_raw_qr_to_indexer(monkeypatch):
    attn = _make_attention()
    assert attn.q_b_proj.algo_refs["structure"] is attn.input_transform
    assert attn.q_b_proj.algo_refs["activation"] is attn.q_b_proj_afq
    assert attn.o_proj.algo_refs["structure"] is attn.out_transform
    assert attn.o_proj.algo_refs["activation"] is attn.o_proj_afq

    class _Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, x, **kwargs):
            self.inputs.append(x)
            return x + 1

    recorder = _Recorder()
    proj = attn.q_b_proj
    attn.q_b_proj = QuantLinear(
        proj.args,
        proj.linear,
        w_bits=proj.w_bits,
        a_bits=proj.a_bits,
        name=proj.name,
        structure=proj.algo_refs["structure"],
        activation=recorder,
    )
    fake_topk = torch.zeros(1, 2, 1, dtype=torch.long)
    attn.indexer.forward = MagicMock(return_value=fake_topk)
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.apply_rotary_emb",
        lambda x, *args, **kwargs: x,
    )
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.rotate_activation",
        lambda x: x,
    )

    x = torch.randn(1, 2, 6)
    expected_qr = attn.q_a_layernorm(attn.q_a_proj(x))
    out = attn(x)

    assert out.shape == x.shape
    assert len(recorder.inputs) == 1
    indexer_args = attn.indexer.forward.call_args.args
    assert indexer_args[0] is x
    assert torch.equal(indexer_args[1], expected_qr)


def _attn_cache_args():
    return SimpleNamespace(
        algos=[],
        quant_dtype="int",
        w_bits=8,
        a_bits=8,
        quant_target=["attn-cache"],
        k_size=8,
        bit_policy=BitPolicy(
            {
                "attn-linear": {
                    "q_b_proj": {"w_bits": 8, "a_bits": 8},
                    "o_proj": {"w_bits": 8, "a_bits": 8},
                    "wq_b": {"w_bits": 8, "a_bits": 8},
                },
                "attn-cache": {"q": 8, "k": 8, "p": 8, "v": 8},
            }
        ),
    )


def test_attention_without_attn_linear_keeps_none_transforms(monkeypatch):
    from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2 import quant_module

    monkeypatch.setattr(quant_module, "apply_rotary_emb", lambda x, *a, **k: x)
    monkeypatch.setattr(quant_module, "rotate_activation", lambda x: x)
    monkeypatch.setattr(quant_module, "fp32_index", lambda *a, **k: a[0])

    quant_attn = quant_module.QuantDeepseekV3Attention(
        _attn_cache_args(), _FakeAttention()
    )
    assert quant_attn.input_transform is None
    assert quant_attn.out_transform is None

    quant_attn.indexer.forward = lambda *a, **k: torch.zeros(1, 2, 1, dtype=torch.long)
    out = quant_attn.forward(torch.randn(1, 2, 6), start_pos=0)
    assert out.shape == (1, 2, 6)

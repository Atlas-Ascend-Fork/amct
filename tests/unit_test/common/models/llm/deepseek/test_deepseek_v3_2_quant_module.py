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

import torch
import torch.nn as nn

from amct_pytorch.algorithms.quant import register_algorithms
from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module import (
    QuantIndexer,
)
from amct_pytorch.quantization.bit_policy import BitPolicy
from amct_pytorch.quantization.dtypes import register_dtype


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
    quant_indexer = QuantIndexer(_quant_args(["attn-linear"]), _FakeIndexer())
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.rotate_activation",
        lambda x: x,
    )

    topk_indices = _run_indexer_forward(quant_indexer)

    assert topk_indices.shape == (1, 2, 1)
    assert torch.all(topk_indices < 2)


class _RecordingWqB(nn.Module):
    """Capture the structure transform and input seen by the indexer projection."""

    def __init__(self, out_features):
        super().__init__()
        self.out_features = out_features
        self.calls = []

    def forward(self, hidden_states, structure_transform=None):
        self.calls.append((hidden_states.detach().clone(), structure_transform))
        shape = (*hidden_states.shape[:-1], self.out_features)
        return torch.zeros(shape, dtype=hidden_states.dtype)


def test_quant_indexer_pairs_input_transform_with_wq_b(monkeypatch):
    """Regression: indexer must pass its transform to wq_b like the main path."""
    quant_indexer = QuantIndexer(
        _quant_args(["attn-linear"], algos=["flatquant"]), _FakeIndexer()
    )
    assert quant_indexer.input_transform is not None

    recorder = _RecordingWqB(quant_indexer.n_heads * quant_indexer.head_dim)
    quant_indexer.wq_b = recorder
    quant_indexer.wq_b_afq = nn.Identity()
    monkeypatch.setattr(
        "amct_pytorch.common.models.llm.deepseek.deepseek_v3_2.quant_module.rotate_activation",
        lambda x: x,
    )

    qr = torch.randn(1, 2, 8)
    x = torch.randn(1, 2, 6)
    freqs_cis = torch.ones(2, 1, dtype=torch.complex64)
    quant_indexer(x, qr, 0, freqs_cis, mask=None)

    assert len(recorder.calls) == 1
    received_input, received_transform = recorder.calls[0]
    assert received_transform is quant_indexer.input_transform
    expected_input = quant_indexer.input_transform(qr)
    assert torch.allclose(received_input, expected_input)


def _attn_quant_args():
    return SimpleNamespace(
        algos=[],
        quant_dtype="int",
        w_bits=8,
        a_bits=8,
        quant_target=["attn-linear"],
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


class _FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        dim, q_lora, n_heads, qk_rope, qk_nope, kv_lora, v_head = 6, 8, 2, 4, 4, 6, 4
        self.dim = dim
        self.n_heads = n_heads
        self.n_local_heads = n_heads
        self.q_lora_rank = q_lora
        self.kv_lora_rank = kv_lora
        self.qk_nope_head_dim = qk_nope
        self.qk_rope_head_dim = qk_rope
        self.qk_head_dim = qk_nope + qk_rope
        self.v_head_dim = v_head
        self.softmax_scale = 1.0
        self.q_a_proj = nn.Linear(dim, q_lora, bias=False)
        self.q_a_layernorm = nn.LayerNorm(q_lora)
        self.q_b_proj = nn.Linear(q_lora, n_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(dim, kv_lora + qk_rope, bias=False)
        self.kv_a_layernorm = nn.LayerNorm(kv_lora)
        self.kv_b_proj = nn.Linear(kv_lora, n_heads * (qk_nope + v_head), bias=False)
        self.o_proj = nn.Linear(n_heads * v_head, dim, bias=False)
        self.freqs_cis = torch.ones(16, 1, dtype=torch.float32)
        self.indexer = _FakeIndexer()


class _RecordingProjection(nn.Module):
    def __init__(self, module, key, sink):
        super().__init__()
        self.module = module
        self.key = key
        self.sink = sink

    def forward(self, x, structure_transform=None):
        self.sink[self.key] = (x, structure_transform)
        return self.module(x, structure_transform=structure_transform)


def test_quant_attention_forward_pairs_input_and_output_transforms(monkeypatch):
    from amct_pytorch.common.models.llm.deepseek.deepseek_v3_2 import quant_module

    monkeypatch.setattr(quant_module, "apply_rotary_emb", lambda x, *a, **k: x)
    monkeypatch.setattr(quant_module, "rotate_activation", lambda x: x)
    monkeypatch.setattr(quant_module, "fp32_index", lambda *a, **k: a[0])

    quant_attn = quant_module.QuantDeepseekV3Attention(
        _attn_quant_args(), _FakeAttention()
    )

    seen = {}

    def make_transform(key):
        def transform(tensor, inv_t=False, name=None):
            if not inv_t:
                seen[f"{key}:in"] = tensor
            return tensor + 1.0

        return transform

    quant_attn.input_transform = make_transform("input")
    quant_attn.out_transform = make_transform("output")
    quant_attn.q_b_proj_afq = nn.Identity()
    quant_attn.o_proj_afq = nn.Identity()

    recorded = {}
    quant_attn.q_b_proj = _RecordingProjection(
        quant_attn.q_b_proj, "q_b_proj", recorded
    )
    quant_attn.o_proj = _RecordingProjection(quant_attn.o_proj, "o_proj", recorded)

    indexer_calls = []

    def fake_indexer_forward(x, qr, start_pos, freqs_cis, mask):
        indexer_calls.append(qr)
        return torch.zeros(1, 2, 1, dtype=torch.long)

    quant_attn.indexer.forward = fake_indexer_forward

    x = torch.randn(1, 2, 6)
    quant_attn.forward(x, start_pos=0)

    q_b_input, q_b_transform = recorded["q_b_proj"]
    o_input, o_transform = recorded["o_proj"]
    assert q_b_transform is quant_attn.input_transform
    assert o_transform is quant_attn.out_transform
    assert torch.allclose(q_b_input, seen["input:in"] + 1.0)
    assert torch.allclose(o_input, seen["output:in"] + 1.0)
    assert torch.allclose(indexer_calls[0], seen["input:in"])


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

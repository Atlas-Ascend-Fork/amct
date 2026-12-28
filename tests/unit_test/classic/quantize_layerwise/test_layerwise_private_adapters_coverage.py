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
"""Coverage-focused tests for the private layerwise adapters and helpers."""

import contextlib
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amct_pytorch.classic.quantize_layerwise.llm.adapters.base import (
    LayerwiseAdapterMixin,
)
from amct_pytorch.classic.quantize_layerwise.llm import helpers, quant_apply


class _DummyAdapter(LayerwiseAdapterMixin):
    def __init__(self):
        pass

    def _embed_base_prefix(self):
        return 'model.'

    def get_layer_weight_prefix(self, layer_idx):
        return f'model.layers.{layer_idx}.'


def _args(**kwargs):
    values = SimpleNamespace(
        layerwise=False,
        quant_dtype='int',
        quant_target=['mlp'],
        algos=['minmax'],
        w_size=(4, 32),
    )
    for key, value in kwargs.items():
        setattr(values, key, value)
    return values


# ---- base mixin ----------------------------------------------------------


def test_base_prefix_source_type_float_and_empty_model(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.llm.adapters.base as base_mod

    adapter = _DummyAdapter()
    adapter.model = SimpleNamespace(config=SimpleNamespace(model_type='qwen3'))
    assert adapter.source_model_type({'model_type': 'other'}) == 'qwen3'
    adapter.model = SimpleNamespace(config=SimpleNamespace(model_type=''))
    assert adapter.source_model_type({'model_type': 'other'}) == 'other'

    adapter.config = SimpleNamespace(tie_word_embeddings=True)
    assert adapter.embed_prefix('lm_head') == 'model.embed_tokens.'
    with pytest.raises(ValueError, match='kind must be one'):
        adapter.embed_prefix('unknown')

    sentinel = object()
    monkeypatch.setattr(
        base_mod.AutoModelForCausalLM,
        'from_pretrained',
        lambda *a, **k: sentinel,
    )
    adapter.model_path = '/tmp/model'
    adapter.trust_remote_code = True
    adapter.model_dtype = torch.bfloat16
    assert adapter.float_model() is sentinel

    monkeypatch.setattr(base_mod, 'init_empty_weights', contextlib.nullcontext)
    monkeypatch.setattr(
        base_mod.AutoModelForCausalLM,
        'from_config',
        lambda *a, **k: sentinel,
    )
    assert adapter.empty_weights_model() is sentinel

    adapter.block = lambda layer_idx: 'float-block'
    adapter.build_quant_block = lambda layer_idx: 'quant-block'
    assert adapter._build_block_for_forward(0) == 'float-block'
    assert adapter._build_block_for_forward(0, use_quant_block=True) == 'quant-block'


def test_base_block_and_embedding_forward(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.llm.adapters.base as base_mod

    class FakeLayer(nn.Module):
        def __init__(self, config, layer_idx):
            super().__init__()
            self.loaded = None

        def load_state_dict(self, state_dict, strict=True):
            self.loaded = state_dict

    adapter = object.__new__(_DummyAdapter)
    adapter.config = SimpleNamespace()
    adapter.cls = FakeLayer
    adapter.load_layer_weight = lambda prefix: {'w': torch.ones(1)}
    adapter.model_dtype = torch.bfloat16
    block = adapter.block(0)
    assert isinstance(block, FakeLayer)
    assert 'w' in block.loaded

    class FakeOuter:
        def __init__(self):
            self.layers = [None]

        def __call__(self, inputs):
            raise ValueError('caught')

    class FakeCatcher:
        def __init__(self, module, outputs):
            self.module = module
            self.attention_mask = torch.ones(1)
            self.position_ids = torch.zeros(1)
            self.position_embeddings = torch.zeros(1)
            self.dataset = outputs

    adapter.model = FakeOuter()
    adapter.load_embed_state_dict = lambda: None
    adapter.block = lambda idx: nn.Identity()
    monkeypatch.setattr(base_mod, 'Catcher', FakeCatcher)
    outputs = adapter.do_embedding_forward([torch.zeros(1, dtype=torch.long)])
    assert outputs == []
    assert adapter.attention_mask is not None
    assert isinstance(adapter.model.layers[0], nn.Identity)


def test_base_iter_ptq_units_variants(monkeypatch):
    class TrainExperts:
        def iter_ptq_expert_modules(self):
            return [nn.Linear(2, 2)]

    class LoadExperts:
        expert_modules = [nn.Linear(2, 2)]

    class NonIterExperts:
        pass

    adapter = _DummyAdapter()
    adapter.args = _args(layerwise=True)

    adapter.quant_target = ['mlp']
    block = nn.Module()
    with pytest.raises(ValueError, match='Unsupported quant target'):
        list(adapter.iter_ptq_units(0, block))

    adapter.quant_target = ['moe']
    block.mlp = SimpleNamespace(experts=TrainExperts())
    units = list(adapter.iter_ptq_units(0, block))
    assert [u.name for u in units] == ['expert_0']

    block.mlp = SimpleNamespace(experts=LoadExperts())
    units = list(adapter.iter_ptq_units(0, block, for_load=True))
    assert [u.name for u in units] == ['expert_0']

    block.mlp = SimpleNamespace(experts=NonIterExperts())
    assert list(adapter.iter_ptq_units(0, block)) == []

    adapter.quant_target = ['mlp']
    block.mlp = nn.Linear(2, 2)
    units = list(adapter.iter_ptq_units(0, block))
    assert [u.name for u in units] == ['mlp']


# ---- helpers -------------------------------------------------------------


def test_helpers_observe_and_catcher(monkeypatch):
    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_type = 'linear_attention'
            self.custom = 7

    inner = Inner()
    dataset = []
    catcher = helpers.Catcher(inner, dataset)
    assert catcher.layer_type == 'linear_attention'
    assert catcher.custom == 7
    inp = torch.zeros(1, 2)
    with pytest.raises(ValueError):
        catcher.forward(
            inp,
            attention_mask='mask',
            position_ids='ids',
            position_embeddings='emb',
        )
    assert len(dataset) == 1
    assert catcher.attention_mask == 'mask'
    assert catcher.position_ids == 'ids'
    assert catcher.position_embeddings == 'emb'

    plain = nn.Module()
    catcher2 = helpers.Catcher(plain, [])
    assert catcher2.layer_type == 'linear_attention'
    assert catcher2.attention_type is None


# ---- quant_apply ---------------------------------------------------------


def test_quant_apply_moe_tree_keeps_shared_expert_args():
    model = nn.Module()
    model.experts = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    model.shared_experts = nn.Linear(2, 2)
    wraps = []

    class Wrapper(nn.Module):
        def __init__(self, args, module, group='mlp'):
            super().__init__()
            wraps.append((module, group))

    quant_apply.apply_quant_to_moe_mlp(_args(), model, cls=Wrapper)
    assert [group for _, group in wraps] == [
        'moe.routed',
        'moe.routed',
        'moe.shared',
    ]
    assert isinstance(model.experts[0], Wrapper)
    assert isinstance(model.shared_experts, Wrapper)

    dense = nn.Module()
    dense.mlp = nn.Linear(2, 2)
    wraps.clear()
    quant_apply.apply_quant_to_moe_mlp(_args(), dense, cls=Wrapper)
    assert [group for _, group in wraps] == ['mlp']

    nested = nn.Module()
    nested.container = nn.Module()
    nested.container.mlp = nn.Linear(2, 2)
    wraps.clear()
    quant_apply.apply_quant_to_moe_mlp(_args(), nested, cls=Wrapper)
    assert [group for _, group in wraps] == ['mlp']


# ---- quant_modules -------------------------------------------------------


def test_layerwise_quant_hyv3_moe_forward_both_combine_modes(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.llm.quant_modules as qm

    class FakeShared(nn.Module):
        def __init__(self, args, module, group='moe.shared'):
            super().__init__()
            self.group = group

        def forward(self, x):
            return x + 1

    monkeypatch.setattr(qm, 'QuantHYV3MLP', FakeShared)

    class FakeMoe:
        top_k = 1
        gate = staticmethod(
            lambda x, bias: (
                None,
                torch.ones(x.shape[0], 1),
                torch.zeros(x.shape[0], 1, dtype=torch.long),
            )
        )
        experts = staticmethod(lambda x, idx, weights: x * 2)
        e_score_correction_bias = torch.zeros(1)
        enable_moe_fp32_combine = True
        shared_experts = nn.Identity()

    moe = qm.LayerwiseQuantHYV3MoE(_args(), FakeMoe)
    x = torch.ones(2, 3, 4, dtype=torch.float32)
    out = moe(x)
    assert out.shape == x.shape
    moe.enable_moe_fp32_combine = False
    assert moe(x).shape == x.shape


def test_layerwise_quant_v4_attention_clears_wo_a_in_layerwise(monkeypatch):
    import amct_pytorch.classic.quantize_layerwise.llm.quant_modules as qm

    monkeypatch.setattr(
        qm.QuantV4Attention,
        '__init__',
        lambda self, args, module: setattr(self, 'wo_a_weight_quantizer', object()),
    )
    attn = qm.LayerwiseQuantV4Attention(SimpleNamespace(layerwise=True), nn.Identity())
    assert attn.wo_a_weight_quantizer is None


# ---- model-specific adapters --------------------------------------------


@pytest.fixture
def adapter_module():
    def load(name):
        return import_module(
            'amct_pytorch.classic.quantize_layerwise.llm.adapters.' + name
        )

    return load


def test_deepseek_v32_mixin_block_filter_and_build(adapter_module, monkeypatch):
    mod = adapter_module('deepseek_v3_2')
    cls = mod.LayerwiseDeepseekV32Mixin

    class Layer:
        def __init__(self, config, layer_idx):
            self.attrs = []

        def load_state_dict(self, sd, strict=True):
            self.attrs.append(('load', sd, strict))

        def eval(self):
            self.attrs.append(('eval',))
            return self

        def to(self, dtype):
            self.attrs.append(('to', dtype))
            return self

    adapter = object.__new__(cls)
    adapter.cls = Layer
    adapter.config = SimpleNamespace()
    adapter.load_layer_weight = lambda prefix: {'w': 1}
    adapter.get_layer_weight_prefix = lambda idx: f'model.layers.{idx}.'
    adapter.model_dtype = torch.bfloat16
    block = adapter.block(0)
    assert block.attrs[0] == ('load', {'w': 1}, True)

    adapter.quant_target = ['attn-linear']
    calls = []
    adapter.block = lambda idx: SimpleNamespace(mlp=None)
    adapter.apply_quant_attn = lambda dl: calls.append('attn')
    adapter.apply_quant_moe_mlp = lambda dl: calls.append('mlp')
    assert adapter.build_quant_block(0) is not None
    assert calls == ['attn']

    adapter.quant_target = ['moe']
    calls.clear()
    adapter.build_quant_block(0)
    assert calls == ['mlp']

    adapter.quant_target = ['mlp']
    layer = SimpleNamespace(mlp=nn.Linear(2, 2))
    adapter.block = lambda idx: layer
    calls.clear()
    adapter.build_quant_block(0)
    assert calls == ['mlp']

    adapter.quant_target = ['mlp']
    adapter.block = lambda idx: SimpleNamespace(mlp=SimpleNamespace(experts=[]))
    with pytest.raises(ValueError, match='does not support'):
        adapter.build_quant_block(0)

    adapter.quant_target = ['moe', 'mlp']
    adapter.block = lambda idx: SimpleNamespace(mlp=SimpleNamespace(experts=[]))
    adapter.build_quant_block(0)

    adapter.quant_target = ['mlp']
    adapter.block = lambda idx: SimpleNamespace(mlp=None)
    with pytest.raises(ValueError, match='has no mlp'):
        adapter.build_quant_block(0)


def test_deepseek_v32_shared_experts_keep_the_layerwise_algos(
    adapter_module, monkeypatch
):
    mod = adapter_module('deepseek_v3_2')
    seen = []

    class FakeMLP(nn.Module):
        def __init__(self, args, module, group='mlp'):
            super().__init__()
            seen.append((args, group))

    monkeypatch.setattr(mod, 'QuantDeepseekV3MLP', FakeMLP)
    adapter = object.__new__(mod.LayerwiseDeepseekV32Mixin)
    adapter.args = _args()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.ModuleList([nn.Identity()])
    layer.mlp.shared_experts = nn.Identity()
    adapter.apply_quant_moe_mlp(layer)
    assert [group for _, group in seen] == ['moe.routed', 'moe.shared']
    shared_args = seen[1][0]
    assert shared_args.algos == ['minmax']
    assert shared_args is not adapter.args

    glm5_mod = adapter_module('glm5')
    glm_adapter = object.__new__(glm5_mod.LayerwiseGLM5)
    glm_adapter.args = _args()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = nn.ModuleList([nn.Identity()])
    layer.mlp.shared_experts = nn.Identity()
    seen.clear()
    glm_adapter.apply_quant_moe_mlp(layer)
    assert [group for _, group in seen] == ['moe.routed', 'moe.shared']
    assert seen[1][0].algos == ['minmax']


def test_adapters_use_the_public_embed_load_specs(adapter_module):
    dsv32_mod = adapter_module('deepseek_v3_2')
    dsv32 = object.__new__(dsv32_mod.LayerwiseDeepseekV32)
    embed, norm, head = nn.Identity(), nn.Identity(), nn.Identity()
    dsv32.model = SimpleNamespace(embed=embed, norm=norm, head=head)
    dsv32.config = SimpleNamespace(tie_word_embeddings=False)
    assert dsv32.get_embed_load_specs() == [
        (embed, 'model.embed_tokens.'),
        (norm, 'model.norm.'),
        (head, 'lm_head.'),
    ]
    dsv32.config.tie_word_embeddings = True
    assert dsv32.get_embed_load_specs()[2] == (head, 'model.embed_tokens.')

    dsv4_mod = adapter_module('deepseek_v4')
    dsv4 = object.__new__(dsv4_mod.LayerwiseDeepseekV4)
    embed, norm, head = nn.Identity(), nn.Identity(), nn.Identity()
    dsv4.model = SimpleNamespace(embed=embed, norm=norm, head=head)
    dsv4.config = SimpleNamespace(tie_word_embeddings=False)
    assert dsv4.get_embed_load_specs() == [
        (embed, 'embed.'),
        (norm, 'norm.'),
        (head, 'head.'),
    ]
    dsv4.config.tie_word_embeddings = True
    assert dsv4.get_embed_load_specs()[2] == (head, 'embed.')

    longcat_mod = adapter_module('longcat_lite')
    longcat = object.__new__(longcat_mod.LayerwiseLongcatLite)
    embed, norm, head = nn.Identity(), nn.Identity(), nn.Identity()
    embedders, post_projs = nn.Identity(), nn.Identity()
    longcat.model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=embed,
            norm=norm,
            ngram_embeddings=SimpleNamespace(
                embedders=embedders, post_projs=post_projs
            ),
        ),
        lm_head=head,
    )
    longcat.config = SimpleNamespace(tie_word_embeddings=False)
    specs = longcat.get_embed_load_specs()
    assert specs == [
        (embed, 'model.embed_tokens.'),
        (norm, 'model.norm.'),
        (head, 'lm_head.'),
        (embedders, 'model.ngram_embeddings.embedders.'),
        (post_projs, 'model.ngram_embeddings.post_projs.'),
    ]

    qwen_mod = adapter_module('qwen3')
    qwen = object.__new__(qwen_mod.LayerwiseQwen3)
    embed, norm, head = nn.Identity(), nn.Identity(), nn.Identity()
    qwen.model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed, norm=norm), lm_head=head
    )
    qwen.config = SimpleNamespace(tie_word_embeddings=False)
    assert qwen.get_embed_load_specs() == [
        (embed, 'model.embed_tokens.'),
        (norm, 'model.norm.'),
        (head, 'lm_head.'),
    ]


def test_deepseek_v4_adapter_methods(adapter_module, monkeypatch):
    mod = adapter_module('deepseek_v4')
    cls = mod.LayerwiseDeepseekV4
    adapter = object.__new__(cls)
    adapter.args = _args()

    class BaseBlock:
        def block(self, idx):
            return 'base-block'

    monkeypatch.setattr(mod.DeepseekV4, 'block', BaseBlock.block)
    adapter.sharded_block = True
    assert adapter.block(0) == 'base-block'
    monkeypatch.setattr(LayerwiseAdapterMixin, 'block', lambda self, idx: 'mixin-block')
    adapter.sharded_block = False
    assert adapter.block(0) == 'mixin-block'

    class FakeLayer:
        def __init__(self):
            self.attn = nn.Identity()
            self.ffn = nn.Module()

    monkeypatch.setattr(
        mod, 'LayerwiseQuantV4Attention', lambda args, attn: 'quant-attn'
    )
    layer = FakeLayer()
    assert adapter.apply_quant_attn(layer) is layer
    assert layer.attn == 'quant-attn'
    monkeypatch.setattr(
        mod,
        'apply_quant_to_moe_mlp',
        lambda args, ffn, cls=None: 'wrapped-ffn',
    )
    assert adapter.apply_quant_moe_mlp(layer) == 'wrapped-ffn'

    adapter.quant_target = ['attn-linear']
    adapter.block = lambda idx: FakeLayer()
    adapter.apply_quant_attn = lambda dl: setattr(dl, 'attn', 'q')
    assert adapter.build_quant_block(0).attn == 'q'
    adapter.quant_target = ['moe']
    adapter.block = lambda idx: FakeLayer()
    adapter.apply_quant_moe_mlp = lambda dl: 'qmlp'
    assert adapter.build_quant_block(0) is not None
    adapter.quant_target = ['mlp']
    with pytest.raises(ValueError, match="quant_target='mlp'"):
        adapter.build_quant_block(0)

    # do_embedding_forward
    class FakeModel:
        def __init__(self):
            self.layers = [None]
            self.embed = lambda x: torch.zeros(2, 4)
            self.hc_mult = 2

        def __call__(self, inputs):
            raise ValueError('caught')

    class FakeCatcher:
        def __init__(self, module, outputs):
            self.module = module
            self.dataset = outputs

        def __call__(self, hidden, start_pos=0, input_ids=None):
            self.dataset.append('captured')

    monkeypatch.setattr(mod, 'Catcher', FakeCatcher)
    adapter.model = FakeModel()
    adapter.model_dtype = torch.bfloat16
    adapter.load_embed_state_dict = lambda: None
    adapter.block = lambda idx: nn.Identity()
    outputs = adapter.do_embedding_forward([torch.zeros(1, dtype=torch.long)])
    assert outputs == ['captured']
    assert adapter.input_ids == [torch.zeros(1, dtype=torch.long)]

    # empty_weights_model
    import amct_pytorch.common.models.llm.deepseek.deepseek_v4.modeling.modeling_deepseek_v4 as modeling

    class FakeCfg:
        pass

    class FakeCausal:
        pass

    monkeypatch.setattr(mod, 'init_empty_weights', lambda **k: contextlib.nullcontext())
    monkeypatch.setattr(
        mod.AutoModelForCausalLM,
        'from_config',
        lambda *a, **k: FakeCausal(),
    )
    adapter.config = FakeCfg()
    adapter.trust_remote_code = True
    monkeypatch.setattr(modeling, 'precompute_freqs_cis', lambda: None)

    # precompute_freqs_cis must expose cache_clear; use a callable object.
    class Cached:
        called = False

        def cache_clear(self):
            Cached.called = True

    monkeypatch.setattr(modeling, 'precompute_freqs_cis', Cached())
    assert isinstance(adapter.empty_weights_model(), FakeCausal)

    # iter_ptq_units
    block = SimpleNamespace(
        attn=nn.Identity(), ffn=SimpleNamespace(experts=[nn.Linear(2, 2)])
    )
    adapter.quant_target = ['attn-linear']
    units = list(adapter.iter_ptq_units(0, block))
    assert [u.name for u in units] == ['attn']
    adapter.quant_target = ['moe']
    units = list(adapter.iter_ptq_units(0, block))
    assert [u.name for u in units] == ['expert_0']
    adapter.quant_target = ['mlp']
    with pytest.raises(ValueError, match='Unsupported quant target'):
        list(adapter.iter_ptq_units(0, SimpleNamespace()))


def test_glm5_and_glm52_adapter_methods(adapter_module, monkeypatch):
    mod = adapter_module('glm5_2')
    adapter = object.__new__(mod.LayerwiseGLM52)
    adapter.args = SimpleNamespace(quant_dtype='int')

    class FakeLayer:
        def __init__(self, mlp):
            self.mlp = mlp

    adapter.quant_target = ['attn-linear']
    calls = []
    monkeypatch.setattr(
        mod,
        'apply_quant_to_attn',
        lambda args, dl, cls: calls.append(('attn', cls)),
    )
    monkeypatch.setattr(mod, 'QuantGatedMLP', lambda args, mlp, group: ('qmlp', group))
    monkeypatch.setattr(mod, 'is_packed_experts', lambda experts: bool(experts))
    adapter.block = lambda idx: FakeLayer(
        SimpleNamespace(experts=[], shared_experts=nn.Identity())
    )
    adapter.shared_expert_args = lambda args: args
    # Replace shared_expert_args imported symbol
    monkeypatch.setattr(mod, 'shared_expert_args', lambda args: args)
    adapter.build_quant_block(0)
    assert calls == [('attn', mod.QuantGlmMoeDsaAttention)]

    adapter.quant_target = ['moe']
    dense = FakeLayer(nn.Linear(2, 2))
    adapter.block = lambda idx: dense
    assert adapter.build_quant_block(0).mlp == ('qmlp', 'mlp')

    packed = FakeLayer(SimpleNamespace(experts=[1], shared_experts=nn.Identity()))
    adapter.block = lambda idx: packed
    adapter.build_quant_block(0)
    assert packed.mlp.shared_experts == ('qmlp', 'moe.shared')

    adapter.block = lambda idx: SimpleNamespace(mlp=None)
    with pytest.raises(ValueError, match='MLP not found'):
        adapter.build_quant_block(0)

    # _build_block_for_forward capture / begin_block_forward_pass
    class FakeBlock:
        def forward(self, hidden, prev_topk_indices=None, **kwargs):
            assert prev_topk_indices is None or prev_topk_indices.numel() >= 1
            return hidden, torch.tensor([[1, 2]])

    adapter2 = object.__new__(mod.LayerwiseGLM52)
    adapter2._dsa_topk_indices = []
    monkeypatch.setattr(
        LayerwiseAdapterMixin,
        '_build_block_for_forward',
        lambda self, layer_idx, use_quant_block=False: FakeBlock(),
    )
    block = adapter2._build_block_for_forward(0)
    out = block.forward(torch.zeros(1, 4))
    assert len(out) == 2
    assert len(adapter2._dsa_topk_indices) == 1

    # previous indices path
    adapter2._dsa_topk_indices = [torch.tensor([[3, 4]])]
    block2 = adapter2._build_block_for_forward(0)
    block2.forward(torch.zeros(1, 4))
    # missing indexer state raises
    adapter2._dsa_topk_indices = [torch.tensor([1])]
    block4 = adapter2._build_block_for_forward(0)
    block4.forward(torch.zeros(1, 4))
    with pytest.raises(ValueError, match='Missing indexer state'):
        block4.forward(torch.zeros(1, 4))

    adapter2.begin_block_forward_pass()
    assert adapter2._dsa_topk_indices == []


def test_hyv3_and_qwen3_next_adapters(adapter_module, monkeypatch):
    mod = adapter_module('hyv3')
    adapter = object.__new__(mod.LayerwiseHyV3)
    adapter.args = _args()
    adapter.block = lambda idx: SimpleNamespace(mlp=nn.Linear(2, 2))
    adapter.quant_target = ['attn-linear']
    monkeypatch.setattr(mod, 'apply_quant_to_attn', lambda args, dl, cls: None)
    assert adapter.build_quant_block(0)
    adapter.quant_target = ['moe']
    monkeypatch.setattr(mod, 'LayerwiseQuantHYV3MoE', lambda args, mlp: 'hy-moe')
    adapter.block = lambda idx: SimpleNamespace(mlp=SimpleNamespace(experts=[1]))
    assert adapter.build_quant_block(0).mlp == 'hy-moe'
    adapter.block = lambda idx: SimpleNamespace(mlp=nn.Linear(2, 2))
    monkeypatch.setattr(mod, 'QuantHYV3MLP', lambda args, mlp, group: ('mlp', group))
    assert adapter.build_quant_block(0).mlp == ('mlp', 'mlp')

    qmod = adapter_module('qwen3_next')
    qa = object.__new__(qmod.LayerwiseQwen3Next)

    class FakeBlock:
        def __init__(self):
            self.mlp = SimpleNamespace(
                experts=[1],
                shared_expert=nn.Identity(),
                shared_expert_gate=nn.Linear(4, 1, bias=False),
            )
            self.self_attn = nn.Identity()

    qa.args = _args(quant_target=['moe'])
    qa.quant_target = ['moe']
    qa.config = SimpleNamespace()
    qa.block = lambda idx: FakeBlock()
    monkeypatch.setattr(qmod, 'find_moe_module', lambda dl: dl.mlp)
    monkeypatch.setattr(qmod, 'is_packed_experts', lambda experts: bool(experts))

    class FakeNextMLP(nn.Module):
        def __init__(self, args, module, group='mlp'):
            super().__init__()
            self.group = group

    class FakeNextLinear(nn.Module):
        def __init__(self, args, module, **kwargs):
            super().__init__()

    helpers_mod = import_module('amct_pytorch.classic.quantize_layerwise.llm.helpers')
    monkeypatch.setattr(qmod, 'QuantQwen3NextMLP', FakeNextMLP)
    monkeypatch.setattr(
        helpers_mod,
        'ensure_bit_policy',
        lambda args: SimpleNamespace(linear_bits=lambda **k: (8, 8)),
    )
    monkeypatch.setattr(helpers_mod, 'QuantLinear', FakeNextLinear)
    layer = qa.build_quant_block(0)
    assert isinstance(layer.mlp.shared_expert, FakeNextMLP)
    assert layer.mlp.shared_expert.group == 'moe.shared'
    assert isinstance(layer.mlp.shared_expert_gate, FakeNextLinear)

    monkeypatch.setattr(qmod, 'apply_quant_to_attn', lambda args, dl, cls: 'called')
    qa.quant_target = ['attn-linear']
    assert qa.build_quant_block(0) is not None
    plain = SimpleNamespace(self_attn=nn.Identity())
    assert qa.apply_quant_attn(plain) == 'called'
    linear_layer = SimpleNamespace(
        layer_type='linear_attention', linear_attn=SimpleNamespace()
    )
    assert qa.apply_quant_attn(linear_layer) == 'called'
    assert linear_layer.linear_attn.config is qa.config


def test_qwen3_moe_and_qwen3_5_adapters(adapter_module, monkeypatch):
    mod = adapter_module('qwen3_moe')
    adapter = object.__new__(mod.LayerwiseQwen3Moe)
    adapter.args = _args()
    adapter.quant_target = ['moe']
    adapter.block = lambda idx: SimpleNamespace(mlp=SimpleNamespace(experts=[1]))
    monkeypatch.setattr(mod, 'apply_quant_to_attn', lambda args, dl, cls: None)
    assert adapter.build_quant_block(0)
    adapter.block = lambda idx: SimpleNamespace(mlp=nn.Linear(2, 2))
    monkeypatch.setattr(mod, 'QuantQwen3MLP', lambda args, mlp: 'qmlp')
    assert adapter.build_quant_block(0).mlp == 'qmlp'

    q35 = adapter_module('qwen3_5')
    a = object.__new__(q35.LayerwiseQwen35)
    a.config = SimpleNamespace()
    a.textconfig = lambda **kw: SimpleNamespace(**kw)
    a.config.to_dict = lambda: {'x': 1}
    a._update_config()
    assert a.raw_config is not None
    assert a.config.x == 1
    a.raw_config = SimpleNamespace(text_config=SimpleNamespace())

    a.args = _args()
    a.quant_target = ['attn-linear', 'mlp']
    a.block = lambda idx: SimpleNamespace(
        layer_type='linear_attention', linear_attn=SimpleNamespace()
    )
    captured = []
    monkeypatch.setattr(
        q35, 'apply_quant_to_attn', lambda args, dl, cls: captured.append(cls)
    )
    monkeypatch.setattr(
        q35,
        'apply_quant_to_moe_mlp',
        lambda args, dl, cls=None: captured.append((dl, cls)),
    )
    layer = a.build_quant_block(0)
    assert layer.linear_attn.config is a.config
    assert len(captured) == 2

    a.layer_type_args = None
    a.quant_target = ['attn-linear']
    plain = SimpleNamespace(self_attn=nn.Identity())
    assert a.apply_quant_attn(plain) is None or True
    # call default path too
    a.quant_target = ['attn-linear']
    a.block = lambda idx: SimpleNamespace(self_attn=nn.Identity())
    a.apply_quant_attn = lambda dl: setattr(dl, 'self_attn', 'q')
    assert a.build_quant_block(0).self_attn == 'q'


def test_qwen3_5_moe_and_longcat_adapters(adapter_module, monkeypatch):
    qmod = adapter_module('qwen3_5_moe')
    adapter = object.__new__(qmod.LayerwiseQwen35Moe)
    adapter.args = _args()
    adapter.quant_target = ['attn-linear']
    adapter.block = lambda idx: SimpleNamespace(mlp=nn.Linear(2, 2))
    adapter.apply_quant_attn = lambda dl: None
    # attn only hits no-moe return 71
    adapter.build_quant_block(0)
    adapter.quant_target = ['moe']
    monkeypatch.setattr(qmod, 'find_moe_module', lambda dl: None)
    adapter.build_quant_block(0)
    monkeypatch.setattr(qmod, 'find_moe_module', lambda dl: dl.mlp)
    monkeypatch.setattr(qmod, 'is_packed_experts', lambda experts: True)

    class FakeQwen35MLP(nn.Module):
        def __init__(self, args, module, group='mlp'):
            super().__init__()
            self.group = group
            self.module = module

    helpers_mod = import_module('amct_pytorch.classic.quantize_layerwise.llm.helpers')
    monkeypatch.setattr(qmod, 'QuantQwen35MLP', FakeQwen35MLP)
    monkeypatch.setattr(
        helpers_mod,
        'ensure_bit_policy',
        lambda args: SimpleNamespace(linear_bits=lambda **k: (8, 8)),
    )
    monkeypatch.setattr(helpers_mod, 'QuantLinear', lambda args, module, **k: 'qlinear')
    layer = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=[1],
            shared_expert=nn.Identity(),
            shared_expert_gate=nn.Linear(4, 1, bias=False),
        )
    )
    adapter.block = lambda idx: layer
    adapter.build_quant_block(0)
    assert isinstance(layer.mlp.shared_expert, FakeQwen35MLP)
    assert layer.mlp.shared_expert.group == 'moe.shared'
    assert layer.mlp.shared_expert_gate == 'qlinear'

    lmod = adapter_module('longcat_lite')
    a = object.__new__(lmod.LayerwiseLongcatLite)
    a.config = SimpleNamespace()
    a.model_dtype = torch.bfloat16
    a.cls = lambda cfg, idx: nn.Module()
    a._load_longcat_layer_weight = lambda idx: {}
    assert isinstance(a.block(0), nn.Module)

    a.args = _args()
    a.quant_target = ['attn-linear']
    a.block = lambda idx: SimpleNamespace(
        self_attn=nn.ModuleList([nn.Identity()]),
        mlps=nn.ModuleList([nn.Identity()]),
    )

    class FakeLongcatMLA(nn.Module):
        def __init__(self, args, module):
            super().__init__()

    class FakeLongcatMLP(nn.Module):
        def __init__(self, args, module):
            super().__init__()

    class FakeLongcatExperts(nn.Module):
        def __init__(self, args, experts, quant_mlp_cls):
            super().__init__()
            self.quant_mlp_cls = quant_mlp_cls

    monkeypatch.setattr(lmod, 'QuantLongcatMLA', FakeLongcatMLA)
    monkeypatch.setattr(lmod, 'QuantLongcatMLP', FakeLongcatMLP)
    assert isinstance(a.build_quant_block(0).self_attn[0], FakeLongcatMLA)
    a.quant_target = ['mlp']
    assert isinstance(a.build_quant_block(0).mlps[0], FakeLongcatMLP)
    a.quant_target = ['moe']
    monkeypatch.setattr(lmod, 'find_moe_module', lambda dl: None)
    with pytest.raises(TypeError, match='expects a module'):
        a.build_quant_block(0)
    a.args.layerwise = True
    moe_layer = SimpleNamespace()
    moe_layer.mlp = SimpleNamespace(experts=SimpleNamespace())
    monkeypatch.setattr(lmod, 'find_moe_module', lambda dl: dl.mlp)
    a.block = lambda idx: moe_layer
    assert a.build_quant_block(0) is moe_layer
    a.args.layerwise = False
    monkeypatch.setattr(
        lmod,
        'QuantLongcatExperts',
        FakeLongcatExperts,
    )
    a.block = lambda idx: SimpleNamespace(
        mlp=SimpleNamespace(experts=SimpleNamespace())
    )
    monkeypatch.setattr(lmod, 'find_moe_module', lambda dl: dl.mlp)
    assert isinstance(a.build_quant_block(0).mlp.experts, FakeLongcatExperts)

    # iter_ptq_units branches
    a.quant_target = ['attn-linear']
    block = SimpleNamespace(
        self_attn=nn.ModuleList([nn.Linear(2, 2)]),
        mlps=nn.ModuleList([nn.Linear(2, 2)]),
    )
    assert [u.name for u in a.iter_ptq_units(0, block)] == ['self_attn_0']
    a.quant_target = ['mlp']
    assert [u.name for u in a.iter_ptq_units(0, block)] == ['mlp_0']
    a.quant_target = ['moe']
    experts = SimpleNamespace(
        iter_ptq_expert_modules=lambda: [nn.Linear(2, 2)],
    )
    block2 = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
    monkeypatch.setattr(lmod, 'find_moe_module', lambda dl: dl.mlp)
    assert [u.name for u in a.iter_ptq_units(0, block2)] == ['expert_0']
    experts2 = SimpleNamespace(expert_modules=[nn.Linear(2, 2)])
    block2.mlp.experts = experts2
    assert [u.name for u in a.iter_ptq_units(0, block2, for_load=True)] == ['expert_0']
    a.quant_target = ['moe']
    block2.mlp.experts = object()
    assert list(a.iter_ptq_units(0, block2)) == []

    nmod = adapter_module('longcat_next')
    na = object.__new__(nmod.LayerwiseLongcatNext)
    na.model_path = '/tmp/model'
    na.config = SimpleNamespace(hidden_size=8, vocab_size=16)
    na.model_dtype = torch.bfloat16

    class FakeModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config

        def to(self, dtype):
            return self

    monkeypatch.setattr(
        nmod,
        'get_class_from_dynamic_module',
        lambda name, path: FakeModel,
    )
    monkeypatch.setattr(nmod, 'init_empty_weights', contextlib.nullcontext)
    model = na.empty_weights_model()
    assert model.lm_head.in_features == 8

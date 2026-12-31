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

import json
import os

import pytest
import torch
from torch import nn

from amct_pytorch.classic.quantize_layerwise.llm.generic.block_spec import (
    DEFAULT_LAYER_PREFIX,
    BlockSpec,
    BlockSpecError,
    parse_block_spec,
)
from amct_pytorch.classic.quantize_layerwise.llm.generic.generic_model import (
    GenericModel,
    load_decoder_class,
)

VALID = {
    'num_layers': 2,
    'attn_name': 'self_attn',
    'mlp_name': 'mlp',
    'attn_norm_name': 'input_layernorm',
    'ffn_norm_name': 'post_attention_layernorm',
    'decoder_cls_path': 'transformers.models.llama.modeling_llama.LlamaDecoderLayer',
}


def _declaration(**overrides):
    declaration = dict(VALID)
    declaration.update(overrides)
    return declaration


# ---- the declaration itself ---------------------------------------------


def test_a_complete_declaration_parses_every_field():
    spec = parse_block_spec(_declaration())
    assert spec.num_layers == 2
    assert spec.attn_name == 'self_attn'
    assert spec.mlp_name == 'mlp'
    assert spec.attn_norm_name == 'input_layernorm'
    assert spec.ffn_norm_name == 'post_attention_layernorm'
    assert spec.decoder_cls_path.endswith('LlamaDecoderLayer')
    assert spec.layer_prefix == DEFAULT_LAYER_PREFIX
    assert spec.embed_prefixes == {}
    assert spec.embed_module_paths == {}


def test_optional_fields_are_carried_through():
    spec = parse_block_spec(
        _declaration(
            layer_prefix='transformer.h.{idx}.',
            embed_prefixes={'lm_head': 'output_head.'},
            embed_module_paths={
                'embed_tokens': 'transformer.wte',
                'norm': 'transformer.ln_f',
                'lm_head': 'lm_head',
            },
        )
    )
    assert spec.weight_prefix(1) == 'transformer.h.1.'
    assert spec.embed_prefixes == {'lm_head': 'output_head.'}
    assert spec.embed_module_paths == {
        'embed_tokens': 'transformer.wte',
        'norm': 'transformer.ln_f',
        'lm_head': 'lm_head',
    }


def test_an_already_parsed_declaration_passes_through():
    spec = parse_block_spec(_declaration())
    assert parse_block_spec(spec) is spec


def test_weight_prefix_refuses_an_index_outside_the_declaration():
    spec = parse_block_spec(_declaration())
    with pytest.raises(BlockSpecError, match='outside the declared'):
        spec.weight_prefix(2)
    with pytest.raises(BlockSpecError, match='outside the declared'):
        spec.weight_prefix(-1)


@pytest.mark.parametrize('missing', sorted(VALID))
def test_every_required_field_is_named_when_absent(missing):
    declaration = _declaration()
    declaration.pop(missing)
    with pytest.raises(BlockSpecError) as excinfo:
        parse_block_spec(declaration)
    assert missing in str(excinfo.value)


def test_an_unknown_field_is_refused_rather_than_ignored():
    with pytest.raises(BlockSpecError, match='does not support'):
        parse_block_spec(_declaration(attn_names='self_attn'))


def test_a_non_dict_declaration_is_refused():
    with pytest.raises(BlockSpecError, match='must be a dict'):
        parse_block_spec(['num_layers', 2])


@pytest.mark.parametrize(
    'overrides, expected',
    [
        ({'num_layers': 0}, 'must be positive'),
        ({'num_layers': '2'}, 'must be an int'),
        ({'num_layers': True}, 'must be an int'),
        ({'attn_name': ''}, 'non-empty str'),
        ({'mlp_name': 'mlp.proj'}, 'single attribute name'),
        ({'attn_norm_name': '1norm'}, 'valid Python identifier'),
        ({'decoder_cls_path': 'LlamaDecoderLayer'}, 'dotted import path'),
        ({'decoder_cls_path': ''}, 'dotted import path'),
        ({'layer_prefix': ''}, 'non-empty str'),
        ({'layer_prefix': 'model.layers.'}, 'must contain the {idx} marker'),
        ({'layer_prefix': 'model.layers.{layer}.'}, 'must contain the {idx} marker'),
        ({'layer_prefix': 'model.layers.{idx}'}, "must end with '.'"),
        ({'embed_prefixes': []}, 'must be a dict'),
        ({'embed_prefixes': {'embed': 'model.embed.'}}, 'does not support'),
        ({'embed_prefixes': {'norm': ''}}, 'non-empty str'),
        ({'embed_prefixes': {'norm': 'model.norm'}}, "must end with '.'"),
        ({'embed_module_paths': []}, 'must be a dict'),
        ({'embed_module_paths': {'embed': 'model.embed'}}, 'does not support'),
        ({'embed_module_paths': {'norm': ''}}, 'non-empty str'),
        (
            {'embed_module_paths': {'norm': 'model..norm'}},
            'without empty segments',
        ),
        ({'embed_module_paths': {'norm': 'model.norm.'}}, 'without empty segments'),
    ],
)
def test_a_malformed_field_names_itself(overrides, expected):
    with pytest.raises(BlockSpecError) as excinfo:
        parse_block_spec(_declaration(**overrides))
    message = str(excinfo.value)
    assert expected in message, message
    field = next(iter(overrides))
    assert field in message


def test_the_prefix_template_is_rendered_per_layer():
    spec = BlockSpec(
        num_layers=3,
        attn_name='self_attn',
        mlp_name='mlp',
        attn_norm_name='input_layernorm',
        ffn_norm_name='post_attention_layernorm',
        decoder_cls_path='mod.Layer',
    )
    assert [spec.weight_prefix(idx) for idx in range(3)] == [
        'model.layers.0.',
        'model.layers.1.',
        'model.layers.2.',
    ]


# ---- the decoder class ---------------------------------------------------


def test_a_dotted_path_resolves_the_class():
    decoder_cls = load_decoder_class(VALID['decoder_cls_path'])
    assert decoder_cls.__name__ == 'LlamaDecoderLayer'
    assert issubclass(decoder_cls, nn.Module)


def test_an_unimportable_module_is_reported_with_the_path():
    with pytest.raises(ValueError, match='cannot be imported'):
        load_decoder_class('no_such_package.no_such_module.Layer')


def test_a_missing_class_is_reported_with_the_module():
    with pytest.raises(ValueError, match="has no attribute 'NoSuchLayer'"):
        load_decoder_class('transformers.models.llama.modeling_llama.NoSuchLayer')


def test_a_non_class_attribute_is_refused(monkeypatch):
    import sys
    import types

    module = types.ModuleType('amct_test_decoder_module')
    module.NOT_A_CLASS = lambda config, layer_idx: None
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(ValueError, match='not a class'):
        load_decoder_class('amct_test_decoder_module.NOT_A_CLASS')


# ---- the adapter ---------------------------------------------------------


def _tiny_checkpoint(directory, num_layers=2):
    """A bf16 Llama checkpoint with a tokenizer the tests can construct offline."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(directory)
    vocabulary = {
        char: index for index, char in enumerate('abcdefghijklmnopqrstuvwxyz ')
    }
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token=' '))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern='', behavior='isolated')
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(os.path.join(directory, 'tokenizer.json'))
    with open(
        os.path.join(directory, 'tokenizer_config.json'), 'w', encoding='utf-8'
    ) as handle:
        json.dump({'tokenizer_class': 'PreTrainedTokenizerFast'}, handle)
    return str(directory)


def _tiny_gpt2_checkpoint(directory):
    """A bf16 GPT-2 checkpoint whose module layout is not ``model.layers``."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.models.gpt2.configuration_gpt2 import GPT2Config
    from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel

    config = GPT2Config(
        vocab_size=64,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        tie_word_embeddings=False,
    )
    GPT2LMHeadModel(config).to(torch.bfloat16).save_pretrained(directory)
    vocabulary = {
        char: index for index, char in enumerate('abcdefghijklmnopqrstuvwxyz ')
    }
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token=' '))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern='', behavior='isolated')
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(os.path.join(directory, 'tokenizer.json'))
    with open(
        os.path.join(directory, 'tokenizer_config.json'), 'w', encoding='utf-8'
    ) as handle:
        json.dump({'tokenizer_class': 'PreTrainedTokenizerFast'}, handle)
    return str(directory)


GPT2_DECLARATION = {
    'num_layers': 2,
    'attn_name': 'attn',
    'mlp_name': 'mlp',
    'attn_norm_name': 'ln_1',
    'ffn_norm_name': 'ln_2',
    'decoder_cls_path': 'transformers.models.gpt2.modeling_gpt2.GPT2Block',
    'layer_prefix': 'transformer.h.{idx}.',
    'embed_prefixes': {
        'embed_tokens': 'transformer.wte.',
        'norm': 'transformer.ln_f.',
        'lm_head': 'lm_head.',
    },
    'embed_module_paths': {
        'embed_tokens': 'transformer.wte',
        'norm': 'transformer.ln_f',
        'lm_head': 'lm_head',
    },
}


def _adapter_args(model_path):
    from types import SimpleNamespace

    from amct_pytorch.quantization.bit_policy import BitPolicy

    return SimpleNamespace(
        model=model_path,
        model_name='generic',
        device='cpu',
        quant_dtype='int',
        w_bits=8,
        a_bits=8,
        bit_policy=BitPolicy({'w_bits': 8, 'a_bits': 8}),
        group_size=None,
        algos=[],
        k_size=128,
        block_size_col=128,
        batch_num=1,
        cali_bsz=1,
        nsamples=1,
        seq_len=8,
        max_seq_length=8,
        trust_remote_code=False,
        dataset=None,
        work_dir=None,
        data_dir=None,
        quant_target=[],
        granularity='block',
        start_block_idx=0,
        end_block_idx=0,
        layerwise=False,
    )


@pytest.fixture(scope='module')
def tiny_llama(tmp_path_factory):
    return _tiny_checkpoint(str(tmp_path_factory.mktemp('tiny_llama')))


@pytest.fixture(scope='module')
def tiny_gpt2(tmp_path_factory):
    return _tiny_gpt2_checkpoint(str(tmp_path_factory.mktemp('tiny_gpt2')))


@pytest.fixture
def generic_adapter(tiny_llama):
    from amct_pytorch.algorithms.quant import register_algorithms
    from amct_pytorch.quantization.dtypes import register_dtype

    register_dtype()
    register_algorithms()
    return GenericModel(_adapter_args(tiny_llama), parse_block_spec(_declaration()))


def test_the_declared_layer_count_is_honoured(generic_adapter):
    assert generic_adapter.num_layers == 2
    assert generic_adapter.cls.__name__ == 'LlamaDecoderLayer'
    assert generic_adapter.module_prefix(1) == 'model.layers.1.'


def test_the_module_prefix_follows_the_built_model_not_the_checkpoint(tiny_llama):
    """A checkpoint prefix different from the HF module path must not hide layers."""
    adapter = GenericModel(
        _adapter_args(tiny_llama),
        parse_block_spec(_declaration(layer_prefix='transformer.h.{idx}.')),
    )
    assert adapter.get_layer_weight_prefix(1) == 'transformer.h.1.'
    # The HF Llama causal-LM class still exposes its layers at model.layers.N.
    assert adapter.module_prefix(1) == 'model.layers.1.'


def test_a_declaration_missing_the_built_decoder_class_is_refused(tiny_llama):
    from amct_pytorch.classic.quantize_layerwise.llm.generic.generic_model import (
        load_decoder_class,
    )

    spec = parse_block_spec(_declaration())
    model = object.__new__(GenericModel)
    model.cls = load_decoder_class(spec.decoder_cls_path)
    model.model = nn.Module()
    with pytest.raises(ValueError, match='no module of class LlamaDecoderLayer'):
        model._detect_module_prefix()


def test_a_non_hf_layer_layout_resolves_embed_and_head_modules(tiny_gpt2):
    adapter = GenericModel(_adapter_args(tiny_gpt2), parse_block_spec(GPT2_DECLARATION))
    assert adapter.module_prefix(1) == 'transformer.h.1.'
    names = {id(module): name for name, module in adapter.model.named_modules()}
    specs = adapter.get_embed_load_specs()
    assert [names[id(module)] for module, _ in specs] == [
        'transformer.wte',
        'transformer.ln_f',
        'lm_head',
    ]
    assert [prefix for _, prefix in specs] == [
        'transformer.wte.',
        'transformer.ln_f.',
        'lm_head.',
    ]
    adapter.load_embed_state_dict()
    assert adapter._decoder_layers() is adapter.model.transformer.h
    head = next(adapter.do_head_forward([torch.randn(1, 4, 32, dtype=torch.bfloat16)]))
    assert head.shape == (1, 3, 64)


def test_a_layer_count_that_disagrees_with_the_checkpoint_is_refused(tiny_llama):
    with pytest.raises(ValueError, match='declares 2 decoder layer'):
        GenericModel(
            _adapter_args(tiny_llama),
            parse_block_spec(_declaration(num_layers=3)),
        )


def test_the_declared_norm_names_replace_the_huggingface_defaults(generic_adapter):
    assert generic_adapter.attn_norm_name == 'input_layernorm'
    assert generic_adapter.ffn_norm_name == 'post_attention_layernorm'


def test_the_embed_prefixes_follow_the_checkpoint_without_a_declaration(
    generic_adapter,
):
    assert generic_adapter.embed_prefix('embed_tokens') == 'model.embed_tokens.'
    assert generic_adapter.embed_prefix('norm') == 'model.norm.'
    assert generic_adapter.embed_prefix('lm_head') == 'lm_head.'


def test_embed_prefixes_can_be_declared_per_module(generic_adapter):
    generic_adapter.block_spec = parse_block_spec(
        _declaration(embed_prefixes={'lm_head': 'output_head.'})
    )
    assert generic_adapter.embed_prefix('lm_head') == 'output_head.'
    assert generic_adapter.embed_prefix('norm') == 'model.norm.'


def test_embed_modules_default_to_the_built_hf_layout(generic_adapter):
    specs = generic_adapter.get_embed_load_specs()
    assert specs[0][0] is generic_adapter.model.model.embed_tokens
    assert specs[1][0] is generic_adapter.model.model.norm
    assert specs[2][0] is generic_adapter.model.lm_head


def test_embed_module_paths_can_be_declared_per_module(generic_adapter):
    generic_adapter.block_spec = parse_block_spec(
        _declaration(
            embed_module_paths={
                'embed_tokens': 'model.embed_tokens',
                'norm': 'model.norm',
                'lm_head': 'lm_head',
            }
        )
    )
    specs = generic_adapter.get_embed_load_specs()
    assert specs[0][0] is generic_adapter.model.model.embed_tokens
    assert specs[1][0] is generic_adapter.model.model.norm
    assert specs[2][0] is generic_adapter.model.lm_head


def test_a_missing_embed_module_path_names_the_declaration(generic_adapter):
    generic_adapter.block_spec = parse_block_spec(
        _declaration(embed_module_paths={'norm': 'model.no_such_norm'})
    )
    with pytest.raises(ValueError, match='embed_module_paths.norm.*model.no_such_norm'):
        generic_adapter.get_embed_load_specs()


def test_the_default_embed_module_error_suggests_declaring_the_path(tiny_llama):
    adapter = GenericModel(
        _adapter_args(tiny_llama),
        parse_block_spec(
            _declaration(
                layer_prefix='transformer.h.{idx}.',
            )
        ),
    )
    assert adapter._default_embed_module_path('embed_tokens') == ('model.embed_tokens')
    adapter._module_prefix = 'transformer.h.'
    with pytest.raises(ValueError, match='embed_module_paths.embed_tokens'):
        adapter._embed_module('embed_tokens')


def test_the_unit_markers_follow_the_declared_attention_name(generic_adapter):
    assert generic_adapter.unit_target_markers() == (
        ('expert', 'moe'),
        ('self_attn', 'attn-linear'),
    )
    generic_adapter.block_spec = parse_block_spec(_declaration(attn_name='attention'))
    assert ('attention', 'attn-linear') in generic_adapter.unit_target_markers()
    from amct_pytorch.classic.quantize_layerwise.pipeline import targets_for_units

    assert targets_for_units(
        ['mlp.experts.0.gate_proj', 'mlp.shared_experts.gate_proj'],
        generic_adapter.unit_target_markers(),
    ) == ['moe']
    assert targets_for_units(
        ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'],
        generic_adapter.unit_target_markers(),
    ) == ['mlp']


def test_building_a_block_wraps_the_linears_in_place(generic_adapter):
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.quant_target = ['attn-linear', 'mlp']
    block = generic_adapter.build_quant_block(0)
    assert isinstance(block, generic_adapter.cls)
    for name in (
        'self_attn.q_proj',
        'self_attn.k_proj',
        'self_attn.v_proj',
        'self_attn.o_proj',
        'mlp.gate_proj',
        'mlp.up_proj',
        'mlp.down_proj',
    ):
        assert isinstance(block.get_submodule(name), QuantLinear), name


def test_an_unselected_target_is_left_in_float(generic_adapter):
    from torch import nn as torch_nn

    generic_adapter.quant_target = ['mlp']
    block = generic_adapter.build_quant_block(0)
    assert isinstance(block.get_submodule('self_attn.q_proj'), torch_nn.Linear)
    assert not isinstance(block.get_submodule('mlp.gate_proj'), torch_nn.Linear)


def test_the_layer_units_use_the_declared_names(generic_adapter):
    generic_adapter.quant_target = ['attn-linear']
    block = generic_adapter.build_quant_block(0)
    units = list(generic_adapter.iter_ptq_units(0, block))
    assert [unit.name for unit in units] == ['self_attn']
    assert units[0].kind == 'attn'

    generic_adapter.quant_target = ['mlp']
    block = generic_adapter.build_quant_block(0)
    units = list(generic_adapter.iter_ptq_units(0, block))
    assert [unit.name for unit in units] == ['mlp']
    assert units[0].kind == 'mlp'


def test_a_name_that_does_not_match_the_layer_is_refused(generic_adapter):
    generic_adapter.block_spec = parse_block_spec(_declaration(attn_name='attention'))
    generic_adapter.quant_target = ['attn-linear']
    with pytest.raises(ValueError, match="has no attribute 'attention'"):
        generic_adapter.build_quant_block(0)


def test_a_moe_target_on_a_dense_layer_is_refused(generic_adapter):
    generic_adapter.quant_target = ['moe']
    with pytest.raises(ValueError, match="has no 'experts' attribute"):
        generic_adapter.build_quant_block(0)
    block = nn.Module()
    block.mlp = _Projection()
    with pytest.raises(ValueError, match="has no 'experts' attribute"):
        list(generic_adapter.iter_ptq_units(0, block))


def test_a_mlp_target_on_a_moe_layer_is_refused(generic_adapter, monkeypatch):
    """A MoE layer's mlp owns its experts; ``mlp`` did not select them."""
    generic_adapter.quant_target = ['mlp']
    moe = nn.Module()
    moe.experts = nn.ModuleList([nn.Linear(4, 4, bias=False)])
    moe.gate = nn.Linear(4, 1, bias=False)
    block = nn.Module()
    block.mlp = moe
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    with pytest.raises(ValueError, match="does not support quant_target='mlp'"):
        generic_adapter.build_quant_block(0)
    assert list(generic_adapter.iter_ptq_units(0, block)) == []


def test_pinned_mlp_target_on_a_moe_layer_yields_no_unit(generic_adapter):
    """Shared submodules without 'expert' in their names are covered by grouping."""
    generic_adapter.quant_target = ['mlp']
    block = _moe_block(nn.ModuleList([_Projection()]))
    block.mlp.shared_mlp = _Projection()
    assert list(generic_adapter.iter_ptq_units(0, block)) == []


class _Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 4, bias=False)
        self.up_proj = nn.Linear(4, 4, bias=False)
        self.down_proj = nn.Linear(4, 4, bias=False)


class _PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(2, 8, 4))
        self.down_proj = nn.Parameter(torch.zeros(2, 4, 4))


def _moe_block(experts):
    moe = nn.Module()
    moe.experts = experts
    moe.gate = nn.Linear(4, 1, bias=False)
    moe.shared_experts = _Projection()
    block = nn.Module()
    block.mlp = moe
    return block


def test_router_projections_are_filtered_but_dense_mlp_is_not(generic_adapter):
    assert not generic_adapter.layerwise_unit_filter(0, 'mlp.gate')
    assert not generic_adapter.layerwise_unit_filter(0, 'mlp.router.classifier')
    assert generic_adapter.layerwise_unit_filter(0, 'mlp.gate_proj')
    assert generic_adapter.layerwise_unit_filter(0, 'mlp.shared_experts.gate_proj')


def test_moe_wraps_shared_experts_and_leaves_router_float(generic_adapter, monkeypatch):
    from amct_pytorch.quantization.bit_policy import BitPolicy
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.args.bit_policy = BitPolicy(
        {
            'w_bits': 8,
            'a_bits': 8,
            'moe': {
                'routed': {
                    'gate_proj': {'w_bits': 4, 'a_bits': 4},
                    'up_proj': {'w_bits': 4, 'a_bits': 4},
                    'down_proj': {'w_bits': 4, 'a_bits': 4},
                },
                'shared': {'w_bits': 8, 'a_bits': 8},
            },
        }
    )
    generic_adapter.quant_target = ['moe']
    block = _moe_block(nn.ModuleList([_Projection()]))
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    built = generic_adapter.build_quant_block(0)
    expert = built.mlp.experts[0]
    assert isinstance(expert.gate_proj, QuantLinear)
    assert expert.gate_proj.w_bits == 4
    assert isinstance(built.mlp.shared_experts.gate_proj, QuantLinear)
    assert built.mlp.shared_experts.gate_proj.w_bits == 8
    assert isinstance(built.mlp.gate, nn.Linear)
    assert not isinstance(built.mlp.gate, QuantLinear)
    bindings = [node.key for node in generic_adapter.iter_deploy_bindings(0, built)]
    assert 'model.layers.0.mlp.gate.weight' not in bindings
    assert 'model.layers.0.mlp.shared_experts.gate_proj.weight' in bindings


def test_moe_wraps_unlisted_shared_submodules_but_skips_router(
    generic_adapter, monkeypatch
):
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.quant_target = ['moe']
    block = _moe_block(nn.ModuleList([_Projection()]))
    block.mlp.shared_mlp = _Projection()
    block.mlp.fc1_latent_proj = nn.Linear(4, 4, bias=False)
    block.mlp.fc2_latent_proj = nn.Linear(4, 4, bias=False)
    block.mlp.router = nn.Module()
    block.mlp.router.classifier = nn.Linear(4, 1, bias=False)
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    built = generic_adapter.build_quant_block(0)
    assert isinstance(built.mlp.shared_mlp.gate_proj, QuantLinear)
    assert isinstance(built.mlp.fc1_latent_proj, QuantLinear)
    assert isinstance(built.mlp.fc2_latent_proj, QuantLinear)
    assert isinstance(built.mlp.gate, nn.Linear)
    assert isinstance(built.mlp.router.classifier, nn.Linear)
    assert not isinstance(built.mlp.router.classifier, QuantLinear)
    assert generic_adapter.layerwise_unit_filter(0, 'mlp.shared_mlp.down_proj')
    assert not generic_adapter.layerwise_unit_filter(0, 'mlp.router.classifier')


def test_mixed_dense_and_moe_layers_are_classified_per_layer(
    generic_adapter, monkeypatch
):
    from amct_pytorch.classic.quantize_layerwise.pipeline import targets_for_units
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    dense = nn.Module()
    dense.mlp = _Projection()
    moe = _moe_block(nn.ModuleList([_Projection()]))
    blocks = [dense, moe]
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: blocks[layer_idx])
    markers = generic_adapter.unit_target_markers()
    assert targets_for_units(['mlp.gate_proj'], markers) == ['mlp']
    assert targets_for_units(['mlp.experts.0.gate_proj'], markers) == ['moe']

    generic_adapter.quant_target = ['mlp']
    built_dense = generic_adapter.build_quant_block(0)
    assert isinstance(built_dense.mlp.gate_proj, QuantLinear)
    assert [unit.kind for unit in generic_adapter.iter_ptq_units(0, built_dense)] == [
        'mlp'
    ]

    generic_adapter.quant_target = ['moe']
    built_moe = generic_adapter.build_quant_block(1)
    assert isinstance(built_moe.mlp.experts[0].gate_proj, QuantLinear)
    assert isinstance(built_moe.mlp.shared_experts.gate_proj, QuantLinear)
    assert isinstance(built_moe.mlp.gate, nn.Linear)
    assert [unit.kind for unit in generic_adapter.iter_ptq_units(1, built_moe)] == [
        'moe'
    ]


def test_packed_moe_experts_stay_float_under_layerwise(generic_adapter, monkeypatch):
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.args.layerwise = True
    generic_adapter.quant_target = ['moe']
    packed = _PackedExperts()
    block = _moe_block(packed)
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    built = generic_adapter.build_quant_block(0)
    assert built.mlp.experts is packed
    assert isinstance(built.mlp.gate, nn.Linear)
    assert not isinstance(built.mlp.gate, QuantLinear)
    assert isinstance(built.mlp.shared_experts.gate_proj, QuantLinear)
    assert list(generic_adapter.iter_ptq_units(0, built)) == []


def test_a_derived_mlp_target_treats_a_packed_moe_layer_as_moe(
    generic_adapter, monkeypatch
):
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.args.layerwise = True
    generic_adapter.quant_target = ['mlp']
    packed = _PackedExperts()
    block = _moe_block(packed)
    block.mlp.shared_mlp = _Projection()
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    built = generic_adapter.build_quant_block(0)
    assert built.mlp.experts is packed
    assert isinstance(built.mlp.shared_mlp.gate_proj, QuantLinear)
    assert isinstance(built.mlp.shared_experts.gate_proj, QuantLinear)
    assert isinstance(built.mlp.gate, nn.Linear)
    assert list(generic_adapter.iter_ptq_units(0, built)) == []


def test_packed_moe_experts_are_refused_outside_layerwise(generic_adapter, monkeypatch):
    generic_adapter.quant_target = ['moe']
    block = _moe_block(_PackedExperts())
    monkeypatch.setattr(generic_adapter, 'block', lambda layer_idx: block)
    with pytest.raises(ValueError, match='packed 3D'):
        generic_adapter.build_quant_block(0)
    with pytest.raises(ValueError, match='packed 3D'):
        list(generic_adapter.iter_ptq_units(0, block))


def test_a_checkpoint_without_architectures_cannot_build_a_model(tiny_llama):
    config_path = os.path.join(tiny_llama, 'config.json')
    with open(config_path, 'r', encoding='utf-8') as handle:
        config = json.load(handle)
    stripped = dict(config, architectures=[])
    with open(config_path, 'w', encoding='utf-8') as handle:
        json.dump(stripped, handle)
    try:
        with pytest.raises(ValueError, match="no 'architectures'"):
            GenericModel(_adapter_args(tiny_llama), parse_block_spec(_declaration()))
    finally:
        with open(config_path, 'w', encoding='utf-8') as handle:
            json.dump(config, handle)


# ---- the whole layerwise run on a model no adapter names ------------------

WEIGHT_ONLY = {
    'pipeline': 'layerwise',
    'device': 'cpu',
    'quant_cfg': {
        'weights': {'type': 'int8', 'symmetric': True, 'strategy': 'channel'},
    },
    'algorithm': {'minmax'},
    'skip_layers': {'lm_head'},
}


def test_a_declared_model_runs_the_whole_layerwise_pipeline(tiny_llama, tmp_path):
    """FR001-008: a complete declaration quantizes the checkpoint."""
    from amct_pytorch.classic.quant_result import load_quant_manifest
    from amct_pytorch.classic.quantize_layerwise.pipeline import quantize_layerwise

    result_dir = tmp_path / 'declared'
    result_dir.mkdir()
    quantize_layerwise(
        tiny_llama,
        dict(WEIGHT_ONLY, block_spec=_declaration()),
        str(result_dir),
    )

    manifest = load_quant_manifest(str(result_dir))
    # Two layers, four attention projections and three FFN projections each.
    assert len(manifest['units']) == 14
    for entry in manifest['units']:
        assert entry['layer_name'].startswith('model.layers.')
        assert 'minmax' in entry['quant_config']['algorithm']


def test_a_non_declared_model_is_refused_before_any_file_is_written(
    tiny_llama, tmp_path
):
    """FR001-007: no declaration means a refusal that names the way in."""
    from amct_pytorch.classic.quantize_layerwise.pipeline import quantize_layerwise

    result_dir = tmp_path / 'undeclared'
    result_dir.mkdir()
    with pytest.raises(ValueError) as excinfo:
        quantize_layerwise(tiny_llama, dict(WEIGHT_ONLY), str(result_dir))
    message = str(excinfo.value)
    assert 'block_spec' in message
    assert 'num_layers' in message and 'decoder_cls_path' in message
    assert os.listdir(result_dir) == []


def test_an_incomplete_declaration_is_refused_before_any_file_is_written(
    tiny_llama, tmp_path
):
    """FR001-009: the missing fields are named."""
    from amct_pytorch.classic.quantize_layerwise.pipeline import quantize_layerwise

    result_dir = tmp_path / 'incomplete'
    result_dir.mkdir()
    incomplete = _declaration()
    incomplete.pop('decoder_cls_path')
    with pytest.raises(ValueError) as excinfo:
        quantize_layerwise(
            tiny_llama, dict(WEIGHT_ONLY, block_spec=incomplete), str(result_dir)
        )
    assert 'decoder_cls_path' in str(excinfo.value)
    assert os.listdir(result_dir) == []


def test_a_whitelisted_model_is_not_blocked_by_a_stale_block_spec():
    """A built-in adapter supplies the structure, so a leftover key is inert."""
    from amct_pytorch.classic.quantize_layerwise.config import LayerwiseConfig

    config = LayerwiseConfig.parse(dict(WEIGHT_ONLY, block_spec={'stale': True}))
    assert config.block_spec == {'stale': True}


def test_a_block_spec_of_the_wrong_type_is_refused():
    from amct_pytorch.classic.quantize_layerwise.config import (
        LayerwiseConfig,
        LayerwiseConfigError,
    )

    with pytest.raises(LayerwiseConfigError, match='block_spec must be a dict'):
        LayerwiseConfig.parse(dict(WEIGHT_ONLY, block_spec='model.layers.{idx}.'))


def test_the_generic_adapter_builds_lac_and_let_inside_the_linear(generic_adapter):
    """lac/let are owned by the wrapper; the decoder forward stays untouched."""
    from amct_pytorch.quantization.modules.quant_base import ActivationQuantizer
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.args.algos = ['lac', 'let']
    generic_adapter.args.is_per_tensor = False
    generic_adapter.quant_target = ['mlp']
    block = generic_adapter.build_quant_block(0)
    linear = block.get_submodule('mlp.down_proj')
    assert isinstance(linear, QuantLinear)
    assert isinstance(linear.activation_quantizer, ActivationQuantizer)
    assert 'lac' in linear.activation_quantizer.algorithms
    assert linear.structure_transform is not None
    # The rest of the recipe keeps working: the wrapper still forwards.
    inputs = torch.randn(
        1, 4, linear.linear.in_features, dtype=linear.linear.weight.dtype
    )
    assert linear(inputs).shape == (1, 4, linear.linear.out_features)


def test_the_generic_adapter_without_lac_let_keeps_plain_quant_linear(generic_adapter):
    from amct_pytorch.quantization.modules.quant_linear import QuantLinear

    generic_adapter.args.algos = ['lwc']
    generic_adapter.quant_target = ['mlp']
    block = generic_adapter.build_quant_block(0)
    linear = block.get_submodule('mlp.down_proj')
    assert type(linear) is QuantLinear
    assert not hasattr(linear, 'activation_quantizer')

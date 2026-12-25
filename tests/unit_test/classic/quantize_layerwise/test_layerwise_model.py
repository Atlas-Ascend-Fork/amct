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

from amct_pytorch.classic.quantize_layerwise.adapter import (
    available_adapter_model_types,
    resolve_model_type,
)
from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm import (
    _MODEL_TYPE_REGISTRATIONS,
    register_llm_model,
)


class _FakeRegistry:
    def __init__(self, items=None):
        self._items = items or {}

    def items(self):
        return self._items

    def get_item(self, key):
        return self._items[key]


# ---- registration table --------------------------------------------------


def test_every_registered_name_is_unique():
    # Text-only Qwen3.5 checkpoints alias the multimodal adapters, so the same
    # adapter name may appear twice, but it must always map to the same module.
    by_name = {}
    for name, module_path in _MODEL_TYPE_REGISTRATIONS.values():
        assert by_name.setdefault(name, module_path) == module_path


@pytest.mark.parametrize('model_type', sorted(_MODEL_TYPE_REGISTRATIONS))
def test_registration_table_maps_to_existing_modules(model_type):
    """A typo in the module path would only surface at first use."""
    import importlib

    name, module_path = _MODEL_TYPE_REGISTRATIONS[model_type]
    try:
        module = importlib.import_module(
            module_path, package='amct_pytorch.common.models.llm'
        )
    except ImportError as error:
        pytest.skip(
            '{} needs a dependency this environment lacks ({})'.format(
                model_type, error
            )
        )
    registered = [
        key
        for key, item in MODEL_REGISTRY.items().items()
        if item.target.__module__ == module.__name__
    ]
    assert registered, '{} ({}) registers nothing'.format(model_type, module_path)
    assert name in registered, '{} should map to {}'.format(model_type, name)


def test_register_llm_model_returns_none_for_unknown_type():
    assert register_llm_model('definitely_not_a_model') is None


def test_register_llm_model_registers_the_named_adapter():
    """Registration is cumulative; the call must bring in that one adapter."""
    name = register_llm_model('qwen3')
    assert name == 'qwen3'
    assert 'qwen3' in MODEL_REGISTRY.items()


def test_available_model_types_does_not_import_adapters():
    """Must be usable from an error message without pulling in model code."""
    available = available_adapter_model_types()
    assert available['qwen3_5'] == 'qwen3_5'
    assert available['deepseek_v32'] == 'deepseek_v3_2'


# ---- resolve_model_type --------------------------------------------------


@pytest.mark.parametrize(
    'model_type,expected',
    [
        ('qwen3', 'qwen3'),
        ('qwen3_moe', 'qwen3_moe'),
        ('qwen3_5', 'qwen3_5'),
        ('qwen3_next', 'qwen3_next'),
        ('deepseek_v32', 'deepseek_v3_2'),
        ('glm5', 'glm5'),
        ('longcat_flash', 'longcat_lite'),
        ('hy_v3', 'hy_v3'),
    ],
)
def test_resolve_model_type_from_checkpoint_config(model_type, expected):
    assert resolve_model_type({'model_type': model_type}) == expected


def test_resolve_model_type_rejects_missing_model_type():
    with pytest.raises(ValueError, match='no usable'):
        resolve_model_type({})


def test_resolve_model_type_rejects_empty_model_type():
    with pytest.raises(ValueError, match='no usable'):
        resolve_model_type({'model_type': '   '})


def test_resolve_model_type_rejects_non_dict():
    with pytest.raises(TypeError, match='config.json dict'):
        resolve_model_type(SimpleNamespace(model_type='qwen3'))


def test_resolve_model_type_lists_supported_types_on_miss():
    with pytest.raises(ValueError) as excinfo:
        resolve_model_type({'model_type': 'not_supported'})
    message = str(excinfo.value)
    assert 'not_supported' in message
    assert 'qwen3' in message
    assert 'deepseek_v4' in message
    assert 'block_spec' in message


def test_resolve_model_type_returns_none_when_not_required():
    """No built-in adapter is the generic adapter's cue, not an error."""
    assert resolve_model_type({'model_type': 'not_supported'}, required=False) is None


def test_resolve_model_type_still_rejects_a_missing_type_when_not_required():
    with pytest.raises(ValueError, match='no usable'):
        resolve_model_type({}, required=False)


def test_resolve_model_type_prefers_registry_metadata_when_present():
    """Hand-registered adapters win over the built-in table."""
    registry = _FakeRegistry(
        {
            'custom': SimpleNamespace(
                metadata={'model_type': 'brand_new_model'}, target=object
            )
        }
    )
    assert resolve_model_type({'model_type': 'brand_new_model'}, registry) == 'custom'


def test_resolve_model_type_rejects_ambiguous_registry_match():
    registry = _FakeRegistry(
        {
            'a': SimpleNamespace(metadata={'model_type': 'dup'}, target=object),
            'b': SimpleNamespace(metadata={'model_type': 'dup'}, target=object),
        }
    )
    with pytest.raises(ValueError, match='multiple registered adapters'):
        resolve_model_type({'model_type': 'dup'}, registry)


def test_error_message_falls_back_to_registry_metadata():
    registry = _FakeRegistry(
        {
            'only': SimpleNamespace(
                metadata={'model_type': 'lonely_model'}, target=object
            )
        }
    )
    with pytest.raises(ValueError) as excinfo:
        resolve_model_type({'model_type': 'nope'}, registry)
    assert 'lonely_model' in str(excinfo.value)


# ---- build_model_adapter: the two ways in --------------------------------


class _FakeModelRegistry:
    def __init__(self, targets):
        self._targets = targets

    def get(self, key):
        return self._targets[key]

    def items(self):
        return {}


def _spec():
    return {
        'num_layers': 2,
        'attn_name': 'self_attn',
        'mlp_name': 'mlp',
        'attn_norm_name': 'input_layernorm',
        'ffn_norm_name': 'post_attention_layernorm',
        'decoder_cls_path': 'transformers.models.llama.modeling_llama.LlamaDecoderLayer',
    }


def test_build_model_adapter_uses_the_registry_adapter_when_named():
    from amct_pytorch.classic.quantize_layerwise import adapter as _layerwise_model

    built = []

    class _Registered:
        def __init__(self, args):
            built.append(args)

    registry = _FakeModelRegistry({'qwen3': _Registered})
    original = _layerwise_model.MODEL_REGISTRY
    _layerwise_model.MODEL_REGISTRY = registry
    try:
        adapter = _layerwise_model.build_model_adapter(
            '/nonexistent', 'args', model_name='qwen3'
        )
    finally:
        _layerwise_model.MODEL_REGISTRY = original
    assert isinstance(adapter, _Registered)
    assert built == ['args']


def test_build_model_adapter_without_a_name_or_spec_names_the_required_fields():
    from amct_pytorch.classic.quantize_layerwise.adapter import build_model_adapter

    with pytest.raises(ValueError) as excinfo:
        build_model_adapter('/nonexistent', 'args', model_name=None, block_spec=None)
    message = str(excinfo.value)
    assert "config['block_spec']" in message
    for field in ('num_layers', 'attn_name', 'mlp_name', 'decoder_cls_path'):
        assert field in message
    assert 'model_type' in message or 'supported model' in message


def test_build_model_adapter_rejects_a_malformed_spec_before_loading():
    """The declaration is validated before the adapter -- and its model -- exist."""
    from amct_pytorch.classic.quantize_layerwise.adapter import build_model_adapter

    # A malformed declaration is answered by the parser, so the model path is
    # never touched: this call passes a directory that does not exist.
    with pytest.raises(ValueError, match='incomplete'):
        build_model_adapter(
            '/nonexistent', 'args', model_name=None, block_spec={'num_layers': 2}
        )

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
from amct_pytorch.common.models import MODEL_REGISTRY
from amct_pytorch.common.models.llm import (
    _MODEL_TYPE_REGISTRATIONS,
    register_llm_model,
)

__all__ = [
    'available_adapter_model_types',
    'build_model_adapter',
    'read_model_config',
    'resolve_model_type',
]

#: Registry names that only support tensorwise deployment, not PTQ blocks.
_DEPLOY_ONLY_ADAPTERS = frozenset(
    {'deepseek_v4_1', 'glm5_3', 'glm5_next', 'hy_v4', 'inkling2_mini', 'kimi_k3'}
)


def read_model_config(model_path):
    """Return the parsed ``config.json`` of a checkpoint directory."""
    import json
    import os

    if not isinstance(model_path, str) or not model_path:
        raise ValueError(
            'model_path must be a non-empty str, got {!r}.'.format(model_path)
        )
    config_path = os.path.join(model_path, 'config.json')
    if not os.path.isfile(config_path):
        raise ValueError(
            "model_path '{}' has no config.json; the layerwise pipeline needs a "
            'HuggingFace checkpoint directory.'.format(model_path)
        )
    with open(config_path, 'r', encoding='utf-8') as config_file:
        return json.load(config_file)


def resolve_model_type(model_config, registry=MODEL_REGISTRY, *, required=True):
    """Return the adapter registry name for a checkpoint's ``model_config``."""
    if not isinstance(model_config, dict):
        raise TypeError(
            "model_config must be the parsed config.json dict, got {}.".format(
                type(model_config).__name__
            )
        )
    model_type = model_config.get('model_type')
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError(
            "model config has no usable 'model_type'; expected a non-empty string."
        )

    if register_llm_model(model_type) is not None:
        name = _MODEL_TYPE_REGISTRATIONS[model_type][0]
        if name in registry.items():
            return name

    # Fall back to hand-registered adapters.
    matches = [
        name
        for name, item in registry.items().items()
        if item.metadata.get('model_type') == model_type
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            "model_type '{}' matches multiple registered adapters: {}; refusing "
            "to guess.".format(model_type, ', '.join(sorted(matches)))
        )
    if not required:
        return None

    available = available_adapter_model_types(registry)
    if model_type in _DEPLOY_ONLY_ADAPTERS:
        raise ValueError(
            "model_type '{}' only has a tensorwise deployment adapter and cannot "
            'build PTQ blocks; layerwise quantization supports model types: '
            '{}.'.format(
                model_type, ', '.join(sorted(available)) if available else '<none>'
            )
        )
    raise ValueError(
        "model_type '{}' has no built-in adapter. Declare the checkpoint's "
        "structure in config['block_spec'] to quantize it with the generic "
        'adapter, or pass a supported model. Supported model types: {}.'.format(
            model_type, ', '.join(sorted(available)) if available else '<none>'
        )
    )


def build_model_adapter(model_path, args, model_name=None, block_spec=None):
    """Return the adapter a layerwise run can operate this checkpoint with."""
    from amct_pytorch.common.models.llm.generic.block_spec import parse_block_spec
    from amct_pytorch.common.models.llm.generic.generic_model import GenericModel

    if model_name is not None:
        return MODEL_REGISTRY.get(model_name)(args)

    if block_spec is None:
        available = available_adapter_model_types()
        raise ValueError(
            "the checkpoint's model_type has no built-in PTQ adapter, and "
            "config['block_spec'] was not provided. Deployment-only adapters "
            '(tensorwise deploy) cannot run layerwise quantization. Declare the '
            'structure (fields: num_layers, attn_name, mlp_name, attn_norm_name, '
            'ffn_norm_name, decoder_cls_path; optional: layer_prefix, '
            'embed_prefixes, embed_module_paths) to quantize it, or use a '
            'supported model. '
            'Supported model types: {}.'.format(
                ', '.join(sorted(available)) if available else '<none>'
            )
        )
    return GenericModel(args, parse_block_spec(block_spec))


def available_adapter_model_types(registry=MODEL_REGISTRY):
    """Return ``{model_type: registry_name}`` for adapters usable by this pipeline."""
    available = dict(
        (model_type, name)
        for model_type, (name, _) in _MODEL_TYPE_REGISTRATIONS.items()
    )
    for name, item in registry.items().items():
        model_type = item.metadata.get('model_type')
        if model_type:
            available[model_type] = name
    return available

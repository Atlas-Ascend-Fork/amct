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
from amct_pytorch.classic.quantize_layerwise.llm.model_registry import (
    _CANONICAL_NAMES,
    available_llm_model_types,
    get_layerwise_adapter,
    is_deployment_only,
)

# Kept for callers/tests that inject a custom registry; production uses the
# private layerwise adapter table below.
MODEL_REGISTRY = None

__all__ = [
    'available_adapter_model_types',
    'build_model_adapter',
    'read_model_config',
    'resolve_model_type',
]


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


def _missing_adapter_message(model_type, available):
    supported = ', '.join(sorted(available)) if available else '<none>'
    if is_deployment_only(model_type):
        return (
            "model_type '{}' only has a tensorwise deployment adapter and cannot "
            'build PTQ blocks; layerwise quantization supports model types: '
            '{}.'.format(model_type, supported)
        )
    return (
        "model_type '{}' has no built-in adapter. Declare the checkpoint's "
        "structure in config['block_spec'] to quantize it with the generic "
        'adapter, or pass a supported model. Supported model types: {}.'.format(
            model_type, supported
        )
    )


def resolve_model_type(model_config, registry=None, *, required=True):
    """Return the adapter name for a checkpoint's ``model_config``."""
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

    if registry is not None:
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
        raise ValueError(
            _missing_adapter_message(
                model_type, available_adapter_model_types(registry)
            )
        )

    if model_type in _CANONICAL_NAMES:
        return _CANONICAL_NAMES[model_type]
    if not required:
        return None
    raise ValueError(
        _missing_adapter_message(model_type, available_adapter_model_types())
    )


def build_model_adapter(model_path, args, model_name=None, block_spec=None):
    """Return the adapter a layerwise run can operate this checkpoint with."""
    from amct_pytorch.classic.quantize_layerwise.llm.generic.block_spec import (
        parse_block_spec,
    )
    from amct_pytorch.classic.quantize_layerwise.llm.generic.generic_model import (
        GenericModel,
    )

    if model_name is not None:
        if MODEL_REGISTRY is not None:
            return MODEL_REGISTRY.get(model_name)(args)
        return get_layerwise_adapter(model_name)(args)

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


def available_adapter_model_types(registry=None):
    """Return ``{model_type: adapter_name}`` for adapters usable by this pipeline."""
    available = dict(available_llm_model_types())
    if registry is None:
        registry = MODEL_REGISTRY
    if registry is not None:
        for name, item in registry.items().items():
            model_type = item.metadata.get('model_type')
            if model_type:
                available[model_type] = name
    return available

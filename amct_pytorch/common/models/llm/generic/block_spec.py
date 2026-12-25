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


from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    'BlockSpec',
    'BlockSpecError',
    'DEFAULT_LAYER_PREFIX',
    'parse_block_spec',
]

#: Checkpoint-side prefix template of one decoder layer. The ``{idx}`` marker is
#: required: a declaration without it would point every layer at the same
#: weights, which loads and calibrates without complaint.
DEFAULT_LAYER_PREFIX = 'model.layers.{idx}.'

_REQUIRED_FIELDS = (
    'num_layers',
    'attn_name',
    'mlp_name',
    'attn_norm_name',
    'ffn_norm_name',
    'decoder_cls_path',
)
_OPTIONAL_FIELDS = (
    'layer_prefix',
    'embed_prefixes',
    'embed_module_paths',
)
_SUPPORTED_FIELDS = _REQUIRED_FIELDS + _OPTIONAL_FIELDS
_EMBED_KINDS = ('embed_tokens', 'norm', 'lm_head')


class BlockSpecError(ValueError):
    """Raised when a ``block_spec`` is incomplete or malformed."""


@dataclass(frozen=True)
class BlockSpec:
    """A validated structure declaration for one checkpoint family."""

    num_layers: int
    attn_name: str
    mlp_name: str
    attn_norm_name: str
    ffn_norm_name: str
    decoder_cls_path: str
    layer_prefix: str = DEFAULT_LAYER_PREFIX
    #: Checkpoint prefixes of the three modules outside the layers, keyed by
    #: ``embed_tokens`` / ``norm`` / ``lm_head``. Empty means the HuggingFace
    #: layout (``BaseModel.embed_prefix`` decides each one from a single base).
    embed_prefixes: Mapping[str, str] = None
    #: Module paths of the same three modules in the built HuggingFace model,
    #: keyed by ``embed_tokens`` / ``norm`` / ``lm_head``. Empty derives them
    #: from the detected decoder container; declare them for layouts whose
    #: module names differ (for example GPT-2's ``transformer.wte``).
    embed_module_paths: Mapping[str, str] = None

    def __post_init__(self):
        _validate_layer_prefix(self.layer_prefix)
        fields = _embed_mapping(
            self.embed_prefixes,
            'config.block_spec.embed_prefixes',
            require_trailing_dot=True,
        )
        object.__setattr__(self, 'embed_prefixes', fields)
        module_paths = _embed_mapping(
            self.embed_module_paths,
            'config.block_spec.embed_module_paths',
            require_trailing_dot=False,
        )
        object.__setattr__(self, 'embed_module_paths', module_paths)

    def weight_prefix(self, layer_idx):
        """Checkpoint prefix of layer ``layer_idx`` (trailing dot)."""
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise BlockSpecError(
                'layer_idx must be an int, got {!r}.'.format(layer_idx)
            )
        if not 0 <= layer_idx < self.num_layers:
            raise BlockSpecError(
                'layer_idx {} is outside the declared 0..{} range.'.format(
                    layer_idx, self.num_layers - 1
                )
            )
        return self.layer_prefix.format(idx=layer_idx)


def parse_block_spec(raw):
    """Return the validated :class:`BlockSpec` for a user's declaration."""
    if isinstance(raw, BlockSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise BlockSpecError(
            'config.block_spec must be a dict, got {}.'.format(type(raw).__name__)
        )

    unknown = sorted(set(raw) - set(_SUPPORTED_FIELDS))
    if unknown:
        raise BlockSpecError(
            'config.block_spec does not support {} field(s): {}; supported fields: '
            '{}.'.format(len(unknown), ', '.join(unknown), ', '.join(_SUPPORTED_FIELDS))
        )
    missing = [name for name in _REQUIRED_FIELDS if name not in raw]
    if missing:
        raise BlockSpecError(
            'config.block_spec is incomplete: {} required field(s) are missing ({}); '
            'required fields: {}.'.format(
                len(missing), ', '.join(missing), ', '.join(_REQUIRED_FIELDS)
            )
        )

    num_layers = raw['num_layers']
    if isinstance(num_layers, bool) or not isinstance(num_layers, int):
        raise BlockSpecError(
            'config.block_spec.num_layers must be an int, got {!r}.'.format(num_layers)
        )
    if num_layers <= 0:
        raise BlockSpecError(
            'config.block_spec.num_layers must be positive, got {}.'.format(num_layers)
        )

    names = {}
    for field in ('attn_name', 'mlp_name', 'attn_norm_name', 'ffn_norm_name'):
        names[field] = _module_attribute(raw[field], 'block_spec.{}'.format(field))

    decoder_cls_path = raw['decoder_cls_path']
    if not isinstance(decoder_cls_path, str) or '.' not in decoder_cls_path.strip():
        raise BlockSpecError(
            "config.block_spec.decoder_cls_path must be a dotted import path such "
            "as 'transformers.models.llama.modeling_llama.LlamaDecoderLayer', "
            'got {!r}.'.format(decoder_cls_path)
        )

    layer_prefix = raw.get('layer_prefix', DEFAULT_LAYER_PREFIX)
    _validate_layer_prefix(layer_prefix)

    embed_prefixes = raw.get('embed_prefixes')
    if embed_prefixes is not None and not isinstance(embed_prefixes, Mapping):
        raise BlockSpecError(
            'config.block_spec.embed_prefixes must be a dict, got {}.'.format(
                type(embed_prefixes).__name__
            )
        )

    embed_module_paths = raw.get('embed_module_paths')
    if embed_module_paths is not None and not isinstance(embed_module_paths, Mapping):
        raise BlockSpecError(
            'config.block_spec.embed_module_paths must be a dict, got {}.'.format(
                type(embed_module_paths).__name__
            )
        )

    return BlockSpec(
        num_layers=num_layers,
        attn_name=names['attn_name'],
        mlp_name=names['mlp_name'],
        attn_norm_name=names['attn_norm_name'],
        ffn_norm_name=names['ffn_norm_name'],
        decoder_cls_path=decoder_cls_path.strip(),
        layer_prefix=layer_prefix,
        embed_prefixes=embed_prefixes,
        embed_module_paths=embed_module_paths,
    )


def _validate_layer_prefix(layer_prefix):
    if not isinstance(layer_prefix, str) or not layer_prefix.strip():
        raise BlockSpecError(
            'config.block_spec.layer_prefix must be a non-empty str, got {!r}.'.format(
                layer_prefix
            )
        )
    if '{idx}' not in layer_prefix:
        raise BlockSpecError(
            'config.block_spec.layer_prefix must contain the {idx} marker so each '
            'layer reads its own weights, got ' + repr(layer_prefix) + '.'
        )
    if not layer_prefix.endswith('.'):
        raise BlockSpecError(
            "config.block_spec.layer_prefix must end with '.', got '{}'; it is a "
            'checkpoint prefix, and a partial name would load a neighbouring '
            'layer.'.format(layer_prefix)
        )
    try:
        layer_prefix.format(idx=0)
    except (IndexError, KeyError, ValueError) as error:
        raise BlockSpecError(
            "config.block_spec.layer_prefix is not a valid template: '{}' ({})".format(
                layer_prefix, error
            )
        ) from None


def _embed_mapping(value, field_name, *, require_trailing_dot):
    fields = dict(value or {})
    unknown = sorted(set(fields) - set(_EMBED_KINDS))
    if unknown:
        raise BlockSpecError(
            '{} does not support {} key(s): {}; supported keys: {}.'.format(
                field_name,
                len(unknown),
                ', '.join(unknown),
                ', '.join(_EMBED_KINDS),
            )
        )
    for kind, path in fields.items():
        if not isinstance(path, str) or not path.strip():
            raise BlockSpecError(
                '{}.{} must be a non-empty str, got {!r}.'.format(
                    field_name, kind, path
                )
            )
        if require_trailing_dot and not path.endswith('.'):
            raise BlockSpecError(
                "{}.{} must end with '.', got '{}'; it is a checkpoint prefix, "
                'and a partial name would load a neighbouring tensor.'.format(
                    field_name, kind, path
                )
            )
        if not require_trailing_dot and (
            path.startswith('.') or path.endswith('.') or '..' in path
        ):
            raise BlockSpecError(
                "{}.{} must be a dotted module path without empty segments, got "
                '{!r}.'.format(field_name, kind, path)
            )
    return fields


def _module_attribute(value: Any, field_name):
    """A single attribute name, e.g. ``self_attn``."""
    if not isinstance(value, str) or not value.strip():
        raise BlockSpecError(
            'config.{} must be a non-empty str, got {!r}.'.format(field_name, value)
        )
    name = value.strip()
    if '.' in name:
        raise BlockSpecError(
            'config.{} must be a single attribute name such as "self_attn", got '
            '{!r}.'.format(field_name, name)
        )
    if not name.isidentifier():
        raise BlockSpecError(
            'config.{} must be a valid Python identifier, got {!r}.'.format(
                field_name, name
            )
        )
    return name

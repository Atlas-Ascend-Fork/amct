# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

import copy

import torch.nn as nn

from amct_pytorch.algorithms import AlgorithmRegistry
from amct_pytorch.classic.quant_result import is_quant_result_supported

__all__ = [
    'ArtifactConversionError',
    'QuantizedUnit',
    'checked_export',
    'convert_algorithm_export',
    'load_reload_module',
]


class ArtifactConversionError(ValueError):
    """An algorithm's export cannot be loaded by the classic module."""


def _classic_class(artifact_algorithm, source_type='Linear'):
    """Return the classic module ``convert()`` will build for this unit."""
    names = (
        list(artifact_algorithm)
        if isinstance(artifact_algorithm, (list, tuple))
        else [artifact_algorithm]
    )
    if not names:
        raise ArtifactConversionError(
            'an artifact unit must name at least one algorithm.'
        )
    resolved = []
    for name in names:
        sources = AlgorithmRegistry.algo.get(name)
        if not sources:
            raise ArtifactConversionError(
                "algorithm '{}' is not registered in the classic registry, so no "
                'module can reload it.'.format(name)
            )
        quant_cls = sources.get(source_type)
        if quant_cls is None:
            raise ArtifactConversionError(
                "algorithm '{}' has no quantize module for source type '{}'; it "
                'registers {}.'.format(name, source_type, ', '.join(sorted(sources)))
            )
        if not is_quant_result_supported(quant_cls):
            raise ArtifactConversionError(
                "algorithm '{}' resolves to {}, which does not declare the artifact "
                'contract (supports_quant_result). The unit could be written but '
                'never reloaded.'.format(name, quant_cls.__name__)
            )
        resolved.append(quant_cls)
    if len({quant_cls for quant_cls in resolved}) != 1:
        raise ArtifactConversionError(
            "algorithms {} resolve to different reload classes for source type "
            "'{}'; one unit must reload as one class.".format(names, source_type)
        )
    return resolved[0]


def _reference_module(quant_cls, linear, layer_name, quant_config):
    """A classic module built the way ``convert()`` builds it."""
    return quant_cls(copy.deepcopy(linear), layer_name, quant_config)


def checked_export(
    algorithm_export,
    artifact_algorithm,
    module,
    layer_name,
    quant_config,
    source_type='Linear',
):
    """Return ``(tensors, non_tensor, quant_cls, reference)`` for a unit."""
    tensors, non_tensor = algorithm_export
    tensors = dict(tensors or {})
    non_tensor = dict(non_tensor or {})

    quant_cls = _classic_class(artifact_algorithm, source_type)
    declared = set(quant_cls.quant_param_keys())
    reference = _reference_module(quant_cls, module, layer_name, quant_config)

    undeclared = sorted((set(tensors) | set(non_tensor)) - declared)
    if undeclared:
        raise ArtifactConversionError(
            "algorithm '{}' exported {}, which {} does not declare; "
            'load_quant_params would reject the unit.'.format(
                artifact_algorithm, undeclared, quant_cls.__name__
            )
        )
    overlap = sorted(set(tensors) & set(non_tensor))
    if overlap:
        raise ArtifactConversionError(
            'algorithm \'{}\' exported {} as both a tensor and a scalar.'.format(
                artifact_algorithm, overlap
            )
        )

    for key, value in tensors.items():
        expected = getattr(reference, key, None)
        actual = value
        if hasattr(expected, 'dtype'):
            if actual.dtype != expected.dtype:
                raise ArtifactConversionError(
                    "algorithm '{}' exported '{}' as {} but {} declares {}; the "
                    'reload would replace the tensor with one of the wrong '
                    'dtype.'.format(
                        artifact_algorithm,
                        key,
                        actual.dtype,
                        quant_cls.__name__,
                        expected.dtype,
                    )
                )
            if tuple(actual.shape) != tuple(expected.shape):
                raise ArtifactConversionError(
                    "algorithm '{}' exported '{}' with shape {} but {} declares "
                    '{}; the reload compares shapes and would reject it.'.format(
                        artifact_algorithm,
                        key,
                        tuple(actual.shape),
                        quant_cls.__name__,
                        tuple(expected.shape),
                    )
                )

    # Keys the classic reload class insists on.
    missing = sorted(set(_required_keys(reference)) - set(tensors) - set(non_tensor))
    if missing:
        raise ArtifactConversionError(
            "algorithm '{}' exported no {}; {} requires them on reload.".format(
                artifact_algorithm, missing, quant_cls.__name__
            )
        )

    return tensors, non_tensor, quant_cls, reference


def convert_algorithm_export(
    algorithm_export,
    artifact_algorithm,
    module,
    layer_name,
    quant_config,
    source_type='Linear',
):
    """Return ``(tensors, non_tensor_params, quant_module_type)`` for a unit."""
    tensors, non_tensor, quant_cls, _ = checked_export(
        algorithm_export,
        artifact_algorithm,
        module,
        layer_name,
        quant_config,
        source_type=source_type,
    )
    return tensors, non_tensor, quant_cls.__name__


class QuantizedUnit(nn.Module):
    """A checked unit computing the numerics the deployed artifact produces."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inputs, *args, **kwargs):
        forward = getattr(self.module, 'fake_quant_forward', None)
        if not callable(forward):
            return self.module(inputs)
        return forward(inputs)


def load_reload_module(reference, tensors, non_tensor):
    """Load a checked unit and return the module that computes its output."""
    reference.load_quant_params(tensors, non_tensor)
    return QuantizedUnit(reference)


def _required_keys(reference):
    """Keys the constructed module will demand when a unit is loaded."""
    required = getattr(reference, 'required_quant_param_keys', None)
    if required is not None:
        keys = required() if callable(required) else required
        return list(keys)
    keys = set(getattr(reference, 'quant_param_keys', lambda: ())())
    single = []
    for name in keys:
        # Constructor-filled keys are the ones the reload overwrites.
        value = getattr(reference, name, None)
        if value is not None:
            single.append(name)
    return single

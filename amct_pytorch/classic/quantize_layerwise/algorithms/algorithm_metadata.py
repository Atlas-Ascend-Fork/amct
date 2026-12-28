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

from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)

__all__ = [
    'classic_algorithm_name',
    'requires_activations',
    'requires_training',
]


def classic_algorithm_name(name):
    """Return the classic-registry name ``name`` reloads as."""
    item = LAYERWISE_ALGO_REGISTRY.get_item(name)
    classic = item.metadata.get('classic_algorithm', name)
    if not isinstance(classic, str) or not classic:
        raise ValueError(
            "algorithm '{}' declares an invalid classic_algorithm {!r}.".format(
                name, classic
            )
        )
    return classic


def requires_activations(name):
    """Return whether ``name`` needs the layer's input activations to solve.

    Reads the ``requires_activations`` metadata key declared next to the
    algorithm. A missing declaration defaults to ``True`` so an unknown
    algorithm is treated as needing activations: capturing is a superset of
    what a weight-only algorithm needs, whereas skipping it would silently
    under-calibrate an algorithm that does.
    """
    item = LAYERWISE_ALGO_REGISTRY.get_item(name)
    return bool(item.metadata.get('requires_activations', True))


def requires_training(name):
    """Return whether ``name`` optimizes learnable parameters with gradients.

    Reads the ``requires_training`` metadata key declared next to the
    algorithm. The declaration is metadata rather than a module attribute so
    the layerwise pipeline can tell a calibration recipe from a gradient one
    without constructing an algorithm instance first. A missing declaration
    defaults to ``False``: a calibration algorithm is forward-only unless it
    says otherwise.
    """
    item = LAYERWISE_ALGO_REGISTRY.get_item(name)
    return bool(item.metadata.get('requires_training', False))


def resolvable_artifact_algorithms():
    """Return the classic algorithm names this pipeline can store, sorted."""
    names = set()
    for name, item in LAYERWISE_ALGO_REGISTRY.items().items():
        if item.metadata.get('classic_algorithm'):
            names.add(classic_algorithm_name(name))
    return sorted(names)

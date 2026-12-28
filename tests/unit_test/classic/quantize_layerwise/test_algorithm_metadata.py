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

import pytest

from amct_pytorch.classic.quantize_layerwise.algorithms import (
    classic_algorithm_name,
    requires_activations,
    requires_training,
    register_algorithms,
    resolvable_artifact_algorithms,
)

register_algorithms()


@pytest.mark.parametrize(
    'name, expected',
    [
        ('minmax', 'minmax'),
        ('awq', 'awq'),
        ('gptq', 'gptq'),
        ('smoothquant', 'smoothquant'),
    ],
)
def test_artifact_name_comes_from_metadata(name, expected):
    assert classic_algorithm_name(name) == expected


@pytest.mark.parametrize('name', ['lwc', 'let', 'lac', 'autoround'])
def test_a_recipe_without_a_fold_keeps_its_own_name(name):
    """No folding: a transform of the weight has its own unit, or no unit."""
    assert classic_algorithm_name(name) == name


def test_artifacts_cover_exactly_the_loaded_algorithms():
    """Only what a reload class reads back is listed."""
    assert resolvable_artifact_algorithms() == [
        'autoround',
        'awq',
        'gptq',
        'lac',
        'let',
        'lwc',
        'minmax',
        'smoothquant',
    ]


@pytest.mark.parametrize(
    'name, expected',
    [
        # Plain weight min/max decides from the weights alone.
        ('minmax', False),
        ('lwc', False),
        ('awq', True),
        ('gptq', True),
        ('smoothquant', True),
        ('let', True),
        ('lac', True),
    ],
)
def test_activation_need_is_declared_per_algorithm(name, expected):
    assert requires_activations(name) is expected


@pytest.mark.parametrize(
    'name, expected',
    [
        ('minmax', False),
        ('awq', False),
        ('gptq', False),
        ('smoothquant', False),
        ('lwc', True),
        ('lac', True),
        ('let', True),
        ('autoround', True),
    ],
)
def test_training_need_is_declared_per_algorithm(name, expected):
    assert requires_training(name) is expected

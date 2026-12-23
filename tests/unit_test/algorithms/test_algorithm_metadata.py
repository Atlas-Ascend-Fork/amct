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

from amct_pytorch.algorithms.quant import (
    classic_algorithm_name,
    requires_activations,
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


def test_artifacts_cover_exactly_the_calibration_algorithms():
    assert resolvable_artifact_algorithms() == [
        'awq',
        'gptq',
        'minmax',
        'smoothquant',
    ]


@pytest.mark.parametrize(
    'name, expected',
    [
        # Plain weight min/max decides from the weights alone.
        ('minmax', False),
        ('awq', True),
        ('gptq', True),
        ('smoothquant', True),
    ],
)
def test_activation_need_is_declared_per_algorithm(name, expected):
    assert requires_activations(name) is expected

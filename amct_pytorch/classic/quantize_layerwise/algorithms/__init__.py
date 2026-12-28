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

from amct_pytorch.algorithms.quant import AlgoBuildContext

from .base import QuantAlgorithmBase, WeightAlgoContext
from .algorithm_metadata import (
    classic_algorithm_name,
    requires_activations,
    requires_training,
    resolvable_artifact_algorithms,
)
from .registry import LAYERWISE_ALGO_REGISTRY

__all__ = [
    'AlgoBuildContext',
    'LAYERWISE_ALGO_REGISTRY',
    'QuantAlgorithmBase',
    'WeightAlgoContext',
    'classic_algorithm_name',
    'register_algorithms',
    'requires_activations',
    'requires_training',
    'resolvable_artifact_algorithms',
]

_REGISTERED = False


def register_algorithms():
    global _REGISTERED
    if _REGISTERED:
        return

    from .auto_clip import LAC, LWC  # noqa: F401
    from .auto_round import AutoRound  # noqa: F401
    from .awq import AWQ  # noqa: F401
    from .gptq import GPTQ  # noqa: F401
    from .let import LET  # noqa: F401
    from .minmax import MinMax  # noqa: F401
    from .smoothquant import SmoothQuant  # noqa: F401

    _REGISTERED = True

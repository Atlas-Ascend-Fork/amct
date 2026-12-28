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

from contextlib import contextmanager

from amct_pytorch.algorithms.registry_factory import ALGO_REGISTRY as _GLOBAL_REGISTRY

from . import register_algorithms
from .registry import LAYERWISE_ALGO_REGISTRY


@contextmanager
def layerwise_algorithm_registry():
    """Temporarily expose layerwise algorithms while a quant block is built.

    The public LLM quant wrappers instantiate algorithms through the classic
    ALGO_REGISTRY. We only swap the item table for the duration of block
    construction and restore the exact original table afterwards, so CLI and
    later full-pipeline code see no state change.
    """
    register_algorithms()
    saved = dict(_GLOBAL_REGISTRY._items)
    try:
        for name, item in LAYERWISE_ALGO_REGISTRY.items().items():
            _GLOBAL_REGISTRY._items[name] = item
        yield
    finally:
        _GLOBAL_REGISTRY._items.clear()
        _GLOBAL_REGISTRY._items.update(saved)

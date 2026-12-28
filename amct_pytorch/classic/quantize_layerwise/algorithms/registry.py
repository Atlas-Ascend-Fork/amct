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

from amct_pytorch.algorithms.quant.base import (
    QuantAlgorithmBase as PublicQuantAlgorithmBase,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
    LayerwiseAlgorithmMixin,
)
from amct_pytorch.common.utils.registry_factory import Registry


class LayerwiseAlgorithmRegistry(Registry):
    def _register(self, key, obj, force, metadata):
        if (
            not isinstance(obj, type)
            or not issubclass(obj, LayerwiseAlgorithmMixin)
            or not issubclass(obj, PublicQuantAlgorithmBase)
        ):
            raise TypeError(
                "Algorithm '{}' must inherit the layerwise algorithm protocol "
                '(LayerwiseAlgorithmMixin + QuantAlgorithmBase), got {!r}.'.format(
                    key, obj
                )
            )
        super()._register(key, obj, force, metadata)


LAYERWISE_ALGO_REGISTRY = LayerwiseAlgorithmRegistry('layerwise_algo')

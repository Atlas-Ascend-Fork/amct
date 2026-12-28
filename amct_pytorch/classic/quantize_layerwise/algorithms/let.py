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

from amct_pytorch.algorithms.quant.let import LET as _PublicLET
from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
    LayerwiseAlgorithmMixin,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)


@LAYERWISE_ALGO_REGISTRY.register(
    name="let",
    description="Learnable equivalent transformation",
    targets=("structure",),
    classic_algorithm="let",
    requires_activations=True,
    requires_training=True,
)
class LET(LayerwiseAlgorithmMixin, _PublicLET):
    """Layerwise LET wrapper adding the observe freeze hook."""

    def __init__(self, args, ctx):
        super().__init__(args, ctx)
        self.context = None
        self._observe_frozen = False

    def calib_forward(self, x, inv_t=False, name=None):
        if inv_t or getattr(self, '_observe_frozen', False):
            return x
        return super().calib_forward(x, inv_t=inv_t, name=name)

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
from typing import Any, Optional

import torch.nn as nn

from amct_pytorch.algorithms.quant.base import QuantAlgorithmBase as _PublicBase


@dataclass
class WeightAlgoContext:
    """The Linear an algorithm is being built for."""

    ori_module: Any = None
    layer_name: Optional[str] = None
    quant_config: Any = None


class LayerwiseAlgorithmMixin:
    """Layerwise-only context, freeze and deploy-export hooks."""

    context = None

    def set_context(self, context):
        """Bind the per-Linear recipe context used by the pipeline."""
        self.context = context

    def trainable_params(self):
        if getattr(self, '_observe_frozen', False):
            return []
        return super().trainable_params()

    def export_deploy_params(self):
        return None

    def _current_weight(self):
        module = getattr(getattr(self, 'context', None), 'ori_module', None)
        return None if module is None else module.weight

    def _context_layer_name(self):
        context = getattr(self, 'context', None)
        return getattr(context, 'layer_name', None) or '<unknown>'

    def _quant_config(self):
        config = getattr(getattr(self, 'context', None), 'quant_config', None)
        if config is None:
            raise RuntimeError(
                '{} cannot export deploy parameters without a per-layer recipe; '
                'the artifact records the granularity and dtype it was solved '
                'with.'.format(type(self).__name__.lower())
            )
        return config


class QuantAlgorithmBase(LayerwiseAlgorithmMixin, _PublicBase):
    """Layerwise base preserving the public algorithm contract."""

    def __init__(self):
        nn.Module.__init__(self)
        self.is_observe = False
        self._observe_frozen = False


__all__ = [
    'LayerwiseAlgorithmMixin',
    'QuantAlgorithmBase',
    'WeightAlgoContext',
]

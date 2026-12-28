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

import torch

from amct_pytorch.algorithms.quant.auto_round import AutoRound as _PublicAutoRound
from amct_pytorch.classic.quantize_layerwise.algorithms.base import (
    LayerwiseAlgorithmMixin,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.utils import calculate_int_channel_scale


def _int_weight_scale(weight, bits):
    """Per-output-channel scale AutoRound's integer grid rounds with."""
    return calculate_int_channel_scale(weight, bits)


def _int_pseudo_quantized_weight(weight, v, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = _int_weight_scale(weight, bits)
    offset = v.to(device=weight.device, dtype=weight.dtype)
    quantized = torch.round(weight / scale + offset).clamp(-qmax, qmax)
    return (quantized * scale).to(weight.dtype)


@LAYERWISE_ALGO_REGISTRY.register(
    name="autoround",
    description="Learnable rounding offsets inspired by Intel AutoRound",
    targets=("weight",),
    classic_algorithm="autoround",
    requires_activations=True,
    requires_training=True,
)
class AutoRound(LayerwiseAlgorithmMixin, _PublicAutoRound):
    """Layerwise AutoRound wrapper adding context and deploy export."""

    def __init__(self, args, w_bits, context=None):
        super().__init__(args, w_bits)
        self.context = context
        self._observe_frozen = False

    def export_deploy_for_weight(self, weight, quant_config):
        weights_cfg = quant_config['weights_cfg']
        if self.is_hif4:
            raise RuntimeError(
                "autoround with HiFloat4 of layer '{}' cannot be stored as a "
                'per-Linear unit: its exponent compensation is learned outside '
                'the integer grid a reload re-rounds on. Use an int weights '
                'recipe, or train it through the command line.'.format(
                    self._context_layer_name()
                )
            )
        if weights_cfg.get('symmetric') is False:
            raise RuntimeError(
                "autoround stores a symmetric weight scale of layer '{}', which "
                'the reload re-rounds on; an asymmetric weight recipe would '
                'need the learned offset itself, which no reload class can '
                'consume. Use a symmetric weights recipe.'.format(
                    self._context_layer_name()
                )
            )
        clipped_weight, v = self.prepare_deploy_weight(weight)
        pseudo_weight = _int_pseudo_quantized_weight(clipped_weight, v, self.bits).to(
            weight.dtype
        )
        scale_w = _int_weight_scale(clipped_weight, self.bits).to(torch.float32)
        return pseudo_weight, scale_w

    def export_deploy_params(self):
        weight = self._current_weight()
        if weight is None:
            return None
        pseudo_weight, scale_w = self.export_deploy_for_weight(
            weight, self._quant_config()
        )
        return {'weight': pseudo_weight.detach().cpu(), 'scale_w': scale_w}, {}

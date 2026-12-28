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
import torch

from amct_pytorch.classic.quantize_layerwise.algorithms.calibration import (
    CalibrationAlgorithm,
)
from amct_pytorch.classic.quantize_layerwise.algorithms.registry import (
    LAYERWISE_ALGO_REGISTRY,
)
from amct_pytorch.classic.quantize_op.utils import (
    calculate_progressive_weights_scale_factor,
    calculate_scale_offset,
)
from amct_pytorch.common.utils.vars import FLOAT4_E2M1, FLOAT8_E4M3FN


@LAYERWISE_ALGO_REGISTRY.register(
    name="smoothquant",
    description="Smooth the activation range into the weight, then quantize.",
    targets=("weight",),
    classic_algorithm="smoothquant",
    requires_activations=True,
    layerwise_only=True,
)
class SmoothQuant(CalibrationAlgorithm):
    """Fixed-strength smoothing; the strength comes from the recipe."""

    def __init__(self, args, w_bits=None, context=None):
        super().__init__(args, w_bits=w_bits, context=context)
        self.data_max = None
        self.data_min = None
        # Raw smoothed inputs are kept for the per-token activation scale.
        self.batch_input = None
        self.scale = None
        self.scale_w = None
        self.offset_w = None
        self.scale_d = None
        self.offset_d = None
        self.scale_w1 = None
        self.scale_w2 = None

    @property
    def _inputs_cfg(self):
        return (self.quant_config or {}).get('inputs_cfg') or {}

    @property
    def _weights_cfg(self):
        return (self.quant_config or {}).get('weights_cfg') or {}

    @property
    def smooth_strength(self):
        algorithm = (self.quant_config or {}).get('algorithm') or {}
        strength = (algorithm.get('smoothquant') or {}).get('smooth_strength')
        if strength is None:
            raise ValueError(
                "layer '{}' selects smoothquant without 'smooth_strength'; the "
                'reloaded module reads it back from the artifact, so it cannot '
                'be omitted.'.format(getattr(self.context, 'layer_name', '<unknown>'))
            )
        return strength

    def _accumulate_weight(self, weight):
        """Nothing per pass: the weight is read once, at solve time."""

    def _accumulate_activation(self, activation, weight):
        activation = activation.detach()
        flat = activation.reshape(-1, activation.shape[-1])
        batch_max = flat.amax(dim=0, keepdim=True)
        batch_min = flat.amin(dim=0, keepdim=True)
        # Statistics live where the weight does; captures arrive on CPU.
        if weight is not None:
            batch_max = batch_max.to(weight.device)
            batch_min = batch_min.to(weight.device)
        if self.data_max is None:
            self.data_max, self.data_min = batch_max, batch_min
        else:
            self.data_max = torch.where(
                batch_max > self.data_max, batch_max, self.data_max
            )
            self.data_min = torch.where(
                batch_min < self.data_min, batch_min, self.data_min
            )
        if self._inputs_cfg.get('strategy') == 'token':
            # Concatenate along the channel axis, as the classic module does.
            chunk = activation.cpu()
            if self.batch_input is None:
                self.batch_input = chunk
            else:
                self.batch_input = torch.cat((self.batch_input, chunk), dim=-1)

    def _smooth_factor(self):
        weight = self.weight
        if weight is None or self.data_max is None:
            raise RuntimeError(
                "layer '{}' selects smoothquant, which needs both the weight and "
                'the calibration activations; one of them never arrived.'.format(
                    getattr(self.context, 'layer_name', '<unknown>')
                )
            )
        alpha = self.smooth_strength
        activation = torch.max(self.data_max.abs(), self.data_min.abs())
        weight_max = weight.abs().amax(dim=0, keepdim=True)
        factor = (activation**alpha) / (weight_max ** (1 - alpha))
        invalid = (factor < torch.finfo(activation.dtype).eps) | ~torch.isfinite(factor)
        if invalid.any().item():
            factor = torch.where(
                invalid,
                torch.tensor(1.0, dtype=factor.dtype, device=factor.device),
                factor,
            )
        return factor

    def _weight_scale(self, weight):
        if self._weights_cfg.get('strategy') == 'tensor':
            weight_max = weight.max().reshape(1, 1)
            weight_min = weight.min().reshape(1, 1)
        else:
            weight_max = weight.max(dim=1, keepdim=True).values
            weight_min = weight.min(dim=1, keepdim=True).values
        return calculate_scale_offset(
            weight_max,
            weight_min,
            self._weights_cfg['symmetric'],
            self._weights_cfg['quant_type'],
        )

    def _solve(self):
        factor = self._smooth_factor()
        weight = self.weight * factor

        if (
            self._inputs_cfg.get('quant_type') == FLOAT8_E4M3FN
            and self._weights_cfg.get('quant_type') == FLOAT4_E2M1
        ):
            self.scale_w1, self.scale_w2 = calculate_progressive_weights_scale_factor(
                weight.data, group_size=self._weights_cfg.get('group_size')
            )
        else:
            self.scale_w, self.offset_w = self._weight_scale(weight)

        if self._inputs_cfg.get('strategy') == 'token':
            self.scale_d, self.offset_d = self._per_token_scale(factor)
        else:
            self.scale_d, self.offset_d = self._per_tensor_scale(factor)
        self.scale = factor

    def _per_token_scale(self, factor):
        if self.batch_input is None:
            raise RuntimeError(
                "layer '{}' asks for per-token activation quantization but no "
                'calibration batch was captured.'.format(
                    getattr(self.context, 'layer_name', '<unknown>')
                )
            )
        factor = factor.cpu()
        repeat = self.batch_input.shape[-1] // factor.shape[-1]
        smoothed = self.batch_input / factor.repeat(1, repeat)
        axes = list(range(smoothed.dim()))
        axes.pop(-2)
        return calculate_scale_offset(
            torch.amax(smoothed, dim=tuple(axes), keepdim=True),
            torch.amin(smoothed, dim=tuple(axes), keepdim=True),
            self._inputs_cfg['symmetric'],
            self._inputs_cfg['quant_type'],
        )

    def _per_tensor_scale(self, factor):
        return calculate_scale_offset(
            (self.data_max / factor).max().reshape(-1),
            (self.data_min / factor).min().reshape(-1),
            self._inputs_cfg['symmetric'],
            self._inputs_cfg['quant_type'],
        )

    def _deploy_params(self):
        tensors = {'scale': self.scale}
        if self.scale_w1 is not None or self.scale_w2 is not None:
            tensors['scale_w1'] = self.scale_w1
            tensors['scale_w2'] = self.scale_w2
        else:
            if self.scale_w is not None:
                tensors['scale_w'] = self.scale_w
            if self.offset_w is not None:
                tensors['offset_w'] = self.offset_w
        if self.scale_d is not None:
            tensors['scale_d'] = self.scale_d
            if self.offset_d is not None:
                tensors['offset_d'] = self.offset_d
        return tensors, {'smooth_strength': self.smooth_strength}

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

from amct_pytorch.classic.quantize_layerwise.algorithms.base import QuantAlgorithmBase
from amct_pytorch.quantization.dtypes import DTYPE_REGISTRY


class CalibrationAlgorithm(QuantAlgorithmBase):
    """Accumulate, solve once, export in the classic vocabulary."""

    def __init__(self, args, w_bits=None, context=None):
        super().__init__()
        self.args = args
        self.w_bits = w_bits if w_bits is not None else getattr(args, 'w_bits', None)
        self.context = context
        self._solved = False
        self._deploy = None
        self._batches_seen = 0
        self._quant_obj = None
        self._layer_weight = None

    @property
    def quant_config(self):
        """The classic per-layer recipe, or ``None`` when built without one."""
        return getattr(self.context, 'quant_config', None) if self.context else None

    @property
    def layer_name(self):
        return getattr(self.context, 'layer_name', None) if self.context else None

    @property
    def has_recipe(self):
        """Whether a per-layer recipe was supplied."""
        return self.quant_config is not None

    @property
    def weight(self):
        """The layer's weight: seeded by :meth:`calibrate`, else from context."""
        if self._layer_weight is not None:
            return self._layer_weight
        if self.context is None or self.context.ori_module is None:
            return None
        return self.context.ori_module.weight

    @property
    def quant_obj(self):
        """The dtype quantizer, built on first use."""
        if self._quant_obj is None:
            self._quant_obj = DTYPE_REGISTRY.get(self.args.quant_dtype)(
                self.w_bits,
                False,
                getattr(self.args, 'block_size_col', 128),
                getattr(self.args, 'scale_dtype', 'fp32'),
            )
        return self._quant_obj

    def _accumulate_weight(self, weight):
        """Called once per observing pass with this layer's weight."""

    def _accumulate_activation(self, activation, weight):
        """Called once per forward with the activation this layer consumes."""

    def _solve(self):
        """Decide the parameters. Called once, on demand."""
        raise NotImplementedError

    def _deploy_params(self):
        """Return ``(tensors, non_tensor_params)`` under their classic names."""
        raise NotImplementedError

    @property
    def batches_required(self):
        """How many calibration passes this recipe needs before it can solve."""
        return 0

    @property
    def _observing(self):
        """Whether an observing forward pass may still update this algorithm."""
        return bool(self.is_observe) and not getattr(self, '_observe_frozen', False)

    def calib_forward(self, weight, *args, **kwargs):
        """Observe one pass and return the weight untouched."""
        if not self._observing:
            return weight
        self._accumulate_weight(weight)
        return weight

    def observe_input(self, activation, weight=None):
        """Observe the activation this layer consumes."""
        if not self._observing:
            return
        self._accumulate_activation(activation, weight)
        self._batches_seen += 1

    def forward(self, weight, *args, **kwargs):
        # Weight-side transforms belong to quantize(); default is pass-through.
        return weight

    def calibrate(self, weight, batches):
        """Run the whole calibration for one layer, then solve."""
        self.absorb(batches, weight)
        self.finalize()
        return self

    def absorb(self, batches, weight=None):
        """Consume calibration batches, then stop short of solving."""
        if not self.has_recipe:
            raise RuntimeError(
                'calibrating {} needs a per-layer recipe, and none was '
                'supplied.'.format(type(self).__name__)
            )
        if weight is not None:
            self._layer_weight = weight
        for batch in batches:
            self._accumulate_activation(batch, self.weight)
            self._batches_seen += 1
        return self

    def finalize(self):
        """Solve once; later calls are no-ops."""
        if self._solved:
            return self._deploy
        required = self.batches_required
        if self._batches_seen < required:
            raise RuntimeError(
                "layer '{}' was calibrated with {} pass(es) but {} needs {}; "
                'the parameters it would export are under-calibrated.'.format(
                    self.layer_name or '<unknown>',
                    self._batches_seen,
                    type(self).__name__,
                    required,
                )
            )
        self._solve()
        self._deploy = self._deploy_params()
        self._solved = True
        return self._deploy

    def export_deploy_params(self):
        """``(tensors, non_tensor_params)`` a classic module can be rebuilt from."""
        self.finalize()
        tensors, non_tensor = self._deploy
        return dict(tensors), dict(non_tensor)

    def _activation_extremes(self, activation):
        """Per-channel ``(max, min)`` of one activation batch, as classic does."""
        granularity = (self.quant_config or {}).get('inputs_cfg', {}).get('strategy')
        if granularity == 'tensor':
            return (
                torch.max(activation).reshape(-1),
                torch.min(activation).reshape(-1),
            )
        # Per-token: reduce over all axes but the channel axis (-2).
        axes = list(range(activation.dim()))
        axes.pop(-2)
        return (
            torch.amax(activation, dim=tuple(axes), keepdim=True),
            torch.amin(activation, dim=tuple(axes), keepdim=True),
        )

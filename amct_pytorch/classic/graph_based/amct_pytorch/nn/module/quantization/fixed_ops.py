#!/usr/bin/env python3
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
"""Fixed shift value QAT operators: Linear / Conv2d / ConvTranspose2d.

Replacing a module with a ``*FixedPoint`` class opts into the fixed shift
value simulation.
The plain ``LinearQAT`` / ``Conv2dQAT`` / ``ConvTranspose2dQAT`` operators do not
set any fixed shift value state
(``shift_value_regime`` stays ``None``).

Exactly two modes are supported:

- **weight-only mode** (FP16*INT8): the user passes
  ``retrain_weight_config`` with real quant parameters (``dst_type`` /
  ``weights_retrain_algo``) and no activation quant -- the weight keeps
  the INT8 fake-quant retraining while the fixed shift error is
  simulated on top.
- **shift-only mode** (FP16*FP16): the user passes no quant config at
  all -- neither the weight nor the activation runs any fake quant,
  only the fixed shift error of the fp16 fixed-point pipeline is
  simulated.

Any other combination (activation quant, full quantization) is a
regular QAT use case of the corresponding quantization operator and
raises a clear error directing the user there.
"""

from .....amct_pytorch.common.shift_value.const import (
    FP16_FP16,
    FP16_INT8,
    default_shift_value,
)
from .conv2d import Conv2dQAT
from .conv_transpose_2d import ConvTranspose2dQAT
from .linear import LinearQAT

__all__ = ['LinearQATFixedPoint', 'Conv2dQATFixedPoint', 'ConvTranspose2dQATFixedPoint']


def _init_fixed_regime(qat):
    """Derive the fixed shift value regime on a *FixedPoint QAT module.

    Called from each ``*FixedPoint.from_float`` after the base-class construction:
    the module's own quant config decides the regime.

    - weight quant configured, no activation quant -> FP16_INT8 (weight-only mode; requires ``retrain_enable=True`` -- the weight
      quant factors come from ``wts_quant``, which never runs otherwise)
    - no quant config at all -> FP16_FP16 (shift-only mode;
      ``retrain_enable`` True or False both valid -- the fixed-point
      error is injected by the STE in ``forward`` either way)
    - activation quant configured -> full-quant QAT, rejected

    NOTE: the LinearQAT constructor auto-fills ``retrain_weight_config
    = {'channel_wise': False}`` even when the user provides none (the
    conv classes leave the dict empty), so a dict equal to exactly
    ``{'channel_wise': False}`` carries no user weight-quant intent and
    counts as "not configured". An explicitly configured granularity
    (``channel_wise: True``) IS a real weight-only request -- the
    pre-FixedPoint API expressed weight-only exactly that way.
    """
    wts_config = qat.retrain_weight_config
    if wts_config == {'channel_wise': False}:
        # the LinearQAT auto-fill default: identical to the conv classes'
        # empty dict -- no user weight-quant intent
        wts_config = {}
    has_weight_quant = bool(wts_config)
    has_act_quant = bool(qat.retrain_data_config)
    if has_weight_quant and not has_act_quant:
        if not qat.retrain_enable:
            raise ValueError(
                '{} weight-only mode (FP16*INT8) requires '
                'retrain_enable=True: with retrain_enable=False the '
                'wts_quant never runs, the weight quant factors stay '
                'NaN and the first forward fails with a misleading '
                'asymmetric-quantization error.'.format(type(qat).__name__)
            )
        # The weight-only mode is FP16*INT8: the fp16fixed S8 engine has
        # no INT4 / INT16 weight path -- reject non-INT8 dst_type here
        dst_type = qat.retrain_weight_config.get('dst_type', 'INT8')
        if dst_type != 'INT8':
            base = type(qat).__bases__[0].__name__
            raise ValueError(
                '{} supports the weight-only fixed shift value mode with INT8 weights only '
                '(FP16*INT8), got dst_type={}. Use the {} operator '
                'for non-INT8 weight quantization.'.format(
                    type(qat).__name__, dst_type, base
                )
            )
        # weight-only mode: the fixed shift simulation reads the weight quant
        # factors (wts_quant must run for real scales)
        qat.shift_value_regime = FP16_INT8
    elif not has_weight_quant and not has_act_quant:
        # no quant config at all: shift-only mode (the board's
        # fp16fixed pipeline applies to non-quantized layers)
        qat.shift_value_regime = FP16_FP16
    elif has_act_quant:
        # full-quantization config: not a fixed shift value mode -- fail fast so
        # the user switches to the plain QAT operator instead of silently
        # degrading
        base = type(qat).__bases__[0].__name__
        raise ValueError(
            '{} with activation quant configured is a '
            'full-quantization QAT, which the fixed shift value classes do not cover. Use the {} '
            'operator instead.'.format(type(qat).__name__, base)
        )
    if qat.shift_value_regime is not None:
        qat.fixed_shift_value = default_shift_value(qat.shift_value_regime)


class LinearQATFixedPoint(LinearQAT):
    """Linear QAT with the fixed shift value simulation.

    Usage::

        # weight-only mode (fixed shift value 13)
        qat = LinearQATFixedPoint.from_float(linear, config={
            "retrain_weight_config": {
                "dst_type": "INT8",
                "weights_retrain_algo": "arq_retrain",
                "channel_wise": True,
            },
        })

        # shift-only mode (fixed shift value 42)
        qat = LinearQATFixedPoint.from_float(linear)
    """

    @classmethod
    def from_float(cls, mod, config=None):
        qat = super().from_float(mod, config=config)
        _init_fixed_regime(qat)
        return qat


class Conv2dQATFixedPoint(Conv2dQAT):
    """Conv2d QAT with the fixed shift value simulation.

    Usage::
        # weight-only mode (fixed shift value 13)
        qat = Conv2dQATFixedPoint.from_float(conv, config={
            "retrain_weight_config": {
                "dst_type": "INT8",
                "weights_retrain_algo": "arq_retrain",
                "channel_wise": True,
            },
        })

        # shift-only mode (fixed shift value 42)
        qat = Conv2dQATFixedPoint.from_float(conv)
    """

    @classmethod
    def from_float(cls, mod, config=None):
        qat = super().from_float(mod, config=config)
        _init_fixed_regime(qat)
        return qat


class ConvTranspose2dQATFixedPoint(ConvTranspose2dQAT):
    """ConvTranspose2d QAT with the fixed shift value simulation.

    Usage::
        # weight-only mode (fixed shift value 13)
        qat = ConvTranspose2dQATFixedPoint.from_float(convt, config={
            "retrain_weight_config": {
                "dst_type": "INT8",
                "weights_retrain_algo": "arq_retrain",
                "channel_wise": True,
            },
        })

        # shift-only mode (fixed shift value 42)
        qat = ConvTranspose2dQATFixedPoint.from_float(convt)
    """

    @classmethod
    def from_float(cls, mod, config=None):
        qat = super().from_float(mod, config=config)
        _init_fixed_regime(qat)
        return qat

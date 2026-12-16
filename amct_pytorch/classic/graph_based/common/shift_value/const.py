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
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Shift-value-aware QAT constants (dependency-free import anchor).

``fake_quant`` pulls the fp16fixed simulation kernels through the
``nn.module.quantization`` package whose QAT subclasses in turn need the
regime constants below; keeping the constants in this dependency-free
module breaks that import cycle.
"""

from ....amct_pytorch.utils.vars import (
    FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT,
    FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT,
)

FP16_FP16 = 'fp16_fp16'
FP16_INT8 = 'fp16_int8'

# ONNX node types of the RNN family: these never carry a fixed shift
# value (the module-class gate is FIXED_SHIFT_VALUE_TYPES). Shared by
# the retrain pass matchers so a new excluded type lands in one place.
RNN_NODE_TYPES = ('LSTM', 'GRU')


def default_shift_value(quant_regime):
    """Return the regime default fixed_shift_value (QAT never searches).

    Only the two fp16fixed regimes carry a default; every other input
    (``None``, a typo, a future regime) is a caller bug and fails fast
    instead of silently falling back to the FP16_FP16 default and
    masking the configuration error.
    """
    if quant_regime == FP16_INT8:
        return FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT
    if quant_regime == FP16_FP16:
        return FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT
    raise ValueError(
        "unknown shift value regime {!r}, expected '{}' or '{}'".format(
            quant_regime, FP16_FP16, FP16_INT8
        )
    )

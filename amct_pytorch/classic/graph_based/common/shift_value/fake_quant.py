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
"""Shift-value-aware QAT fake quant functions.

The QAT path and the PTQ shift-value calibration MUST share the same
fp16fixed simulation kernels, so both paths use the functional
entries implemented under ``nn/module/fp16_fixed_point``:

- ``fp16_fp16``  : F16xF16 fixed point Cube Unit simulation (shift-only
  QAT regime, no INT8 fake quant).
- ``fp16_int8``  : F16xS8 simulation (weight-only QAT regime, the int8
  weight is rebuilt from the fake-quant module weight with the very same
  ``weight_quant_np`` as the deploy path).

The training forward inserts the fixed shift error through STE: the
forward value carries the simulated hardware error while the backward
gradient flows along the original QAT proxy graph.
"""

import torch

from ....amct_pytorch.common.shift_value.const import (
    FP16_FP16,
    FP16_INT8,
)
from ....amct_pytorch.nn.module.quantization.shift_value_kernel import (
    _rebuild_int8_weight,
)
from ....amct_pytorch.nn.module.fp16_fixed_point.matmul import (
    f16_matmul_f16,
    int32_dequant_to_fp16,
    f16_matmul_s8,
    int32_dequant_to_fp16_s8,
    _normalize_ascale,
    _s8_bias_to_int32,
)
from ....amct_pytorch.nn.module.fp16_fixed_point.conv2d import conv_f16f16
from ....amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import convt_f16f16
from ....amct_pytorch.nn.module.fp16_fixed_point.conv2d_s8 import conv_f16s8
from ....amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d_s8 import convt_f16s8


def _pads(padding):
    if isinstance(padding, int):
        padding = (padding, padding)
    return (padding[0], padding[0], padding[1], padding[1])


def _conv_transpose_output_shape(module, x):
    batch_size, _, in_h, in_w = x.shape
    out_h = (
        (in_h - 1) * module.stride[0]
        - 2 * module.padding[0]
        + module.dilation[0] * (module.kernel_size[0] - 1)
        + module.output_padding[0]
        + 1
    )
    out_w = (
        (in_w - 1) * module.stride[1]
        - 2 * module.padding[1]
        + module.dilation[1] * (module.kernel_size[1] - 1)
        + module.output_padding[1]
        + 1
    )
    return (batch_size, module.out_channels, out_h, out_w)


def _rebuild_s8_operands(object_module, weight_quant_info, weight):
    """Rebuild (int8_weight, ascale_sources) for the fp16_int8 regime.

    ``weight`` is the FP training operand the layer actually multiplies
    with (the fake-quant weight of the QAT module / the compressed
    weight of the CompModule, prune mask included), so the rebuilt int8
    weight matches the deployed operand of the proxy forward.
    """
    int8_weight, weight_scale = _rebuild_int8_weight(
        object_module, weight_quant_info, weight
    )
    # weight_scale carries one entry per OUTPUT channel: the conv
    # transpose int8 weight layout is [Cin, Cout // groups, kh, kw], so
    # the channel count comes from the module, not the weight shape
    if hasattr(object_module, 'out_channels'):
        out_channels = object_module.out_channels
    else:
        out_channels = object_module.out_features
    # keep the rebuilt operands on the module device: the kernels below
    # move the activation to the weight device
    device = object_module.weight.device
    int8_weight = int8_weight.to(device)
    weight_scale = _normalize_ascale(weight_scale.to(device), out_channels)
    return int8_weight, weight_scale


def linear_shift_value_fake_quant(
    inputs,
    weight,
    bias,
    fixed_shift_value,
    quant_regime,
    object_module=None,
    weight_quant_info=None,
):
    """Simulate the fp16fixed output of a Linear layer.

    ``inputs`` / ``weight`` are the FP training values (the fake-quant
    weight for the fp16_int8 regime); returns the simulated FP16 output
    cast back to float32. The reduction axis is zero padded to the
    16-element tile grid inside the kernels (``_align_and_broadcast``),
    the padding contributes nothing to the MAC, so any reduction size
    is simulated here.
    """
    if quant_regime == FP16_FP16:
        accumulator = f16_matmul_f16(
            inputs.to(torch.float16),
            weight.to(torch.float16),
            bias,
            fixed_shift_value,
        )
        return int32_dequant_to_fp16(accumulator, fixed_shift_value).to(torch.float32)
    if quant_regime == FP16_INT8:
        if object_module is None or weight_quant_info is None:
            raise NotImplementedError(
                'the fp16_int8 regime needs the object module and the '
                'weight quant factors.'
            )
        int8_weight, weight_scale = _rebuild_s8_operands(
            object_module, weight_quant_info, weight
        )
        ascale = weight_scale * float(2.0 ** (fixed_shift_value - 29))
        bias_int = _s8_bias_to_int32(bias, ascale) if bias is not None else None
        accumulator = f16_matmul_s8(
            inputs.to(torch.float16),
            int8_weight,
            bias_int,
            fixed_shift_value,
            None,
        )
        return int32_dequant_to_fp16_s8(accumulator, ascale).to(torch.float32)
    raise NotImplementedError("unknown quant regime '{}'".format(quant_regime))


def conv2d_shift_value_fake_quant(
    inputs,
    weight,
    bias,
    module_attrs,
    fixed_shift_value,
    quant_regime,
    object_module=None,
    weight_quant_info=None,
):
    """Simulate the fp16fixed output of a Conv2d layer.

    ``module_attrs`` carries stride / padding / dilation / groups of the
    original module. The per-output reduction (in_channels // groups *
    kh * kw) is zero padded to the 16-element tile grid inside the
    kernel, so any channel count / kernel size is simulated here.
    """
    groups = module_attrs.get('groups', 1)
    if quant_regime == FP16_FP16:
        return conv_f16f16(
            inputs.to(torch.float16),
            weight.to(torch.float16),
            bias,
            _pads(module_attrs['padding']),
            tuple(module_attrs['stride']),
            tuple(module_attrs['dilation']),
            groups,
            fixed_shift_value,
        ).to(torch.float32)
    if quant_regime == FP16_INT8:
        int8_weight, weight_scale = _rebuild_s8_operands(
            object_module, weight_quant_info, weight
        )
        ascale = weight_scale * float(2.0 ** (fixed_shift_value - 29))
        return conv_f16s8(
            inputs.to(torch.float16),
            int8_weight,
            bias,
            ascale,
            _pads(module_attrs['padding']),
            tuple(module_attrs['stride']),
            tuple(module_attrs['dilation']),
            groups,
            fixed_shift_value,
        ).to(torch.float32)
    raise NotImplementedError("unknown quant regime '{}'".format(quant_regime))


def conv_transpose2d_shift_value_fake_quant(
    inputs,
    weight,
    bias,
    module_attrs,
    fixed_shift_value,
    quant_regime,
    object_module=None,
    weight_quant_info=None,
):
    """Simulate the fp16fixed output of a ConvTranspose2d layer.

    The per-output reduction (in_channels // groups * kh * kw) is zero
    padded per group to the 16-element tile grid inside the kernel, so
    any channel count / kernel size / group count is simulated here.
    """
    groups = module_attrs.get('groups', 1)
    output_shape = _conv_transpose_output_shape(module_attrs['module'], inputs)
    if quant_regime == FP16_FP16:
        return convt_f16f16(
            inputs.to(torch.float16),
            weight.to(torch.float16),
            bias,
            _pads(module_attrs['padding']),
            tuple(module_attrs['stride']),
            tuple(module_attrs['dilation']),
            groups,
            output_shape,
            fixed_shift_value,
        ).to(torch.float32)
    if quant_regime == FP16_INT8:
        int8_weight, weight_scale = _rebuild_s8_operands(
            object_module, weight_quant_info, weight
        )
        ascale = weight_scale * float(2.0 ** (fixed_shift_value - 29))
        return convt_f16s8(
            inputs.to(torch.float16),
            int8_weight,
            bias,
            ascale,
            _pads(module_attrs['padding']),
            tuple(module_attrs['stride']),
            tuple(module_attrs['dilation']),
            groups,
            output_shape,
            fixed_shift_value,
        ).to(torch.float32)
    raise NotImplementedError("unknown quant regime '{}'".format(quant_regime))

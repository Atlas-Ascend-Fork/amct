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
"""STE entry of the shift-value-aware QAT training forward.

This module must stay free of kernel-level imports: the CompModule /
single-op QAT subclasses import it at module load time and the fp16fixed
simulation kernels live behind the ``nn.module.quantization`` package,
which itself imports those QAT subclasses (a module-level import here
would close an import cycle). The simulations are pulled lazily inside
the forward -- by then every module is fully initialized.
"""

import torch


def apply_shift_value_fake_quant(
    object_module,
    inputs,
    proxy_output,
    quant_regime,
    fixed_shift_value,
    weight_quant_info=None,
    sim_weight=None,
):
    """Insert the fixed shift error into the QAT proxy output via STE.

    Args:
        object_module: the original ``nn.Linear`` / ``nn.Conv2d`` /
            ``nn.ConvTranspose2d`` (weight / bias / attrs source).
        inputs: the layer input tensor (FP16 path operand).
        proxy_output: the original QAT forward output, STE reuses its
            autograd graph for the backward pass.
        quant_regime: ``'fp16_fp16'`` or ``'fp16_int8'``.
        fixed_shift_value: the fixed shift value used by BOTH the
            training forward simulation and the final record.
        weight_quant_info: ``{'scale_w': [...], 'offset_w': [...],
            'wts_type': 'INT8'}`` for the fp16_int8 regime.
        sim_weight: the weight operand of the simulation. Defaults to
            ``object_module.weight`` (the single-op QAT modules carry
            their fake-quant / raw training weight there); the
            CompModules pass their compressed weight so a
            structured-prune mask is honoured in the simulated forward
            as well (the STE output value must reflect the pruned
            weight the proxy graph trains with).

    Returns:
        The STE output. A ``NotImplementedError`` (unknown regime or
        module type) is a configuration error and fails fast instead
        of silently bypassing: a bypassed layer would still record and
        deploy the regime default fixed_shift_value, leaving the
        training forward and the deployment semantics silently
        inconsistent.
    """
    # runtime import: breaks the load-time cycle described in the module
    # docstring, every module is fully initialized once training runs
    from ....amct_pytorch.common.shift_value.fake_quant import (
        linear_shift_value_fake_quant,
        conv2d_shift_value_fake_quant,
        conv_transpose2d_shift_value_fake_quant,
    )

    weight = object_module.weight if sim_weight is None else sim_weight
    if isinstance(object_module, torch.nn.Linear):
        shifted = linear_shift_value_fake_quant(
            inputs,
            weight,
            object_module.bias,
            fixed_shift_value,
            quant_regime,
            object_module,
            weight_quant_info,
        )
    elif isinstance(object_module, torch.nn.Conv2d):
        shifted = conv2d_shift_value_fake_quant(
            inputs,
            weight,
            object_module.bias,
            {
                'stride': object_module.stride,
                'padding': object_module.padding,
                'dilation': object_module.dilation,
                'groups': object_module.groups,
            },
            fixed_shift_value,
            quant_regime,
            object_module,
            weight_quant_info,
        )
    elif isinstance(object_module, torch.nn.ConvTranspose2d):
        shifted = conv_transpose2d_shift_value_fake_quant(
            inputs,
            weight,
            object_module.bias,
            {
                'stride': object_module.stride,
                'padding': object_module.padding,
                'dilation': object_module.dilation,
                'groups': object_module.groups,
                'module': object_module,
            },
            fixed_shift_value,
            quant_regime,
            object_module,
            weight_quant_info,
        )
    else:
        raise NotImplementedError(
            'no fp16fixed simulation for module type {}'.format(
                type(object_module).__name__
            )
        )

    # STE: the forward value carries the fixed shift error, the backward
    # gradient flows along the original QAT proxy graph. The detached
    # shifted term is cast onto the proxy graph's dtype (NOT the
    # simulation's fp32): with a fp16 training proxy the shifted output
    # is silently upcast by .to(shifted.dtype) (always fp32), dragging
    # the entire STE output to fp32; anchoring on proxy_output.dtype
    # keeps the training graph's precision contract
    return (
        shifted.detach().to(proxy_output.dtype) - proxy_output.detach() + proxy_output
    )

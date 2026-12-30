# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

import math
import torch

from amct_pytorch.common.utils.quant_util import quant_dequant_tensor, quant_tensor
from amct_pytorch.common.utils.quant_util import convert_to_per_group_shape
from amct_pytorch.common.utils.vars import (
    FLOAT8_E4M3FN,
    FLOAT4_E2M1,
    HIFLOAT8,
    QUANTILE_EMA_ALPHA,
    QUANTILE_EMA_BETA,
)

FLT_EPSILON = 1.192092896e-7
QUANT_SCOPE = {
    FLOAT4_E2M1: 6.0,
    FLOAT8_E4M3FN: 448.0,  # 256 * 1.75
    HIFLOAT8: 16.0,
}
# 1 / KVCACHE_SCALE_MIN = 1e4 stays below the fp16 max (65504), so the reciprocal used by the
# deploy op is finite even when the calibrated max abs of k/v is 0 or extremely small
KVCACHE_SCALE_MIN = 1e-4


def process_scale(scale, offset, symmetric, numbit=8):
    """
    Function: check the validity of quant factor(scale)'s range
    Inputs:
        scale: torch.Tensor, quant factor
        offset: torch.Tensor, quant factor
        with_offset: bool, with offset or not
        numbit: int, quant bits
    Outputs:
        scale: torch.Tensor, quant factor
        offset: torch.Tensor, quant factor
    """
    base_bit = 2.0
    if symmetric:
        scale = torch.where(
            scale < FLT_EPSILON, torch.tensor(1.0, device=scale.device), scale
        )
    else:
        offset = torch.where(
            scale < FLT_EPSILON,
            torch.tensor(-pow(base_bit, numbit - 1), device=offset.device),
            offset,
        )
        scale = torch.where(
            scale < FLT_EPSILON, torch.tensor(1.0, device=scale.device), scale
        )
    check_scale_offset(scale, offset)
    return scale, offset


def check_scale_offset(scale, offset):
    """
    Function: check scale and offset for ops
    Inputs:
        scale: torch.Tensor
        offset: torch.Tensor
    """
    valid = True
    if not torch.all(torch.isfinite(scale)):
        valid = False
    if not torch.all(torch.isfinite(1 / scale)):
        valid = False
    if not valid:
        raise RuntimeError("Param scale has invalid value inf, nan or zeros!")

    if offset is not None and not torch.all(torch.isfinite(offset)):
        raise RuntimeError("Param offset has invalid value inf or nan!")


def calculate_int_channel_scale(weight, bits):
    """Per-output-channel symmetric scale the int training grid rounds with."""
    qmax = 2 ** (bits - 1) - 1
    return (torch.abs(weight).max(dim=1, keepdim=True)[0] / qmax).clamp_min(1e-9)


def calculate_scale_offset(data_max, data_min, symmetric, data_type):
    """
    Function: calculate scale and offset using min-max algorithms
    Parameters: data_max: max value in calibration data
                data_min: min value in calibration data
                symmetric: do symmetric quant
                data_type: Type of integer data (e.g., INT8, INT4)
    Return: scale: scale in quant factors
            offset: offset in quant factors
    """
    data_max = data_max.to(torch.float32)
    data_min = data_min.to(torch.float32)
    if symmetric:
        if data_type in (FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8):
            quant_scope = get_float_quant_scope(data_type)
        else:
            abs_max_is_negative = data_max.abs() < data_min.abs()
            quant_scope = get_int_quant_scope(data_type, symmetric, abs_max_is_negative)
        boundary = torch.where(
            abs(data_max) > abs(data_min), abs(data_max), abs(data_min)
        )
        scale = boundary / quant_scope
        offset = None
    else:
        # clamp lower bound of data_max to 0
        data_max = torch.clamp(data_max, 0, None)
        # clamp upper bound of data_max to 0
        data_min = torch.clamp(data_min, None, 0)
        quant_scope = get_int_quant_scope(data_type, symmetric)

        scale = (data_max - data_min) / quant_scope
        offset = torch.where(
            data_max != data_min,
            -math.ceil(quant_scope / 2) - data_min / scale,
            torch.tensor(
                -math.ceil(quant_scope / 2),
                dtype=data_max.dtype,
                device=data_max.device,
            ),
        )
    int_quant_bits = int(data_type.replace('int', '')) if 'int' in data_type else None
    scale, offset = process_scale(scale, offset, symmetric, int_quant_bits)
    scale = scale.to(torch.float32)
    offset = None if offset is None else offset.round().to(torch.int32)
    return scale, offset


def get_weight_min_max_by_granularity(weight_data, quant_config):
    """
    Calculate the minimum and maximum values of weights based on the module type and weight data.
    The calculation method depends on the granularity setting in the quantization configuration.

    Parameters:
    weight_data (Tensor): Weight data
    quant_config (dict): Quantization configuration

    Returns:
    tuple: A tuple containing the minimum and maximum values of the weights
    """
    if quant_config.get('weights_cfg').get('strategy') == 'channel':
        weight_max = weight_data.max(dim=1, keepdim=True).values
        weight_min = weight_data.min(dim=1, keepdim=True).values
    elif quant_config.get('weights_cfg').get('strategy') == 'tensor':
        weight_max = weight_data.max().reshape(1, 1)
        weight_min = weight_data.min().reshape(1, 1)
    else:
        # weight: [n, k] -> [cout, cin//group_size, group_size]
        group_size = quant_config.get('weights_cfg').get("group_size")
        weight_all = convert_to_per_group_shape(weight_data, group_size)
        weight_max = weight_all.max(
            dim=-1, keepdim=True
        ).values  # [cout, cin//group_size, 1]
        weight_min = weight_all.min(
            dim=-1, keepdim=True
        ).values  # [cout, cin//group_size, 1]

    return weight_min, weight_max


def calculate_hifloat8_weight_scale(weight_data, strategy):
    """
    Function: compute the HiFloat8 weight scale (channel/tensor, flattened to 1-D).

    Scales the per-group absolute maximum into the HiF8 normal range
    (max(abs(weight)) / 16). HiFloat8 is always symmetric (the config layer rejects
    asymmetric), so the scale covers whichever side of zero holds the larger
    magnitude. Shared by the cast quantize op (HIF8CastQuant) and deploy op
    (NpuHIF8CastLinear) to keep scales aligned.

    Parameters:
        weight_data (Tensor): weight data
        strategy (str): weight quant granularity, 'channel' or 'tensor'
    Returns:
        Tensor: HiFloat8 weight scale flattened to 1-D
    """
    weight_abs = weight_data.abs()
    if strategy == 'tensor':
        weight_max = weight_abs.max().reshape(1, 1)
    else:
        weight_max = weight_abs.max(dim=1, keepdim=True).values
    scale_w = (weight_max / QUANT_SCOPE[HIFLOAT8]).to(torch.float32)
    scale_w, _ = process_scale(scale_w, None, symmetric=True)
    scale_w = (
        scale_w.repeat(weight_data.shape[0], 1) if scale_w.shape[0] == 1 else scale_w
    )
    return scale_w.reshape(-1)


def convert_to_dst_shape(input_tensor, dst_shape):
    """
    Converts a flattened tensor back to its destination 2D shape by truncating excess elements.

    Parameters:
        input_tensor (Tensor): Input tensor to be reshaped (can be padded or extended)
        dst_shape (tuple): destination 2D shape (rows, columns) to restore

    Returns:
        Tensor: Reshaped tensor matching the destination dimensions
    """
    if input_tensor.shape == dst_shape:
        return input_tensor

    out_tensor = input_tensor.reshape(
        input_tensor.shape[0], input_tensor.shape[1] * input_tensor.shape[2]
    )[: dst_shape[0], : dst_shape[1]]
    return out_tensor


def get_int_quant_scope(data_type, symmetric, abs_max_is_negative=False):
    """
    Get the quantization step for integer data types.

    Args:
        data_type: Type of integer data (e.g., INT8, INT4)
        symmetric: True if using symmetric quantization, False for asymmetric
        abs_max_is_negative: The absolute value of the maximum value of the original data is negative

    Returns:
        quantization step
    """
    quant_bits = int(data_type.replace('int', ''))
    if not symmetric:
        return pow(2, quant_bits) - 1

    # Symmetric quantization, asymmetric quantization range (-128, 127), use 127 for positive values and
    # 128 for negative values when the absolute value of the original data is the maximum.
    return abs_max_is_negative + pow(2, quant_bits - 1) - 1


def get_float_quant_scope(data_type):
    """
    Get the quantization step for float data types.

    Args:
        data_type: Type of float data (e.g., FLOAT4E2M1, FLOAT4E1M2)

    Returns:
        quantization step
    """
    return QUANT_SCOPE[data_type]


def calculate_progressive_weights_scale_factor(weight, group_size=32):
    """
    Function: calculate two level weights's quant factor and do fakequant
    Parameters:
    quant_config: configuration of quantization
    group_size: scale w2 per group size
    """
    # weight per-channel to fp8_e4m3fn, per-group to fp4_e2m1
    scale_w1, _ = calculate_scale_offset(
        weight.max(dim=-1).values, weight.min(dim=-1).values, True, FLOAT8_E4M3FN
    )
    weight = weight.transpose(-1, -2)
    weight_fp8e4m3fn, _ = quant_tensor(weight, FLOAT8_E4M3FN, scale_w1)
    weight_fp8e4m3fn = (
        weight_fp8e4m3fn.transpose(-1, -2).reshape(-1, group_size).to(weight.dtype)
    )

    scale_w2, _ = calculate_scale_offset(
        weight_fp8e4m3fn.max(dim=-1).values,
        weight_fp8e4m3fn.min(dim=-1).values,
        True,
        FLOAT4_E2M1,
    )
    # scale_w1 [g] -> [g,1]
    scale_w2 = scale_w2.unsqueeze(1)

    return scale_w1, scale_w2


def apply_progressive_quant(weight, scale_w1, scale_w2, group_size=32):
    if list(scale_w1.shape) != [weight.shape[0]]:
        raise RuntimeError(
            "scale_w1.shape should be [{}] current shape is {}".format(
                weight.shape[0], list(scale_w1.shape)
            )
        )
    group = int(weight.shape[0] * weight.shape[1] / group_size)
    if list(scale_w2.shape) != [group, 1]:
        raise RuntimeError(
            "scale_w2.shape should be [{}, 1] current shape is {}".format(
                group, list(scale_w2.shape)
            )
        )

    # weight -> n, k
    # quantized_weight_fp8 -> k, n
    quantized_weight_fp8, _ = quant_tensor(
        weight.transpose(-1, -2), FLOAT8_E4M3FN, scale_w1
    )
    # quantized_weight_fp4 -> n*k/g, g
    quantized_weight_fp4, _ = quant_tensor(
        quantized_weight_fp8.transpose(-1, -2).reshape(-1, group_size).to(weight.dtype),
        FLOAT4_E2M1,
        scale_w2,
    )
    import torch_npu

    # quantized_weight_fp4 -> n, k/2
    quantized_weight = torch_npu.npu_dtype_cast(
        quantized_weight_fp4.reshape(weight.shape).npu(),
        dtype=torch_npu.float4_e2m1fn_x2,
    )
    # npu_op need quantized_weight.t for fp8*fp4
    return quantized_weight.transpose(-1, -2)


def calculate_quantile_ema_scale(
    previous_scale, current_scale, alpha=QUANTILE_EMA_ALPHA, beta=QUANTILE_EMA_BETA
):
    """
    Function: calculate exponential moving average scale for quantile quantization
    Args:
        previous_scale: previous scale value
        current_scale: current scale value
        alpha: weight for previous scale (default 0.99)
        beta: weight for current scale (default 0.01)
    Returns:
        ema_scale: exponential moving average scale
    """
    return alpha * previous_scale + beta * current_scale


def calculate_kvcache_scale(max_abs):
    """
    Function: calculate the kvcache dequant scale (max_abs / hifloat8 quant scope) with a
              lower bound, so that 1 / scale stays finite on the deploy side
    Args:
        max_abs: max abs of the calibrated k or v states, a tensor
    Returns:
        kvcache dequant scale, float32 tensor
    """
    return (
        (max_abs / QUANT_SCOPE[HIFLOAT8]).clamp_min(KVCACHE_SCALE_MIN).to(torch.float32)
    )


def apply_progressive_quant_dequant(weight, scale_w1, scale_w2, group_size=32):
    if list(scale_w1.shape) != [weight.shape[0]]:
        raise RuntimeError(
            "scale_w1.shape should be [{}] current shape is {}".format(
                weight.shape[0], list(scale_w1.shape)
            )
        )
    group = int(weight.shape[0] * weight.shape[1] / group_size)
    if list(scale_w2.shape) != [group, 1]:
        raise RuntimeError(
            "scale_w2.shape should be [{}, 1] current shape is {}".format(
                group, list(scale_w2.shape)
            )
        )

    # scale_w2 is fitted in fp8-quantized space, so fp4 stage must consume fp8
    # quantized values (cast to float), not dequantized weights.
    q_w_fp8, _ = quant_tensor(weight.transpose(-1, -2), FLOAT8_E4M3FN, scale_w1)
    q_w_fp8 = q_w_fp8.transpose(-1, -2).to(weight.dtype)

    q_w_grouped = q_w_fp8.reshape(-1, group_size)
    dq_w_fp4 = quant_dequant_tensor(q_w_grouped, FLOAT4_E2M1, scale_w2)
    dq_w_fp4 = dq_w_fp4.reshape(weight.shape).to(weight.dtype)

    dq_w = (
        dq_w_fp4.transpose(-1, -2) * scale_w1.to(dq_w_fp4.device, dq_w_fp4.dtype)
    ).transpose(-1, -2)
    return dq_w.to(weight.dtype)

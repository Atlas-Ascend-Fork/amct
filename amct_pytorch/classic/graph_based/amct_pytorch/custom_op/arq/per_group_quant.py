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
"""Pure numpy implementation of weight per-group quantization.

The tensor layout contract mirrors the ONNX implementation:

* calibration input is the logical weight ``[N, K]`` (N = output channels,
  K = reduce axis);
* ``scale`` / ``offset`` have shape ``[N, S]`` with
  ``S = ceil(K / group_size)``;
* the last group may be shorter than ``group_size``; all-zero groups use
  ``scale = 1.0`` and ``offset = 0`` to avoid an invalid zero scale;
* W4 uses signed INT4 range ``[-8, 7]``, W8 uses ``[-128, 127]``;
* A8W8/A8W4 per-group is symmetric (``offset = 0``), A16W4 may be asymmetric.
"""

import numpy as np
import torch  # pylint: disable=E0401
import torch.nn.functional as F  # pylint: disable=E0401

PER_TENSOR = 'PER_TENSOR'
PER_CHANNEL = 'PER_CHANNEL'
PER_GROUP = 'PER_GROUP'
PER_GROUP_SUPPORT_NUM_BITS = (4, 8)
GROUP_SIZE_ALIGNMENT = 64
GROUP_SIZE_MIN = 64


def get_quant_strategy(wts_param):
    """Resolve the weight quantization strategy of a layer.

    ``quant_strategy`` takes precedence. When it is absent the legacy
    ``channel_wise`` flag is kept as the compatible source of truth.
    """
    strategy = (wts_param or {}).get('quant_strategy')
    if strategy is not None:
        return strategy
    return PER_CHANNEL if (wts_param or {}).get('channel_wise') else PER_TENSOR


def is_per_group(wts_param):
    return get_quant_strategy(wts_param) == PER_GROUP


def is_per_group_output_dequant(record):
    """Whether the record needs a per-group output-side AscendDequant.

    A16W4 (``weight_compress_only``) is excluded: it dequantizes the weight
    through AscendAntiQuantV2 and has no output-side dequant node.
    """
    if not record:
        return False
    return (
        record.get('quantization_strategy') == PER_GROUP
        and bool(record.get('group_size'))
        and not record.get('weight_compress_only')
    )


def is_per_group_weight_dequant(record):
    """Whether the record needs a per-group weight AscendAntiQuantV2 node."""
    if not record:
        return False
    return (
        record.get('quantization_strategy') == PER_GROUP
        and bool(record.get('group_size'))
        and bool(record.get('weight_compress_only'))
    )


def _signed_int_range(num_bits):
    if num_bits == 4:
        return -8, 7
    if num_bits == 8:
        return -128, 127
    raise ValueError('per-group only supports weight num_bits 4 or 8.')


def _check_group_args(num_bits, group_size, weights):
    if num_bits not in PER_GROUP_SUPPORT_NUM_BITS:
        raise ValueError(
            f'per-group only supports num_bits in {PER_GROUP_SUPPORT_NUM_BITS}, got {num_bits}.'
        )
    if group_size < GROUP_SIZE_MIN or group_size % GROUP_SIZE_ALIGNMENT != 0:
        raise ValueError(
            f'per-group group_size must be aligned to {GROUP_SIZE_ALIGNMENT} and not '
            f'less than {GROUP_SIZE_MIN}, got {group_size}.'
        )
    if weights.ndim != 2:
        raise ValueError(
            f'per-group weight must be 2-D [N, K], got shape {weights.shape}.'
        )


def _expand_group_factor(factor, k, group_size):
    """Broadcast ``[N, S]`` to ``[N, K]`` following floor(k / group_size)."""
    repeated = np.repeat(factor, group_size, axis=1)
    if repeated.shape[1] < k:
        # make sure the short tail group has a value
        padded = np.concatenate([repeated, factor[:, -1:]], axis=1)
        repeated = padded
    return repeated[:, :k]


def per_group_weight_calibration_np(weights, num_bits, group_size, with_offset=False):
    """Calibrate a ``[N, K]`` weight per group along K.

    Returns ``(scale, offset)`` with shape ``[N, S]`` (float32 / int32).
    """
    weights = np.asarray(weights, dtype=np.float32)
    _check_group_args(num_bits, group_size, weights)
    q_min, q_max = _signed_int_range(num_bits)
    num_channels, k = weights.shape
    num_groups = (k + group_size - 1) // group_size
    scale = np.ones((num_channels, num_groups), dtype=np.float32)
    offset = np.zeros((num_channels, num_groups), dtype=np.int32)

    for group in range(num_groups):
        k_begin = group * group_size
        k_end = min((group + 1) * group_size, k)
        segment = weights[:, k_begin:k_end]
        if with_offset:
            w_min = segment.min(axis=1)
            w_max = segment.max(axis=1)
            valid = (w_max - w_min) > 0
            scale_g = np.ones(num_channels, dtype=np.float32)
            offset_g = np.zeros(num_channels, dtype=np.int32)
            scale_g[valid] = (w_max[valid] - w_min[valid]) / float(q_max - q_min)
            offset_g[valid] = np.round(q_min - w_min[valid] / scale_g[valid]).astype(
                np.int32
            )
            scale[:, group] = scale_g
            offset[:, group] = offset_g
        else:
            absmax = np.abs(segment).max(axis=1)
            scale_g = np.ones(num_channels, dtype=np.float32)
            scale_g[absmax > 0] = absmax[absmax > 0] / float(q_max)
            scale[:, group] = scale_g

    return scale, offset


def per_group_weights_quantize_np(weights, scale, offset, num_bits, group_size):
    """Quantize ``[N, K]`` weights with per-group ``[N, S]`` factors."""
    weights = np.asarray(weights, dtype=np.float32)
    _check_group_args(num_bits, group_size, weights)
    scale = np.asarray(scale, dtype=np.float32).reshape(weights.shape[0], -1)
    offset = np.asarray(offset, dtype=np.int32).reshape(weights.shape[0], -1)
    q_min, q_max = _signed_int_range(num_bits)
    expanded_scale = _expand_group_factor(scale, weights.shape[1], group_size)
    expanded_offset = _expand_group_factor(offset, weights.shape[1], group_size)
    quantized = np.round(weights / expanded_scale) + expanded_offset
    quantized = np.clip(quantized, q_min, q_max)
    return quantized.astype(np.int8)


def per_group_weights_dequantize_np(
    quantized, scale, offset, group_size, with_scale=True, with_offset=True
):
    """Dequantize ``[N, K]`` quantized weights with per-group factors."""
    quantized = np.asarray(quantized, dtype=np.float32)
    if quantized.ndim != 2:
        raise ValueError(
            f'per-group quantized weight must be 2-D [N, K], got shape {quantized.shape}.'
        )
    scale = np.asarray(scale, dtype=np.float32).reshape(quantized.shape[0], -1)
    offset = np.asarray(offset, dtype=np.int32).reshape(quantized.shape[0], -1)
    if with_offset:
        expanded_offset = _expand_group_factor(
            offset, quantized.shape[1], group_size
        ).astype(np.float32)
        result = quantized - expanded_offset
    else:
        result = quantized
    if with_scale:
        expanded_scale = _expand_group_factor(scale, quantized.shape[1], group_size)
        result = result * expanded_scale
    return result.astype(np.float32)


def per_group_dequantize_axis(weight, scale, offset, group_size, reduce_axis):
    """Dequantize a weight tensor whose reduce axis is ``reduce_axis``.

    The other (output-channel) axis must match ``scale.shape[0]``. This keeps
    the graph-side layout (MatMul ``[K, N]``, Gemm ``transB=0`` ``[K, N]`` or
    ``transB=1`` ``[N, K]``) intact.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2:
        raise ValueError(
            f'per-group deploy weight must be 2-D, got shape {weight.shape}.'
        )
    if reduce_axis == 1:
        normalized = weight
    else:
        normalized = weight.transpose(1, 0)
    dequantized = per_group_weights_dequantize_np(normalized, scale, offset, group_size)
    if reduce_axis == 1:
        return dequantized
    return dequantized.transpose(1, 0)


def _expand_group_factor_torch(factor, k, group_size):
    """Broadcast ``[N, S]`` torch factor to ``[N, K]`` following floor(k/G)."""
    repeated = factor.repeat_interleave(group_size, dim=1)
    return repeated[:, :k]


def _as_float_tensor(weights):
    if not isinstance(weights, torch.Tensor):
        weights = torch.as_tensor(weights)
    if weights.dtype not in (torch.float32, torch.float64):
        weights = weights.to(torch.float32)
    return weights


def per_group_weight_calibration_torch(
    weights, num_bits, group_size, with_offset=False
):
    """Torch vectorized per-group calibration on ``[N, K]`` (device agnostic).

    Returns ``(scale[N, S] float32, offset[N, S] int32)``. Symmetric groups use
    ``scale = max|W| / q_max``; asymmetric uses
    ``scale = (w_max - w_min) / (q_max - q_min)`` and
    ``offset = round(q_min - w_min / scale)``; all-zero groups use
    ``scale = 1.0, offset = 0``.
    """
    _check_group_args(num_bits, group_size, weights)
    w = _as_float_tensor(weights)
    num_channels, k = w.shape
    num_groups = (k + group_size - 1) // group_size
    q_min, q_max = _signed_int_range(num_bits)

    if not with_offset:
        pad = num_groups * group_size - k
        w_pad = F.pad(w, (0, pad)) if pad > 0 else w
        grouped = w_pad.reshape(num_channels, num_groups, group_size)
        absmax = grouped.abs().amax(dim=2)
        scale = torch.where(absmax > 0, absmax / float(q_max), torch.ones_like(absmax))
        offset = torch.zeros_like(scale, dtype=torch.int32)
        return scale.to(torch.float32), offset

    scale = torch.ones((num_channels, num_groups), dtype=w.dtype, device=w.device)
    offset = torch.zeros((num_channels, num_groups), dtype=torch.int32, device=w.device)
    num_full = k // group_size
    if num_full > 0:
        grouped = w[:, : num_full * group_size].reshape(
            num_channels, num_full, group_size
        )
        w_min = grouped.amin(dim=2)
        w_max = grouped.amax(dim=2)
        valid = (w_max - w_min) > 0
        scale_full = torch.where(
            valid,
            (w_max - w_min) / float(q_max - q_min),
            torch.ones_like(w_min),
        )
        off_full = torch.round(q_min - w_min / scale_full)
        scale[:, :num_full] = scale_full
        offset[:, :num_full] = torch.where(
            valid, off_full, torch.zeros_like(off_full)
        ).to(torch.int32)
    if num_full < num_groups:
        tail = w[:, num_full * group_size :]
        w_min = tail.amin(dim=1)
        w_max = tail.amax(dim=1)
        valid = (w_max - w_min) > 0
        scale_last = torch.where(
            valid,
            (w_max - w_min) / float(q_max - q_min),
            torch.ones_like(w_min),
        )
        off_last = torch.round(q_min - w_min / scale_last)
        scale[:, num_full] = scale_last
        offset[:, num_full] = torch.where(
            valid, off_last, torch.zeros_like(off_last)
        ).to(torch.int32)
    return scale.to(torch.float32), offset


def per_group_weights_quantize_torch(weights, scale, offset, num_bits, group_size):
    """Torch vectorized per-group quantize of ``[N, K]`` weights."""
    _check_group_args(num_bits, group_size, weights)
    w = _as_float_tensor(weights)
    _, k = w.shape
    q_min, q_max = _signed_int_range(num_bits)
    scale = scale.to(dtype=w.dtype, device=w.device)
    offset = offset.to(dtype=w.dtype, device=w.device)
    expanded_scale = _expand_group_factor_torch(scale, k, group_size)
    expanded_offset = _expand_group_factor_torch(offset, k, group_size)
    quantized = torch.round(w / expanded_scale) + expanded_offset
    quantized = torch.clamp(quantized, q_min, q_max)
    return quantized.to(torch.int8)


def per_group_weights_dequantize_torch(quantized, scale, offset, group_size):
    """Torch vectorized per-group dequantize: ``(q - offset) * scale``."""
    q = _as_float_tensor(quantized)
    _, k = q.shape
    scale = scale.to(dtype=q.dtype, device=q.device)
    offset = offset.to(dtype=q.dtype, device=q.device)
    expanded_offset = _expand_group_factor_torch(offset, k, group_size)
    expanded_scale = _expand_group_factor_torch(scale, k, group_size)
    return (q - expanded_offset) * expanded_scale

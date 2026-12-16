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
"""fp16fixed ConvTranspose2d class implementation.

``Fp16FixedConvTranspose2d`` subclasses ``torch.nn.ConvTranspose2d`` and runs
the fp16fixed F16xF16 fixed point Cube Unit simulation. The numerical path is
identical to the frozen numpy reference of this engine.

A conv transpose is evaluated as a regular conv: the input is upsampled
by inserting (stride - 1) zeros between elements (``_upsample_pad``),
the kernel is spatially flipped, and the matmul reduces over
(kh, kw, in_channels) with the convt output channels as rows.

Numerical deviations from ``conv2d.py`` (kept on purpose, they
model a different hardware path): per-element exponent clamp
``[-16, 15]``; the shift==0 tie -- ``conv2d.py``
carries an odd zero-shift product up to the even neighbour, this
engine has no such branch (a zero shift folds ``tm`` in unchanged);
and the bias added to the accumulator before the first tile (not
after the last one).

**CPU/GPU exact path constraint** (applies to
``_matmul_f16f16_with_accumulator`` only, NOT the NPU fast path
``_matmul_f16f16_with_accumulator_fp32``): the int64 shift/mask
carrier must never be switched back to a floating point ``exp2``
formulation — fp32-carried ``tile_mac`` (up to 2^36) exceeds the
24-bit mantissa and the board alignment degrades.

**NPU fast path deviations** (deploy-parity tolerance): the fold runs in fp32 (``exp2 + round + clamp``,
not the int64 half-even chain), the MAC is a plain fp32 matmul,
and the bias is saturated before seeding. NOT bit-exact — CPU/GPU
keep the exact path; NPU training forwards only need
deploy-parity tolerance. CPU / GPU keep the exact path.

Naming convention of the fixed point pipeline: see ``conv2d.py``.
"""

import torch
import torch.nn.functional as F

from ....utils.vars import FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT
from .common import clamp_int32_exit
from .common import run_row_blocked
from .common import dequant_int_to_fp16
from .common import get_pow2_shift_table
from .matmul import _NPU_FAST_PATH
from .common import saturate_to_int32 as _saturate_to_int32
from .common import to_fixed_point_source
from .shift_value_search import ShiftValueSearchMixin

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def _get_pow2_table(device):
    """2**i fold table -- the shared per-device cache in common.py (the
    37-entry fold table and the 63-entry exit table live in one cache)."""
    return get_pow2_shift_table(device)


def _fold_tile_into_accumulator(accumulator, tile_mac, tile_shift, pow2_table):
    """Fold one tile's MAC result onto the accumulator: integer half-even.

    Board semantics: the tile contribution is rounded ALONE as
    ``round_half_even(tm * 2^-s)`` -- the half-even tie is decided on
    the tile quotient ``q`` alone, NOT on the running accumulator
    plus ``q`` (an integer shift/mask pair, zero rounding error,
    identical to the hardware barrel shifter) -- and only then added
    to the accumulator and saturated to INT32. Rounding the SUM
    instead ties on the accumulated parity and flips every .5-tie
    whose accumulator parity differs from the tile quotient parity
    (~1.5% of tie elements vs the board), so the two forms are NOT
    interchangeable: do not rewrite this back to
    ``round_half_even(acc + tm * 2^-s)``.

    This replaces the previous float64 ``exp2`` scaling + round path
    (which was exact in fp64 but degraded to ~-36 dB board alignment
    when the carry was switched to fp32 for NPU QAT: ``tile_mac``
    reaches 2^36, beyond fp32's 24-bit mantissa). The integer q-tie
    path works for any carry dtype.

    This formulation uses only NPU-native operations: arithmetic
    right shift (``>>``), bitwise AND (``&``), tensor gather from the
    precomputed ``pow2_table`` and element-wise multiplication.

    ``|tile_mac| < 16 * 2^16 * 2^16 = 2^36``; ``shift < 0`` scales by
    at most 2^26: ``|tm << m| < 2^62``, all safely within int64.

    Shared with the parity tests: ``test_convt_integer_parity``
    drives this exact function, so a broken table index or clamp
    guard here fails there.
    """
    # shift >= 0: rescale by 2^-s
    pos = tile_shift >= 0
    # table-index domain [0, 36] guarded HERE (the pow2 table carries
    # 37 entries): a caller that forgot its arithmetic clamp can no
    # longer index out of bounds -- the index saturates instead
    sp = tile_shift.clamp_min(0).clamp_max(36).to(torch.int64)
    # 2^s via gather from the precomputed table (not left shift)
    den = pow2_table[sp]
    # floor division via arithmetic right shift (not div/floor)
    q = tile_mac >> sp
    # remainder via mask (not subtract-multiply)
    r = tile_mac & (den - 1)
    base = accumulator + q
    # half-even rounding: frac > 0.5 -> up, frac == 0.5 -> round to
    # even. The tie is decided on the TILE quotient q alone (NOT on the
    # running accumulator + q): tying it to the accumulated value flips
    # every .5-tie whose accumulator parity differs from the tile parity.
    twice = r * 2
    up = twice > den
    half = twice == den
    odd = (q & 1) == 1
    res_pos = base + (up | (half & odd)).to(torch.int64)
    # shift < 0: integer product via multiplication (not left shift)
    m = (-tile_shift).clamp_min(0).clamp_max(36).to(torch.int64)
    res_neg = accumulator + tile_mac * pow2_table[m]
    return torch.where(pos, res_pos, res_neg).clamp(INT32_MIN, INT32_MAX)


def _matmul_f16f16_with_accumulator_fp32(
    input_matrix, weight_matrix, fixed_shift_value, initial_accumulator
):
    """NPU fast path: fp32-carry chain for the convt F16 matmul (batched)."""
    reduction_size = input_matrix.shape[-1]
    num_rows = input_matrix.shape[-2]
    if reduction_size % 16:
        pad_size = 16 - reduction_size % 16
        input_matrix = F.pad(input_matrix, (0, pad_size))
        weight_matrix = F.pad(weight_matrix, (0, pad_size))
        reduction_size = input_matrix.shape[-1]

    from .matmul import _to_fixed_point_all_tiles_v3

    num_tiles = reduction_size // 16
    af, a_max_all = _to_fixed_point_all_tiles_v3(input_matrix, num_tiles)
    bf, b_max_all = _to_fixed_point_all_tiles_v3(weight_matrix, num_tiles)
    batch_shape = input_matrix.shape[:-2]
    a_max = a_max_all.reshape(*batch_shape, num_rows, num_tiles)
    b_max = b_max_all.reshape(weight_matrix.shape[0], num_tiles)

    accumulator = initial_accumulator.to(torch.float32)

    # fast path: plain fp32 matmul MAC + fp32 fold (deploy-parity,
    # the same contract as the Linear/S8 fast-path entries)
    for tile_index in range(num_tiles):
        col_start = tile_index * 16
        col_end = col_start + 16
        mac = af[..., col_start:col_end] @ bf[:, col_start:col_end].transpose(-1, -2)
        raw_shift = (
            fixed_shift_value
            - a_max[..., tile_index].unsqueeze(-1)
            - b_max[..., tile_index]
        ).clamp(-26, 36)
        scaled = mac * torch.exp2((-raw_shift).to(torch.float32))
        accumulator = torch.clamp(
            torch.round(accumulator + scaled), INT32_MIN, INT32_MAX
        )
    # int64-domain exit clamp (see clamp_int32_exit): the int64 return
    # stays inside the int32 range, so the callers' int32 casts are
    # safe on every backend, the wrapping backends included
    return clamp_int32_exit(accumulator)


def _matmul_f16f16_with_accumulator(
    input_matrix, weight_matrix, fixed_shift_value, initial_accumulator
):
    """F16xF16 matmul accumulating onto ``initial_accumulator`` (INT32).

    The caller seeds the accumulator with the pre-scaled bias; every
    tile result is folded in with the exact integer half-even shift
    (``_fold_tile_into_accumulator``) and the accumulator is saturated
    to INT32 after each tile. NPU routes to the fp32-carry fast path.
    """
    if input_matrix.device.type == _NPU_FAST_PATH:
        return _matmul_f16f16_with_accumulator_fp32(
            input_matrix, weight_matrix, fixed_shift_value, initial_accumulator
        )
    # the exact path is row-independent, so every production caller
    # feeds it 2D row blocks (the batch-folded rows, row-blocked on
    # CPU / GPU -- see run_row_blocked); the NPU fast path above takes
    # the 3D (B, M, K) form in one vectorized call. A 3D input here
    # would silently slice along the BATCH dim below, so the shape is
    # part of this entry's contract
    assert input_matrix.dim() == 2, (
        'the exact path takes 2D row blocks, got {}D'.format(input_matrix.dim())
    )
    reduction_size = input_matrix.shape[-1]
    if reduction_size % 16:
        pad_size = 16 - reduction_size % 16
        input_matrix = F.pad(input_matrix, (0, pad_size))
        weight_matrix = F.pad(weight_matrix, (0, pad_size))
        reduction_size = input_matrix.shape[-1]

    # decode the fp16 bit patterns: sign(1) | raw exponent(5) | mantissa(10)
    input_bits = input_matrix.contiguous().view(torch.int16).to(torch.int32)
    weight_bits = weight_matrix.contiguous().view(torch.int16).to(torch.int32)
    input_sign = (input_bits >> 15) & 1
    input_exponent = (input_bits >> 10) & 0x1F
    input_mantissa = input_bits & 0x3FF
    weight_sign = (weight_bits >> 15) & 1
    weight_exponent = (weight_bits >> 10) & 0x1F
    weight_mantissa = weight_bits & 0x3FF
    input_is_normal = input_exponent > 0
    weight_is_normal = weight_exponent > 0

    # the accumulator starts from the caller's seed (the pre-added bias)
    accumulator = initial_accumulator.to(torch.int64)
    # fetched once per call: the device cannot change between tiles,
    # fetching it inside the loop only redoes the cache lookup every tile
    pow2_table = _get_pow2_table(input_matrix.device)
    # one Cube instruction processes 16 consecutive K elements of both
    # operands (K was zero padded to a multiple of 16 above)
    for tile_index in range(reduction_size // 16):
        col_start = 16 * tile_index
        col_end = 16 * tile_index + 16

        # per-tile alignment anchors: the max raw exponent in the tile
        input_tile_max_exponent = input_exponent[:, col_start:col_end].amax(-1)
        weight_tile_max_exponent = weight_exponent[:, col_start:col_end].amax(-1)
        input_fixed_point = to_fixed_point_source_with_convt_clamp(
            input_exponent[:, col_start:col_end],
            input_mantissa[:, col_start:col_end],
            input_sign[:, col_start:col_end],
            input_is_normal[:, col_start:col_end],
            input_tile_max_exponent,
        )
        weight_fixed_point = to_fixed_point_source_with_convt_clamp(
            weight_exponent[:, col_start:col_end],
            weight_mantissa[:, col_start:col_end],
            weight_sign[:, col_start:col_end],
            weight_is_normal[:, col_start:col_end],
            weight_tile_max_exponent,
        )

        # 16-element integer MAC, in units of real_value * 2**(58 - Ea - Eb)
        tile_mac = (
            input_fixed_point.unsqueeze(1) * weight_fixed_point.unsqueeze(0)
        ).sum(-1)
        # rescale onto the global accumulator grid (LSB = 2**(sv-58)):
        # tile_mac * 2**(Ea + Eb - sv); the clamp is the hardware
        # shifter range
        tile_shift = torch.clamp(
            fixed_shift_value
            - input_tile_max_exponent.unsqueeze(1)
            - weight_tile_max_exponent.unsqueeze(0),
            -26,
            36,
        )
        # exact integer rescaling, see _fold_tile_into_accumulator
        accumulator = _fold_tile_into_accumulator(
            accumulator, tile_mac, tile_shift, pow2_table
        )
    return accumulator


def _upsample_pad(
    input_tensor,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    dilation_h,
    dilation_w,
    pad_top,
    pad_bottom,
    pad_left,
    pad_right,
    output_padding_h,
    output_padding_w,
):
    """Insert (stride - 1) zeros between input rows/columns and crop pads.

    First step of the conv-transpose-as-conv equivalence: conv_transpose
    (stride s, pad p, kernel k) == conv over the input with (s - 1)
    zeros embedded between elements, using the spatially flipped kernel.
    The embedded data starts at ``top_offset`` / ``left_offset`` (derived
    from the kernel extent and the pads) so that windows sliding over
    the canvas reproduce the conv transpose padding semantics.
    Returns the strided-embedded input the conv transpose is computed from.
    """
    has_batch = input_tensor.dim() == 4
    if has_batch:
        batch_size, in_channels, in_h, in_w = input_tensor.shape
    else:
        in_channels, in_h, in_w = input_tensor.shape
    upsampled_h = (in_h - 1) * stride_h + 1
    upsampled_w = (in_w - 1) * stride_w + 1
    dilated_kernel_h = (kernel_h - 1) * dilation_h + 1
    dilated_kernel_w = (kernel_w - 1) * dilation_w + 1
    # over padding (pad larger than the dilated kernel extent - 1) breaks
    # the conv-transpose-as-conv canvas layout; the amct_onnx kernel
    # guards the same condition in CheckConstraints. Raise the
    # NotImplementedError the calibration wrapper catches, so the layer
    # falls back to the default fixed_shift_value instead of crashing
    # the calibration flow.
    if (
        pad_top > dilated_kernel_h - 1
        or pad_bottom > dilated_kernel_h - 1
        or pad_left > dilated_kernel_w - 1
        or pad_right > dilated_kernel_w - 1
    ):
        raise NotImplementedError(
            'conv transpose padding {} exceeds the dilated kernel extent '
            '- 1 ({}, {}): the conv-transpose-as-conv equivalence does '
            'not cover over padding, fixed_shift_value falls back to the '
            'regime default value.'.format(
                (pad_top, pad_bottom, pad_left, pad_right),
                dilated_kernel_h - 1,
                dilated_kernel_w - 1,
            )
        )
    # the input data is embedded at these offsets inside the padded canvas
    top_offset = dilated_kernel_h - 1 - pad_top
    bottom_offset = dilated_kernel_h - 1 - pad_bottom
    left_offset = dilated_kernel_w - 1 - pad_left
    right_offset = dilated_kernel_w - 1 - pad_right
    padded_h = upsampled_h + top_offset + bottom_offset + output_padding_h
    padded_w = upsampled_w + left_offset + right_offset + output_padding_w
    if has_batch:
        upsampled_input = torch.zeros(
            batch_size,
            in_channels,
            padded_h,
            padded_w,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
    else:
        upsampled_input = torch.zeros(
            in_channels,
            padded_h,
            padded_w,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
    if has_batch:
        upsampled_input[
            :,
            :,
            top_offset : top_offset + upsampled_h : stride_h,
            left_offset : left_offset + upsampled_w : stride_w,
        ] = input_tensor
    else:
        upsampled_input[
            :,
            top_offset : top_offset + upsampled_h : stride_h,
            left_offset : left_offset + upsampled_w : stride_w,
        ] = input_tensor
    return upsampled_input


def _im2col(upsampled_input, kernel_h, kernel_w, dilation_h, dilation_w, out_h, out_w):
    """Gather the dilated kernel taps into ``[out_h * out_w, K]`` columns.

    Unlike ``conv2d``, the K axis order is (kh, kw, cin): channels
    are not split into 16-channel blocks here; they are aligned to a
    multiple of 16 by the caller's ``F.pad`` so every 16-element tile
    still spans 16 consecutive channels at one tap.
    """
    row_indices = (
        torch.arange(kernel_h, device=upsampled_input.device) * dilation_h
    ).unsqueeze(1) + torch.arange(out_h, device=upsampled_input.device).unsqueeze(0)
    column_indices = (
        torch.arange(kernel_w, device=upsampled_input.device) * dilation_w
    ).unsqueeze(1) + torch.arange(out_w, device=upsampled_input.device).unsqueeze(0)

    # gather the dilated kernel taps; the indexing is explicit per rank
    # so the 3D (single sample) and 4D (batched) paths stay parallel
    if upsampled_input.dim() == 4:  # (B, C, H, W)
        # (B, C, kh, ho, W) -> (B, C, kh, ho, kw, wo)
        gathered = upsampled_input[:, :, row_indices, :]
        patches = gathered[:, :, :, :, column_indices]
        # (B, ho, wo, kh, kw, C): rows are output positions per batch,
        # columns iterate the kernel window in the order kh, kw, cin
        patches = patches.permute(0, 3, 5, 2, 4, 1)
        k_size = kernel_h * kernel_w * upsampled_input.shape[1]
        return patches.reshape(-1, out_h * out_w, k_size)
    # 3D: (C, kh, ho, W) -> (C, kh, ho, kw, wo)
    gathered = upsampled_input[:, row_indices]
    patches = gathered[:, :, :, column_indices]
    # (ho, wo, kh, kw, C) -> (ho*wo, K)
    patches = patches.permute(2, 4, 1, 3, 0)
    return patches.reshape(out_h * out_w, -1)


def _convt_dense_weight(
    w, in_channels, out_channels, kernel_h, kernel_w, groups, aligned_in_channels
):
    """Dense block-diagonal ConvTranspose weight over all channels.

    ONNX ConvTranspose weight is ``[C_in, C_out // groups, kh, kw]``;
    the board reduces the grouped conv transpose as ONE matmul over a
    dense (aligned C_in, C_out, kh, kw) block-diagonal matrix (zeros
    across groups, the channel axis zero padded to the 16-lane grid).

    Vectorized scatter (bit-identical with the former per-group Python
    slice loop): input channel ``ci`` (group ``g = ci // cinPg``) pairs
    with the in-group output channel ``g * coutPg + j`` -- ONE
    advanced-indexing assignment over the (in, coutPg, kh, kw) grid,
    replacing the ``for group in range(groups)`` loop that cost one
    slicing dispatch per group per training forward.
    """
    cin_pg = in_channels // groups
    cout_pg = out_channels // groups
    dense = torch.zeros(
        aligned_in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        dtype=w.dtype,
        device=w.device,
    )
    ci_idx = torch.arange(in_channels, device=w.device)
    j_idx = torch.arange(cout_pg, device=w.device)
    co = (ci_idx // cin_pg).unsqueeze(1) * cout_pg + j_idx.unsqueeze(0)
    dense[
        ci_idx.view(-1, 1, 1, 1),
        co.view(in_channels, cout_pg, 1, 1),
        torch.arange(kernel_h, device=w.device).view(1, 1, kernel_h, 1),
        torch.arange(kernel_w, device=w.device).view(1, 1, 1, kernel_w),
    ] = w
    return dense


def _convt_weight_to_matrix(weight_group):
    """Flip one group's weight and reshape into the ``[cout_g, K]`` matrix.

    The weight group ``[cin, cout_g, kh, kw]`` is spatially flipped (the
    conv-transpose-as-conv equivalence) and laid out with the convt
    output channels as rows; the K axis follows the (kh, kw, cin) order
    of ``_im2col`` so the tiles pair up.
    """
    flipped_weight = torch.flip(weight_group, [2, 3])
    return flipped_weight.permute(1, 2, 3, 0).reshape(weight_group.shape[1], -1)


def convt_f16f16_int32(
    x,
    w,
    bias,
    pads,
    strides,
    dilations,
    groups,
    output_shape,
    fixed_shift_value=42,
):
    """fp16fixed F16xF16 conv transpose2d, returns the INT32 accumulator.

    ``pads`` is (top, bottom, left, right); ``strides`` / ``dilations``
    are (h, w) pairs; ``output_shape`` is the expected NCHW output.
    """
    batch_size, in_channels, in_h, in_w = x.shape
    in_channels_w, out_channels_per_group, kernel_h, kernel_w = w.shape
    out_channels = out_channels_per_group * groups
    _, _, out_h, out_w = output_shape
    pad_top, pad_bottom, pad_left, pad_right = pads
    stride_h, stride_w = strides
    dilation_h, dilation_w = dilations

    # output_padding = the extra extent the caller asked for beyond the
    # natural conv transpose output
    output_padding_h = max(
        0,
        out_h
        - (
            (in_h - 1) * stride_h
            + (kernel_h - 1) * dilation_h
            + 1
            - pad_top
            - pad_bottom
        ),
    )
    output_padding_w = max(
        0,
        out_w
        - (
            (in_w - 1) * stride_w
            + (kernel_w - 1) * dilation_w
            + 1
            - pad_left
            - pad_right
        ),
    )

    in_channels_per_group = in_channels // groups
    aligned_in_channels_per_group = ((in_channels_per_group + 15) // 16) * 16
    # Board semantics for grouped ConvTranspose: ONE dense block-diagonal
    # matmul over all input channels (per-group accumulation differs on
    # ~1% of elements and is not board-bitwise).
    use_dense_groups = groups > 1
    if use_dense_groups:
        aligned_in_channels = ((in_channels + 15) // 16) * 16

    result = torch.zeros(
        batch_size,
        out_channels,
        out_h,
        out_w,
        dtype=torch.int32,
        device=x.device,
    )
    if bias is not None:
        # Convt semantics: the scaled bias, whose LSB is 2**(sv-58) of
        # the real value, is broadcast into the result before the tile
        # loop, unlike conv2d which applies it after the last tile.
        bias_f32 = bias.to(torch.float32)
        bias_int32 = _saturate_to_int32(
            torch.round(bias_f32 * float(1 << (58 - fixed_shift_value)))
        )
        result = result + bias_int32.view(1, out_channels, 1, 1)

    if use_dense_groups:
        # dense block-diagonal weight over all channels (ONNX ConvTranspose
        # layout: [C_in, C_out // groups, kh, kw])
        dense_weight = _convt_dense_weight(
            w,
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            groups,
            aligned_in_channels,
        )
        weight_matrix = _convt_weight_to_matrix(dense_weight)
        # vectorized over the whole batch: the 4D (B, C, H, W) input
        # goes through _upsample_pad / _im2col / the engine matmul in
        # one pass (B, M, K) x (N, K) -> (B, M, N), replacing the
        # per-sample Python loop (B sequential iterations)
        dense_input = F.pad(x, (0, 0, 0, 0, 0, aligned_in_channels - in_channels))
        upsampled_input = _upsample_pad(
            dense_input,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            output_padding_h,
            output_padding_w,
        )
        input_columns = _im2col(
            upsampled_input,
            kernel_h,
            kernel_w,
            dilation_h,
            dilation_w,
            out_h,
            out_w,
        )  # (B, M, K)
        initial_accumulator = result.permute(0, 2, 3, 1).reshape(
            batch_size, out_h * out_w, out_channels
        )
        # memory guard on the exact path (see run_row_blocked): the
        # folded rows AND the per-row initial accumulator slice
        # together; the NPU fast path keeps the single 3D call
        flat = input_columns.reshape(-1, input_columns.shape[-1])
        acc_flat = initial_accumulator.reshape(-1, initial_accumulator.shape[-1])
        if flat.device.type == _NPU_FAST_PATH:
            matmul_result = _matmul_f16f16_with_accumulator(
                input_columns,
                weight_matrix,
                fixed_shift_value,
                initial_accumulator,
            )  # (B, M, N) or int64 depending on path
        else:
            matmul_result = run_row_blocked(
                flat.shape[0],
                flat.shape[1],
                lambda s, e: _matmul_f16f16_with_accumulator(
                    flat[s:e], weight_matrix, fixed_shift_value, acc_flat[s:e]
                ),
            ).view(input_columns.shape[0], input_columns.shape[1], -1)
        result = (
            matmul_result.transpose(-1, -2)
            .reshape(batch_size, out_channels, out_h, out_w)
            .to(torch.int32)
        )
        result = torch.clamp(result, INT32_MIN, INT32_MAX)
        return result

    # groups == 1 (the dense branch above took every groups > 1 case):
    # the whole batch in ONE engine call, mirroring the dense branch --
    # the engine's per-row math is batch-independent, so the result is
    # bit-identical to the former per-sample loop without its
    # batch_size-fold engine-call overhead (the fixed decode + tile
    # dispatch cost per call dominates NPU training forwards)
    if in_channels < aligned_in_channels_per_group:
        # zero pad the channel axis of both operands up to the multiple
        # of 16 (pad pairs run from the last dim backwards)
        channel_pad = aligned_in_channels_per_group - in_channels
        x = F.pad(x, (0, 0, 0, 0, 0, channel_pad))
        w = F.pad(w, (0, 0, 0, 0, 0, 0, 0, channel_pad))
    upsampled_input = _upsample_pad(
        x,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        output_padding_h,
        output_padding_w,
    )
    input_columns = _im2col(
        upsampled_input,
        kernel_h,
        kernel_w,
        dilation_h,
        dilation_w,
        out_h,
        out_w,
    )  # (B, M, K)
    weight_matrix = _convt_weight_to_matrix(w)
    initial_accumulator = result.permute(0, 2, 3, 1).reshape(
        batch_size, out_h * out_w, out_channels
    )
    # memory guard on the exact path, the same as the dense branch
    # above (see run_row_blocked)
    flat = input_columns.reshape(-1, input_columns.shape[-1])
    acc_flat = initial_accumulator.reshape(-1, initial_accumulator.shape[-1])
    if flat.device.type == _NPU_FAST_PATH:
        matmul_result = _matmul_f16f16_with_accumulator(
            input_columns,
            weight_matrix,
            fixed_shift_value,
            initial_accumulator,
        )  # (B, M, N)
    else:
        matmul_result = run_row_blocked(
            flat.shape[0],
            flat.shape[1],
            lambda s, e: _matmul_f16f16_with_accumulator(
                flat[s:e], weight_matrix, fixed_shift_value, acc_flat[s:e]
            ),
        ).view(input_columns.shape[0], input_columns.shape[1], -1)
    result = (
        matmul_result.transpose(-1, -2)
        .reshape(batch_size, out_channels, out_h, out_w)
        .to(torch.int32)
    )
    return torch.clamp(result, INT32_MIN, INT32_MAX)


def convt_f16f16(
    x,
    w,
    bias,
    pads,
    strides,
    dilations,
    groups,
    output_shape,
    fixed_shift_value=42,
):
    """fp16fixed F16xF16 conv transpose2d, functional entry (signature kept from the reference)."""
    int32_result = convt_f16f16_int32(
        x,
        w,
        bias,
        pads,
        strides,
        dilations,
        groups,
        output_shape,
        fixed_shift_value,
    )
    # back to real value: divide by 2**(58 - sv), the accumulator grid.
    # The exit runs entirely in the int64 domain and assembles the fp16
    # bit fields: an fp32/fp64 intermediate rounds the int32 grid first
    # on the NPU (bitwise-verified) and flips accumulators beyond 2**24
    # by one fp16 ulp; the integer path is exact on every backend.
    return dequant_int_to_fp16(int32_result, fixed_shift_value - 58)


class Fp16FixedConvTranspose2d(ShiftValueSearchMixin, torch.nn.ConvTranspose2d):
    """ConvTranspose2d running the fp16fixed F16xF16 fixed point simulation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        dilation=1,
        groups=1,
        bias=True,
        fixed_shift_value=FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.fixed_shift_value = int(fixed_shift_value)
        self._sse_sum = None

    @classmethod
    def from_module(cls, module, fixed_shift_value=FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT):
        """Build from an existing ConvTranspose2d module (state dict copied)."""
        new_module = cls(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            output_padding=module.output_padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            fixed_shift_value=fixed_shift_value,
        )
        new_module.load_state_dict(module.state_dict())
        # keep the fp16fixed module on the same device as the source module
        new_module = new_module.to(module.weight.device)
        return new_module

    def _pads(self):
        padding = self.padding
        if isinstance(padding, int):
            padding = (padding, padding)
        return (padding[0], padding[0], padding[1], padding[1])

    def _output_shape(self, x):
        batch_size, _, in_h, in_w = x.shape
        out_h = (
            (in_h - 1) * self.stride[0]
            - 2 * self.padding[0]
            + self.dilation[0] * (self.kernel_size[0] - 1)
            + self.output_padding[0]
            + 1
        )
        out_w = (
            (in_w - 1) * self.stride[1]
            - 2 * self.padding[1]
            + self.dilation[1] * (self.kernel_size[1] - 1)
            + self.output_padding[1]
            + 1
        )
        return (batch_size, self.out_channels, out_h, out_w)

    def _forward_impl(self, x, fixed_shift_value):
        x = x.to(torch.float16)
        return convt_f16f16(
            x,
            self.weight.to(torch.float16),
            self.bias,
            self._pads(),
            tuple(self.stride),
            tuple(self.dilation),
            self.groups,
            self._output_shape(x),
            fixed_shift_value,
        )

    def forward(self, x):
        return self._forward_impl(x, self.fixed_shift_value)

    def _reference_output(self, x):
        return F.conv_transpose2d(
            x.to(torch.float32),
            self.weight.to(torch.float32),
            bias=self.bias.to(torch.float32) if self.bias is not None else None,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def to_fixed_point_source_with_convt_clamp(
    exponent_raw, mantissa_raw, sign_bit, is_normal, tile_max_exponent
):
    """convtranspose engine's alignment: clamp [-16, 15]."""
    return to_fixed_point_source(
        exponent_raw,
        mantissa_raw,
        sign_bit,
        is_normal,
        tile_max_exponent,
        -16,
        15,
    )

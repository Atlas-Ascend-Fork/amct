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
"""fp16fixed Conv2d class implementation.

``Fp16FixedConv2d`` subclasses ``torch.nn.Conv2d`` (attributes and parameters
are fully reused) and overrides ``__init__`` / ``forward`` so that the
operator runs the fp16fixed F16xF16 fixed point Cube Unit simulation.

**CPU/GPU exact path** (the default): the numerical path is identical
to the frozen numpy reference of this engine (integer-domain
half-even rounding, per-element exponent clamp ``[-11, 5]``, bias
added after the last tile). On NPU the engine routes to the
fast path (``_matmul_f16f16_int32_fp32``) which carries the MAC
and fold in fp32 — deploy-parity tolerance,
NOT bit-exact; CPU / GPU keep the exact path.

Shift == 0 degenerate tie (documented contract): the reference's
half-even shifter treats an ODD product at zero shift as an exact tie
and carries it up to the even neighbour (``remainder == half == 0`` with
the lsb check in its ``_rint_half_even``); the engine reproduces this
carry. Only the conv2d reference defines a shift 0 behaviour at all --
the historical numpy reference is undefined there (negative shift) and
the other engine families (matmul / convtranspose / linear / S8) round
via ``round_()`` per their own frozen references, so the families
intentionally differ here exactly as they differ in clamp bounds,
rounding carrier and bias ordering. Hardware spec confirmation of this
carry is tracked as a follow-up; the user visible impact is zero (the
accumulator LSB ``2**(sv-58)`` sits far below the fp16 ulp of the
shift 0 output scale).

Naming convention of the fixed point pipeline:

- ``exponent_raw`` / ``mantissa_raw`` / ``sign_bit``: fields decoded from
  the fp16 bit pattern;
- ``tile_max_exponent``: max raw exponent within one 16-element tile, the
  tile wide alignment anchor;
- ``aligned_exponent``: per-element exponent relative to the tile anchor,
  clamped to ``[-11, 5]``;
- ``fixed_point_source``: mantissa shifted onto the tile anchor scale,
  carrying the sign.

How one F16xF16 matmul is simulated (``_matmul_f16f16_int32``):

1. both fp16 operands are reinterpreted as bit patterns and decoded
   into sign / raw exponent / raw mantissa;
2. the K axis is split into tiles of 16; within one tile every element
   is aligned onto the tile max raw exponent and converted to a fixed
   point mantissa (see ``_to_fixed_point_source`` for the grid);
3. the 16-element integer MAC yields ``tile_mac``, which is rescaled by
   ``tile_shift = fixed_shift_value - input_tile_max_exponent -
   weight_tile_max_exponent`` onto the global accumulator grid whose
   LSB is worth ``2 ** (fixed_shift_value - 58)`` of real value;
4. the accumulator is saturated to INT32 after every tile and the bias
   (pre-scaled onto the same grid) is added after the last tile.

``fixed_shift_value`` therefore positions the global accumulator grid:
a larger value gives a finer grid (less rounding noise) but less
headroom against INT32 overflow, which is why it is searched per layer.
"""

import torch

from ....utils.vars import FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT
from .common import clamp_int32_exit
from .common import run_row_blocked
from .common import dequant_int_to_fp16
from .common import saturate_to_int32 as _saturate_to_int32
from .common import to_fixed_point_source
from .common import get_pow2_shift_table
from .matmul import _NPU_FAST_PATH
from .matmul import _split_blas_chunk_f16
from .matmul import _split_mac_chunk_for
from .matmul import _integer_tile_rescale
from .matmul import _warn_if_tf32_enabled
from .shift_value_search import ShiftValueSearchMixin

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def _matmul_f16f16_int32_fp32(input_matrix, weight_matrix, bias, fixed_shift_value=42):
    """NPU fast path: fp32-carry chain for the conv F16 matmul."""
    num_rows, reduction_size = input_matrix.shape
    num_output_channels, _ = weight_matrix.shape
    if reduction_size % 16:
        pad_size = 16 - reduction_size % 16
        input_matrix = torch.nn.functional.pad(input_matrix, (0, pad_size))
        weight_matrix = torch.nn.functional.pad(weight_matrix, (0, pad_size))
        reduction_size = input_matrix.shape[-1]

    from .matmul import _to_fixed_point_all_tiles_v3

    num_tiles = reduction_size // 16
    af, a_max_all = _to_fixed_point_all_tiles_v3(input_matrix, num_tiles)
    bf, b_max_all = _to_fixed_point_all_tiles_v3(weight_matrix, num_tiles)
    a_max = a_max_all.reshape(num_rows, num_tiles)
    b_max = b_max_all.reshape(num_output_channels, num_tiles)

    if bias is None:
        bias = torch.zeros(
            num_output_channels, dtype=torch.float16, device=input_matrix.device
        )
    # saturate in the int64 domain like the exact path: conv2d's exact
    # path and the frozen reference (_f2i32_x86) both collapse
    # out-of-range bias to INT32_MIN in either direction. The
    # comparison must NOT stay in fp32 -- INT32_MAX rounds to 2**31
    # there, so a scaled bias of exactly 2**31 slips past the check and
    # joins the accumulator as +2**31 instead of INT32_MIN
    scaled_bias = _saturate_to_int32(
        torch.round(bias.to(torch.float32) * float(2 ** (58 - fixed_shift_value))).to(
            torch.int64
        )
    ).to(torch.float32)

    # the bias joins only AFTER the last tile (the conv contract, see
    # the exact path below): seeding it into the per-tile round/clamp
    # couples the bias with the tile saturation -- a scaled bias near
    # the INT32 clamp boundary collapses to INT32_MIN before the tiles
    # and drags the layer output off the deploy-parity contract
    # (a degenerate mismatch vs the exact path at bias ~= 2**(sv-27))
    accumulator = torch.zeros(
        num_rows, num_output_channels, dtype=torch.float32, device=af.device
    )

    # fast path: plain fp32 matmul MAC + fp32 fold (deploy-parity,
    # the same contract as the Linear/S8 fast-path entries)
    for tile_index in range(num_tiles):
        col_start = tile_index * 16
        col_end = col_start + 16
        mac = af[:, col_start:col_end] @ bf[:, col_start:col_end].transpose(-1, -2)
        raw_shift = (
            fixed_shift_value
            - a_max[:, tile_index].unsqueeze(1)
            - b_max[:, tile_index].unsqueeze(0)
        ).clamp(-26, 36)
        scaled = mac * torch.exp2((-raw_shift).to(torch.float32))
        accumulator = torch.clamp(
            torch.round(accumulator + scaled), INT32_MIN, INT32_MAX
        )
    # bias post-join without a further round, mirroring the exact path
    accumulator = torch.clamp(
        accumulator + scaled_bias.unsqueeze(0), INT32_MIN, INT32_MAX
    )
    # int64-domain exit clamp (see clamp_int32_exit): correct on every
    # backend, the wrapping backends included
    return clamp_int32_exit(accumulator).to(torch.int32)


def _matmul_f16f16_int32(input_matrix, weight_matrix, bias, fixed_shift_value=42):
    """F16xF16 matmul of one im2col block, returns the INT32 accumulator.

    ``input_matrix`` is ``[rows, reduction]``, ``weight_matrix`` is
    ``[output_channels, reduction]``, both fp16; the K axis is processed
    in tiles of 16. NPU routes to the fp32-carry fast path (deploy
    parity, deploy-parity accuracy; CPU / GPU keep the bit-exact split BLAS path).
    """
    if input_matrix.device.type == _NPU_FAST_PATH:
        return _matmul_f16f16_int32_fp32(
            input_matrix, weight_matrix, bias, fixed_shift_value
        )
    num_rows, reduction_size = input_matrix.shape
    num_output_channels, _ = weight_matrix.shape
    if reduction_size % 16:
        pad_size = 16 - reduction_size % 16
        input_matrix = torch.nn.functional.pad(input_matrix, (0, pad_size))
        weight_matrix = torch.nn.functional.pad(weight_matrix, (0, pad_size))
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

    # pre-scale the bias onto the accumulator grid (LSB = 2**(sv-58) of
    # real value); this op adds it after the last tile
    scaled_bias = torch.round(
        bias.to(torch.float32) * float(2 ** (58 - fixed_shift_value))
    ).to(torch.int64)
    bias_int32 = _saturate_to_int32(scaled_bias)

    # the accumulator lives in int64: an exact integer carry on every
    # backend (the previous float64 accumulator silently degraded to
    # fp32 inside the NPU fp64 matmul and flipped accumulator LSBs)
    accumulator = torch.zeros(
        (num_rows, num_output_channels),
        dtype=torch.int64,
        device=input_matrix.device,
    )

    # vectorized: compute all tile fixed points and max exponents at once
    # (replaces the per-tile _to_fixed_point_source calls in the loop)
    num_tiles = reduction_size // 16

    # input side: reshape K -> (tiles, 16), compute per-tile amax, align all
    input_exp_tiles = input_exponent.reshape(num_rows, num_tiles, 16)
    input_tile_max_all = input_exp_tiles.amax(-1).to(torch.int64)  # (rows, T)

    input_exp_base_all = (
        torch.where(input_exponent > 0, 4, 5)
        .to(torch.int64)
        .reshape(num_rows, num_tiles, 16)
    )
    input_man_all = torch.where(
        input_is_normal,
        input_mantissa.to(torch.int64) + 1024,
        input_mantissa.to(torch.int64),
    ).reshape(num_rows, num_tiles, 16)
    input_sign_all = (
        torch.where(input_sign == 1, -1, 1)
        .to(torch.int64)
        .reshape(num_rows, num_tiles, 16)
    )

    input_delta = input_tile_max_all.unsqueeze(-1) - input_exp_tiles.to(torch.int64)
    # the per-element exponent clamp of the conv engine is [-11, 5]
    # (the frozen reference contract, see _to_fixed_point_source and
    # the numpy reference) -- NOT the [-16, 15] of the matmul / convt
    # engines; the alignment of elements whose tile exponent delta
    # exceeds 15 collapses onto -11
    input_aligned_exp = (input_exp_base_all - input_delta).clamp(-11, 5)
    input_fixed = torch.where(
        input_aligned_exp >= 0,
        input_man_all << input_aligned_exp.clamp_min(0),
        input_man_all >> (-input_aligned_exp).clamp_min(0),
    )
    # int64 fixed point carry: exact on every backend (the previous
    # float64 carry silently degraded to fp32 inside the NPU fp64 matmul)
    input_all_fp = (input_fixed * input_sign_all).reshape(num_rows, -1)  # (rows, K)

    # weight side: same vectorized alignment
    weight_exp_tiles = weight_exponent.reshape(num_output_channels, num_tiles, 16)
    weight_tile_max_all = weight_exp_tiles.amax(-1).to(torch.int64)  # (N, T)

    weight_exp_base_all = (
        torch.where(weight_exponent > 0, 4, 5)
        .to(torch.int64)
        .reshape(num_output_channels, num_tiles, 16)
    )
    weight_man_all = torch.where(
        weight_is_normal,
        weight_mantissa.to(torch.int64) + 1024,
        weight_mantissa.to(torch.int64),
    ).reshape(num_output_channels, num_tiles, 16)
    weight_sign_all = (
        torch.where(weight_sign == 1, -1, 1)
        .to(torch.int64)
        .reshape(num_output_channels, num_tiles, 16)
    )

    weight_delta = weight_tile_max_all.unsqueeze(-1) - weight_exp_tiles.to(torch.int64)
    weight_aligned_exp = (weight_exp_base_all - weight_delta).clamp(-11, 5)
    weight_fixed = torch.where(
        weight_aligned_exp >= 0,
        weight_man_all << weight_aligned_exp.clamp_min(0),
        weight_man_all >> (-weight_aligned_exp).clamp_min(0),
    )
    weight_all_fp = (weight_fixed * weight_sign_all).reshape(
        num_output_channels, -1
    )  # (N, K) int64

    # board semantics: chunked exact tile MACs (the fp32 split BLAS of
    # _split_blas_chunk_f16: the 9-bit segment products stay inside the
    # fp32 exact integer domain, so one code path is bitwise exact on
    # CPU / GPU / NPU -- the previous fp64 BLAS silently degraded to
    # fp32 on the NPU) + the integer half-even fold of each tile
    # (_integer_tile_rescale: round_half_even(mac * 2**-(clamp(sv - Ea -
    # Eb, -26, 36))), the tie decided on the tile quotient -- the
    # previous fp64 factor multiply + round is the same half-even of the
    # exact power-of-two scaled tile). Every tile keeps its round +
    # INT32 saturation (the sequential contract with the numpy
    # reference).
    _warn_if_tf32_enabled()
    pow2_table = get_pow2_shift_table(input_matrix.device)
    input_exp_min = input_tile_max_all.amin(dim=0)  # (T,)
    input_exp_max = input_tile_max_all.amax(dim=0)
    weight_exp_min = weight_tile_max_all.amin(dim=0)  # (T,)
    weight_exp_max = weight_tile_max_all.amax(dim=0)
    # zero-shift tiles (cheap necessary pre-filter from the per-tile
    # exponent envelopes): the frozen reference rounds ODD products UP
    # to the even neighbour at shift == 0 (an exact tie of its half-even
    # shifter, see the frozen numpy reference's _rint_half_even), while
    # the integer rescale leaves an odd integer unchanged at shift == 0
    # (no tie occurs on an integer) -- those tiles pay the explicit +1
    # correction below
    maybe_zero_tile = (input_exp_min + weight_exp_min <= fixed_shift_value) & (
        input_exp_max + weight_exp_max >= fixed_shift_value
    )
    # one probe per call (a single host sync): the per-tile probe below
    # cost a device sync per tile on the NPU. When
    # the envelope proves no tile can hit the zero shift, the correction
    # machinery is skipped entirely; when it can, every candidate tile
    # pays the cheap tensor-side mask (no per-tile host sync, no
    # unique / isin round trips).
    zero_shift_possible = bool(maybe_zero_tile.any())
    input_fixed_tiled = input_all_fp.reshape(num_rows, num_tiles, 16)
    weight_fixed_tiled = weight_all_fp.reshape(num_output_channels, num_tiles, 16)
    # adaptive chunk (see _split_mac_chunk_for): the fold processes
    # tiles sequentially, so the chunk size only bounds the transient
    # (C, rows, N) intermediates -- the result is bit-identical for any
    # chunk; conv's own docstring names the large-spatial case (M ~ 5e4)
    # as the memory-pressure scenario, so the conv exact path takes the
    # same budgeted chunk as the matmul entries
    conv_chunk = _split_mac_chunk_for(num_rows, num_output_channels)
    for chunk_start in range(0, num_tiles, conv_chunk):
        chunk_end = min(chunk_start + conv_chunk, num_tiles)
        tile_macs = _split_blas_chunk_f16(
            input_fixed_tiled[:, chunk_start:chunk_end, :],
            weight_fixed_tiled[:, chunk_start:chunk_end, :],
        )  # (C, rows, N) int64
        for offset in range(chunk_end - chunk_start):
            tile_index = chunk_start + offset
            tile_int = tile_macs.select(0, offset)  # (rows, N)
            raw_shift = (
                fixed_shift_value
                - input_tile_max_all[:, tile_index].unsqueeze(1)
                - weight_tile_max_all[:, tile_index].unsqueeze(0)
            )
            if zero_shift_possible:
                # at a zero shift the integer rescale is the identity
                # (q = mac, inc = 0), so the frozen reference's odd
                # carry is a plain +1 on the odd positions of the
                # (rows, N) zero-shift mask. The tile envelope gates the
                # mask tensor-side (no per-tile host sync); tiles that
                # cannot hit the zero shift fold an all-false mask
                zero_mask = (raw_shift == 0) & maybe_zero_tile[tile_index]
                odd = (tile_int & 1) == 1
                tile_int = tile_int + (zero_mask & odd).to(torch.int64)
            tile_shift = raw_shift.clamp(-26, 36).to(torch.int64)
            accumulator = torch.clamp(
                _integer_tile_rescale(tile_int, tile_shift, accumulator, pow2_table),
                INT32_MIN,
                INT32_MAX,
            )
    # the bias joins only after the last tile (unlike convt / matmul)
    accumulator = torch.clamp(
        accumulator + bias_int32.unsqueeze(0), INT32_MIN, INT32_MAX
    )
    return accumulator


def _matmul_f16f16_fp16(input_matrix, weight_matrix, bias, fixed_shift_value=42):
    """F16xF16 matmul returning the dequantized fp16 output.

    Dequantization divides by ``2 ** (58 - fixed_shift_value)``, the
    reciprocal of the accumulator grid LSB.
    """
    int32_accumulator = _matmul_f16f16_int32(
        input_matrix, weight_matrix, bias, fixed_shift_value
    )
    return dequant_int_to_fp16(int32_accumulator, fixed_shift_value - 58)


def _ceil_divide(dividend, divisor):
    return (dividend + divisor - 1) // divisor


def _conv_im2col(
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
    out_h,
    out_w,
    num_channel_blocks,
    channel_block_size=16,
):
    """Expand one group's input into the im2col matrix ``[out_h*out_w, K]``.

    The K axis is laid out as (channel_block, kh, kw, 16 channels), so
    every 16-element Cube tile covers the 16 channels of one block at a
    single kernel tap. The channel axis is zero padded up to a multiple
    of 16 so that no tile is partially populated.
    """
    has_batch = input_tensor.dim() == 4
    if has_batch:
        batch_size, in_channels, in_h, in_w = input_tensor.shape
    else:
        in_channels, in_h, in_w = input_tensor.shape
    aligned_channels = num_channel_blocks * channel_block_size
    if has_batch:
        padded_input = torch.zeros(
            batch_size,
            aligned_channels,
            in_h + pad_top + pad_bottom,
            in_w + pad_left + pad_right,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        padded_input[
            :, :in_channels, pad_top : pad_top + in_h, pad_left : pad_left + in_w
        ] = input_tensor
    else:
        padded_input = torch.zeros(
            aligned_channels,
            in_h + pad_top + pad_bottom,
            in_w + pad_left + pad_right,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        padded_input[
            :in_channels, pad_top : pad_top + in_h, pad_left : pad_left + in_w
        ] = input_tensor
    # [block, 16, H', W'] -> [block, H', W', 16]: channels innermost
    if has_batch:
        padded_input = padded_input.reshape(
            batch_size,
            num_channel_blocks,
            channel_block_size,
            padded_input.shape[2],
            padded_input.shape[3],
        ).permute(0, 1, 3, 4, 2)
    else:
        padded_input = padded_input.reshape(
            num_channel_blocks,
            channel_block_size,
            padded_input.shape[1],
            padded_input.shape[2],
        ).permute(0, 2, 3, 1)

    row_indices = (
        torch.arange(kernel_h, device=input_tensor.device) * dilation_h
    ).unsqueeze(1) + torch.arange(out_h, device=input_tensor.device).unsqueeze(
        0
    ) * stride_h
    column_indices = (
        torch.arange(kernel_w, device=input_tensor.device) * dilation_w
    ).unsqueeze(1) + torch.arange(out_w, device=input_tensor.device).unsqueeze(
        0
    ) * stride_w

    # gather the dilated kernel taps
    if has_batch:
        # (B, block, kh, out_h, kw, out_w, 16)
        gathered = padded_input[:, :, row_indices, :]
        patches = gathered[:, :, :, :, column_indices, :]
        # (B, out_h, out_w, block, kh, kw, 16)
        patches = patches.permute(0, 3, 5, 1, 2, 4, 6)
        return patches.reshape(batch_size, out_h * out_w, -1)
    # 3D: (block, kh, out_h, kw, out_w, 16)
    gathered_rows = padded_input[:, row_indices]
    patches = gathered_rows[:, :, :, column_indices]
    # [out_h, out_w, block, kh, kw, 16]: rows are output positions,
    # columns run (channel_block, kh, kw, 16 channels)
    patches = patches.permute(2, 4, 0, 1, 3, 5)
    return patches.reshape(out_h * out_w, -1)


def _conv_weight_to_matrix(
    weight,
    in_channels,
    kernel_h,
    kernel_w,
    num_channel_blocks,
    channel_block_size=16,
):
    """Reshape one group's weight into the ``[out_c, K]`` matrix.

    The K axis follows the same (channel_block, kh, kw, 16 channels)
    order as ``_conv_im2col`` so that input tiles and weight tiles pair
    up element-wise.
    """
    out_channels = weight.shape[0]
    padded_weight = torch.zeros(
        out_channels,
        num_channel_blocks * channel_block_size,
        kernel_h,
        kernel_w,
        dtype=weight.dtype,
        device=weight.device,
    )
    padded_weight[:, :in_channels] = weight
    # [out_c, block, 16, kh, kw] -> [out_c, block, kh, kw, 16]
    padded_weight = padded_weight.reshape(
        out_channels, num_channel_blocks, channel_block_size, kernel_h, kernel_w
    ).permute(0, 1, 3, 4, 2)
    return padded_weight.reshape(out_channels, -1)


def _conv_weight_to_dense_matrix(
    weight,
    in_channels,
    kernel_h,
    kernel_w,
    groups,
    num_channel_blocks,
    channel_block_size=16,
):
    """Dense block-diagonal weight matrix for grouped conv (board layout).

    The board reduces grouped conv as ONE matmul over all input channels
    with a block-diagonal weight matrix (zeros across groups), using the
    per-tap 16-lane K layout (K order (block, kh, kw, 16 lanes)). Per-
    group matmuls differ on ~1-2% of elements and are not board-bitwise.

    Vectorized scatter (bit-identical with the former per-group Python
    slice loop): output channel ``co`` (group ``g = co // coutPg``)
    pairs with the in-group input channel ``ci = g * cinPg + j`` at
    K position ``(ci // 16 block, kh, kw, ci % 16 lane)`` -- ONE
    advanced-indexing assignment over the (out, cinPg, kh, kw) grid.
    The training forward rebuilds this matrix every step (the ARQ
    weight changes) in one assignment instead of a per-group slicing
    loop.
    """
    out_channels = weight.shape[0]
    in_channels_per_group = in_channels // groups
    out_channels_per_group = out_channels // groups
    dense = torch.zeros(
        out_channels,
        num_channel_blocks,
        kernel_h,
        kernel_w,
        channel_block_size,
        dtype=weight.dtype,
        device=weight.device,
    )
    out_idx = torch.arange(out_channels, device=weight.device)
    j_idx = torch.arange(in_channels_per_group, device=weight.device)
    group_of_out = (out_idx // out_channels_per_group).unsqueeze(1)
    in_channel = group_of_out * in_channels_per_group + j_idx.unsqueeze(0)
    blk = in_channel // channel_block_size
    lane = in_channel % channel_block_size
    dense[
        out_idx.view(-1, 1, 1, 1),
        blk.view(out_channels, in_channels_per_group, 1, 1),
        torch.arange(kernel_h, device=weight.device).view(1, 1, kernel_h, 1),
        torch.arange(kernel_w, device=weight.device).view(1, 1, 1, kernel_w),
        lane.view(out_channels, in_channels_per_group, 1, 1),
    ] = weight
    return dense.reshape(out_channels, -1)


def conv_f16f16(
    x,
    w,
    bias,
    pads,
    strides,
    dilations,
    groups,
    fixed_shift_value=42,
):
    """fp16fixed F16xF16 conv2d, functional entry (signature kept from the reference).

    ``pads`` is (top, bottom, left, right); ``strides`` / ``dilations``
    are (h, w) pairs; the output layout matches
    ``torch.nn.functional.conv2d``.
    """
    batch_size, in_channels, in_h, in_w = x.shape
    out_channels, _, kernel_h, kernel_w = w.shape
    pad_top, pad_bottom, pad_left, pad_right = pads
    stride_h, stride_w = strides
    dilation_h, dilation_w = dilations

    dilated_kernel_h = (kernel_h - 1) * dilation_h + 1
    dilated_kernel_w = (kernel_w - 1) * dilation_w + 1
    out_h = (in_h + pad_top + pad_bottom - dilated_kernel_h) // stride_h + 1
    out_w = (in_w + pad_left + pad_right - dilated_kernel_w) // stride_w + 1

    in_channels_per_group = in_channels // groups
    # Board tile packing rule (board-verified):
    #   groups == 1 and in_channels_per_group <= 4: contiguous packing
    #       (one group's taps share the 16-lane tiles, block = cin)
    #   otherwise: per-tap 16-lane padded tiles
    #   grouped conv: ONE dense block-diagonal matmul over all channels
    use_dense_groups = groups > 1
    if use_dense_groups:
        channel_block_size = 16
        num_channel_blocks = _ceil_divide(in_channels, channel_block_size)
    else:
        channel_block_size = in_channels_per_group if in_channels_per_group <= 4 else 16
        num_channel_blocks = _ceil_divide(in_channels_per_group, channel_block_size)

    if bias is None:
        bias = torch.zeros(out_channels, dtype=torch.float16, device=x.device)
    bias_f32 = bias.to(torch.float32)

    if use_dense_groups:
        weight_matrix = _conv_weight_to_dense_matrix(
            w,
            in_channels,
            kernel_h,
            kernel_w,
            groups,
            num_channel_blocks,
            channel_block_size,
        )
        # batch-vectorized (mirrors the groups == 1 branch below): the
        # whole batch goes through _conv_im2col in one call and the
        # batch dim is folded into the matmul rows -- the engine's
        # decode / fold / bias math is row-independent, so the result
        # is bit-identical to the former per-sample loop, without its
        # batch_size-fold engine-call overhead (each call carries a
        # fixed decode + tile-loop dispatch cost that dominates small
        # depthwise matmuls on the NPU)
        input_columns = _conv_im2col(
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
            out_h,
            out_w,
            num_channel_blocks,
            channel_block_size,
        )  # (B, M, K) -> fold the batch into the matmul rows
        flat = input_columns.reshape(-1, input_columns.shape[-1])
        # memory guard on the exact path: the folded rows scale the
        # decode buffers linearly in B * M, row-block them (bit-exact,
        # see run_row_blocked); the NPU fast path keeps
        # the single call (its footprint is row-linear and lighter)
        if flat.device.type == _NPU_FAST_PATH:
            matmul_result = _matmul_f16f16_fp16(
                flat, weight_matrix, bias_f32, fixed_shift_value
            )
        else:
            matmul_result = run_row_blocked(
                flat.shape[0],
                flat.shape[1],
                lambda s, e: _matmul_f16f16_fp16(
                    flat[s:e], weight_matrix, bias_f32, fixed_shift_value
                ),
            )
        matmul_result = matmul_result.view(
            batch_size, out_h * out_w, out_channels
        ).transpose(-1, -2)
        return matmul_result.reshape(batch_size, out_channels, out_h, out_w)
    # groups == 1 (the dense branch above took every groups > 1 case):
    # the whole batch in ONE engine call -- the batch dim folds into the
    # matmul rows and the engine math is row-independent, so the result
    # is bit-identical to the former per-sample loop without its
    # batch_size-fold engine-call overhead (the fixed decode + tile
    # dispatch cost per call dominates NPU training forwards)
    input_columns = _conv_im2col(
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
        out_h,
        out_w,
        num_channel_blocks,
        channel_block_size,
    )  # (B, M, K)
    weight_matrix = _conv_weight_to_matrix(
        w,
        in_channels_per_group,
        kernel_h,
        kernel_w,
        num_channel_blocks,
        channel_block_size,
    )
    flat = input_columns.reshape(-1, input_columns.shape[-1])
    # memory guard on the exact path, the same as the dense branch
    # above (see run_row_blocked)
    if flat.device.type == _NPU_FAST_PATH:
        matmul_result = _matmul_f16f16_fp16(
            flat, weight_matrix, bias_f32, fixed_shift_value
        )
    else:
        matmul_result = run_row_blocked(
            flat.shape[0],
            flat.shape[1],
            lambda s, e: _matmul_f16f16_fp16(
                flat[s:e], weight_matrix, bias_f32, fixed_shift_value
            ),
        )
    matmul_result = matmul_result.view(
        batch_size, out_h * out_w, out_channels
    ).transpose(-1, -2)
    return matmul_result.reshape(batch_size, out_channels, out_h, out_w)


class Fp16FixedConv2d(ShiftValueSearchMixin, torch.nn.Conv2d):
    """Conv2d running the fp16fixed F16xF16 fixed point simulation.

    All Conv2d attributes (weight / bias / stride / padding / dilation /
    groups) are inherited from ``torch.nn.Conv2d``.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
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
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.fixed_shift_value = int(fixed_shift_value)
        self._sse_sum = None

    @classmethod
    def from_module(cls, module, fixed_shift_value=FIXED_SHIFT_VALUE_FP16_FP16_DEFAULT):
        """Build from an existing Conv2d module (state dict copied)."""
        new_module = cls(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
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

    def _forward_impl(self, x, fixed_shift_value):
        x = x.to(torch.float16)
        return conv_f16f16(
            x,
            self.weight.to(torch.float16),
            self.bias,
            self._pads(),
            tuple(self.stride),
            tuple(self.dilation),
            self.groups,
            fixed_shift_value,
        )

    def forward(self, x):
        return self._forward_impl(x, self.fixed_shift_value)

    def _reference_output(self, x):
        return torch.nn.functional.conv2d(
            x.to(torch.float32),
            self.weight.to(torch.float32),
            bias=self.bias.to(torch.float32) if self.bias is not None else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def to_fixed_point_source_with_conv_clamp(
    exponent_raw, mantissa_raw, sign_bit, is_normal, tile_max_exponent
):
    """conv2d engine's alignment: clamp [-11, 5]."""
    return to_fixed_point_source(
        exponent_raw,
        mantissa_raw,
        sign_bit,
        is_normal,
        tile_max_exponent,
        -11,
        5,
    )

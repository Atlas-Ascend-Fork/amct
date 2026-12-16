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
"""fp16fixed matmul PyTorch reference implementation.

PyTorch port of the frozen numpy matmul reference
(bit-exact equivalent):

- ``f16_matmul_f16``      <- numpy ``F16_matmul_F16``
- ``f16_matmul_s8``       <- numpy ``F16_matmul_S8_v2``
- ``int32_dequant_to_fp16``     <- numpy ``int32_dequant_to_fp16``
- ``int32_dequant_to_fp16_s8``  <- numpy ``int32_dequant_to_fp16_s8``

Simulates the hardware F16xF16 / F16xS8 Cube Unit computation: the K axis is
split into tiles of 16, within one tile the fp16 operands are aligned onto
the max exponent of the tile and converted to fixed point mantissas, the
integer MAC result is right-shifted back onto the global fixed point scale
``2 ** (58 - fixed_shift_value)`` (F16xF16) or left as the S8 accumulator
domain (F16xS8), and the INT32 accumulator is rounded / saturated after
every tile.

Kept consistent with the numpy reference on purpose (hardware bug
workaround comments included):
- the signed fixed points and the accumulator are carried in int64 (an
  exact integer carry on every backend; the MAC goes through the fp32
  split BLAS whose segment products stay inside the fp32 exact integer
  domain, so CPU / GPU / NPU share one bitwise-exact code path);
- the per-element exponent difference is clamped to ``[-16, 15]``;
- the tile shift is clamped to ``[-26, 36]`` (F16xF16 only);
- the bias is added before the first tile (not after the last one).
"""

import torch

from .common import clamp_int32_exit
from .common import dequant_int_to_fp16
from .common import get_pow2_shift_table

K_BLOCK_SIZE = 16
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def _integer_tile_rescale(tile_mac, tile_shift, accumulator, pow2_table):
    """round_half_even(tile_mac * 2^-tile_shift) folded into the accumulator.

    Board semantics: each tile is rounded FIRST and then added, with the
    half-even parity taken on the tile quotient ``q`` alone (NOT on the
    running accumulator + q). Tying the tie-break to the accumulated
    value flips every .5-tie whose accumulator parity differs from the
    tile quotient parity, which is the residual ~1.5% element mismatch
    this form removes.

    ``pow2_table`` (``common.get_pow2_shift_table(device)``) is passed
    in by the caller: the rescale runs once per tile inside the fold
    loops, so the per-device cache lookup belongs outside the loop.
    """
    shift = tile_shift.to(torch.int64)
    pos = shift >= 0
    # table-index domain [0, 36] guarded HERE (the pow2 table carries
    # 37 entries): a caller that forgot its arithmetic clamp can no
    # longer index out of bounds -- the index saturates instead
    sp = shift.clamp_min(0).clamp_max(36)
    table = pow2_table
    den = table[sp]
    q = tile_mac >> sp
    r = tile_mac & (den - 1)
    twice = r * 2
    up = twice > den
    half = twice == den
    inc = (up | (half & ((q & 1) == 1))).to(torch.int64)
    res_pos = accumulator + q + inc
    m = (-shift).clamp_min(0).clamp_max(36)
    res_neg = accumulator + tile_mac * table[m]
    return torch.where(pos, res_pos, res_neg)


_SPLIT_MAC_CHUNK = 16
# per-chunk transient budget (bytes) of the tile-batched fast-path fold: one
# (..., Tc, R, N) fp32 chunk per matmul batch (see
# _fp32_carry_matmul_s8)
_TILE_BATCH_BYTES_BUDGET = 128 * 1024 * 1024
# per-chunk intermediate footprint budget (bytes): one chunk of C tiles
# materializes ~9 fp32 partials plus int64 recombine intermediates of
# shape (..., C, M, N) -- roughly 72 bytes per element, which reaches
# multiple GB on large spatial convs (M ~ 5e4, N ~ 128) at C = 16 and
# risks a training OOM on GPU
_SPLIT_MAC_CHUNK_BYTES_BUDGET = 256 * 1024 * 1024


def _split_mac_chunk_for(num_rows, num_out_channels, batch_numel=1):
    """Adaptive tile chunk size capped by the intermediate budget.

    The fold loop processes tiles one at a time in tile order, so the
    accumulator result is bit-identical for any chunk size -- only the
    transient peak changes.
    """
    per_tile_elements = max(1, batch_numel * num_rows * num_out_channels)
    chunk = _SPLIT_MAC_CHUNK_BYTES_BUDGET // (72 * per_tile_elements)
    return max(1, min(_SPLIT_MAC_CHUNK, int(chunk)))


def _warn_if_tf32_enabled():
    """The split BLAS MACs below are exact only in full fp32.

    TF32 (10-bit mantissa) breaks the <=2**24 integer-exactness contract;
    torch keeps it off by default, so only warn loudly when the user has
    enabled it globally. Only ``torch.backends.cuda.matmul.allow_tf32``
    is checked: every engine entry (conv / conv-transpose included)
    drives its MAC through the BLAS matmul after the im2col / weight
    reshape, never through cuDNN convolution, so
    ``torch.backends.cudnn.allow_tf32`` is irrelevant to this path.

    No NPU HF32 equivalent: the exact split-BLAS paths never run on NPU
    (every entry routes to the deploy-parity fast path there, the
    ``_NPU_FAST_PATH`` unconditional constant), so the bit-exactness
    premise this warning guards has no NPU consumer.
    ``torch.npu.matmul.allow_hf32`` defaults to off, and flipping it
    only shifts the fast path's (already approximate) deployment
    parity envelope -- a fidelity knob, not a correctness break.
    """
    if torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32:
        import warnings

        warnings.warn(
            "torch.backends.cuda.matmul.allow_tf32 is enabled: the fp16fixed "
            "split-BLAS engines lose their bit-exactness (TF32 keeps a "
            "10-bit mantissa). Disable it for bit-parity results."
        )


def _batched_tile_matmul(x, y):
    """Batched per-tile matmul: x (..., M, C, 16) and y (..., N, C, 16)
    -> (..., C, M, N). The tile axis becomes part of the matmul batch
    dims, so one matmul call covers the whole chunk."""
    return torch.matmul(x.moveaxis(-2, -3), y.moveaxis(-2, -3).transpose(-1, -2))


def _split3_fixed(fixed_int64):
    """Three-way 9-bit split of the aligned fixed points: f = h*2**18 +
    m*2**9 + l (two's complement; |f| <= 2**26 keeps |h| <= 2**8, m and l
    in [0, 2**9)). Segment products are <= 2**20 and their 16-element dot
    sums <= 2**24 -- inside the fp32 exact integer domain, so the fp32
    matmul is bitwise exact on every backend."""
    return (
        (fixed_int64 >> 18).to(torch.float32),
        ((fixed_int64 >> 9) & 0x1FF).to(torch.float32),
        (fixed_int64 & 0x1FF).to(torch.float32),
    )


def _split_blas_chunk_f16(input_fixed, weight_fixed):
    """Exact per-tile MACs of one tile chunk, F16xF16: 9 fp32 matmuls +
    int64 recombine. input_fixed: (..., M, C, 16) int64, weight_fixed:
    (..., N, C, 16) int64 -> (..., C, M, N) int64."""
    ah, am, al = _split3_fixed(input_fixed)
    bh, bm, bl = _split3_fixed(weight_fixed)
    hh = _batched_tile_matmul(ah, bh)
    hm = _batched_tile_matmul(ah, bm)
    hl = _batched_tile_matmul(ah, bl)
    mh = _batched_tile_matmul(am, bh)
    mm = _batched_tile_matmul(am, bm)
    ml = _batched_tile_matmul(am, bl)
    lh = _batched_tile_matmul(al, bh)
    lm = _batched_tile_matmul(al, bm)
    ll = _batched_tile_matmul(al, bl)
    # int64 recombine: every fp32 partial is an exact integer <= 2**24
    # (pairwise fp32 sums stay <= 2**21), the weighted int64 sums are exact
    return (
        hh.to(torch.int64) * (1 << 36)
        + (hm + mh).to(torch.int64) * (1 << 27)
        + (hl + lh + mm).to(torch.int64) * (1 << 18)
        + (ml + lm).to(torch.int64) * (1 << 9)
        + ll.to(torch.int64)
    )


def _split_blas_chunk_s8(input_fixed, weight_int64):
    """Exact per-tile MACs of one tile chunk, F16xS8: the fp16 fixed
    points split 2-way at 2**13 (|f| <= 2**26 -> |hi| <= 2**13, lo < 2**13)
    and the int8 weight fits fp32 as-is; segment products <= 2**20 and
    16-element sums <= 2**24 -- fp32 exact. 2 fp32 matmuls + int64 lift."""
    hi = (input_fixed >> 13).to(torch.float32)
    lo = (input_fixed & 0x1FFF).to(torch.float32)
    w = weight_int64.to(torch.float32)
    return _batched_tile_matmul(hi, w).to(torch.int64) * (
        1 << 13
    ) + _batched_tile_matmul(lo, w).to(torch.int64)


def _split_fp16_bits(tensor):
    """Reinterpret a fp16 tensor as (sign, exponent_raw, mantissa_raw)."""
    # fp16 layout: sign(1) | raw exponent(5, bias 15) | raw mantissa(10)
    bits = tensor.contiguous().view(torch.int16).to(torch.int32)
    sign = (bits >> 15) & 1
    exponent_raw = (bits >> 10) & 0x1F
    mantissa_raw = bits & 0x3FF
    return sign, exponent_raw, mantissa_raw


def _align_and_broadcast(input_tensor, weight):
    """Broadcast batch dims, pad the K axis to a multiple of K_BLOCK_SIZE."""
    if input_tensor.shape[-1] != weight.shape[-1]:
        raise RuntimeError(
            'K dim mismatch: input.K={} vs weight.K={}'.format(
                input_tensor.shape[-1], weight.shape[-1]
            )
        )
    input_batch = tuple(input_tensor.shape[:-2])
    weight_batch = tuple(weight.shape[:-2])
    broadcast_batch = torch.broadcast_shapes(input_batch, weight_batch)
    if input_batch != broadcast_batch:
        input_tensor = input_tensor.expand(
            broadcast_batch + tuple(input_tensor.shape[-2:])
        )
    if weight_batch != broadcast_batch:
        weight = weight.expand(broadcast_batch + tuple(weight.shape[-2:]))

    if input_tensor.shape[-1] % K_BLOCK_SIZE != 0:
        pad_size = K_BLOCK_SIZE - input_tensor.shape[-1] % K_BLOCK_SIZE
        # F.pad pairs run from the last dim backwards, the reverse of np.pad
        pad = [0, pad_size] + [0, 0] * (len(broadcast_batch) + 1)
        input_tensor = torch.nn.functional.pad(input_tensor, pad)
        weight = torch.nn.functional.pad(weight, pad)
    return input_tensor, weight, broadcast_batch


def _bias_to_int64(bias, num_out_channels, bias_scale_pow, device=None):
    """fp16 round-trip, scale and round the bias into the int32 domain.

    The fp16 -> fp32 round-trip is kept from the numpy reference (the
    bias passes through fp16 precision before it is scaled). ``device``
    places the None-bias zeros; it defaults to the bias device and must
    be the input device when the bias is None.
    """
    if bias is not None:
        bias_roundtrip = bias.to(torch.float16).to(torch.float32)
        bias_int64 = torch.round(bias_roundtrip * float(bias_scale_pow)).to(torch.int64)
    else:
        if device is None:
            device = bias.device if bias is not None else torch.device('cpu')
        bias_int64 = torch.zeros(num_out_channels, dtype=torch.int64, device=device)
    return bias_int64


def _init_accumulator(bias_int64, broadcast_batch, num_rows, num_out_channels):
    """Init the INT32-domain accumulator with the (already scaled) bias.

    ``bias_int64`` is either a per-output bias of shape
    ``(num_out_channels,)`` shared by every batch, or a batch bias of shape
    ``(batch..., num_out_channels)`` broadcastable against the matmul batch
    dims. The accumulator is int64 end to end: an exact integer carry on
    every backend (the previous float64 accumulator silently degraded to
    fp32 inside the NPU fp64 matmul and flipped accumulator LSBs).
    """
    if bias_int64.dim() == 1:
        bias_view = bias_int64.reshape([1] * len(broadcast_batch) + [num_out_channels])
    else:
        bias_view = bias_int64.broadcast_to(
            broadcast_batch + (num_out_channels,)
        ).unsqueeze(-2)
    return (
        torch.zeros(
            broadcast_batch + (num_rows, num_out_channels),
            dtype=torch.int64,
            device=bias_int64.device,
        )
        + bias_view
    )


# device.type that routes to the fp32-carry fast path.
_NPU_FAST_PATH = 'npu'


def _fp32_carry_matmul_f16(input_tensor, weight, bias, fixed_shift_value=42):
    """NPU fast path: fp32-carry chain for F16xF16.

    This path keeps the decode exact (int64)
    but carries the MAC and fold in fp32 with a single round per tile --
    an error profile within the engine's own quantization noise (board
    output deploy-parity accuracy). Not bit-exact: CPU/GPU keep the exact
    path (one code base, one bit-parity test surface); NPU training
    forwards only need deploy-parity tolerance.
    """
    input_tensor, weight, broadcast_batch = _align_and_broadcast(input_tensor, weight)
    num_rows = input_tensor.shape[-2]
    num_out_channels = weight.shape[-2]
    reduction_size = input_tensor.shape[-1]
    num_tiles = reduction_size // K_BLOCK_SIZE

    bias_int64 = _bias_to_int64(
        bias,
        num_out_channels,
        1 << (58 - fixed_shift_value),
        device=input_tensor.device,
    )
    accumulator = _init_accumulator(
        bias_int64, broadcast_batch, num_rows, num_out_channels
    ).to(torch.float32)

    input_all_fixed, input_tile_max_exp = _to_fixed_point_all_tiles_v3(
        input_tensor, num_tiles
    )
    weight_all_fixed, weight_tile_max_exp = _to_fixed_point_all_tiles_v3(
        weight, num_tiles
    )
    # fast path: fp32 BLAS MAC + fp32 fold (same contract as the S8
    # fast path -- the MAC is a plain fp32 matmul, the fold is a
    # fp32 power-of-two rescale + half-even round).
    af = input_all_fixed  # already fp32 from _to_fixed_point_all_tiles_v3
    bf = weight_all_fixed  # already fp32
    a_max = input_tile_max_exp.reshape(*broadcast_batch, num_rows, num_tiles)
    b_max = weight_tile_max_exp.reshape(*broadcast_batch, num_out_channels, num_tiles)

    _warn_if_tf32_enabled()

    for tile_index in range(num_tiles):
        col_start = tile_index * K_BLOCK_SIZE
        col_end = col_start + K_BLOCK_SIZE
        mac = af[..., col_start:col_end] @ bf[..., col_start:col_end].transpose(-1, -2)
        shift = (
            fixed_shift_value
            - a_max[..., tile_index].unsqueeze(-1)
            - b_max[..., tile_index].unsqueeze(-2)
        ).clamp(-26, 36)
        scaled = mac * torch.exp2((-shift).to(torch.float32))
        accumulator = torch.clamp(
            torch.round(accumulator + scaled), INT32_MIN, INT32_MAX
        )
    # int64-domain exit clamp (see clamp_int32_exit): correct on every
    # backend, the wrapping backends included
    return clamp_int32_exit(accumulator).to(torch.int32)


def _fp32_carry_matmul_s8(
    input_tensor, weight, bias, fixed_shift_value=13, antiquant_scale=None
):
    """NPU fast path: fp32-carry chain for F16xS8.

    Tile-batched MAC: the per-tile matmuls run as ONE batched matmul over
    a chunk of tiles (the tile axis becomes a matmul batch dim) and the
    exp2 rescale is likewise chunked (the former per-tile Python loop
    launched ~6 kernels per tile). The FOLD keeps the original
    per-tile recurrence exactly (round of the running accumulator, int32
    clamp after every tile -- the saturation-set parity with the exact
    path is a pinned contract): only the matmul / rescale launches
    batch, the sequential chain consumes the precomputed chunk slices.
    Each tile's dot product is computed by the same (R, 16) x (16, N)
    GEMM slice, so the values are those of the former per-tile matmuls.
    """
    input_tensor, weight, broadcast_batch = _align_and_broadcast(input_tensor, weight)
    num_rows = input_tensor.shape[-2]
    num_out_channels = weight.shape[-2]
    reduction_size = input_tensor.shape[-1]
    num_tiles = reduction_size // K_BLOCK_SIZE

    weight_int32 = weight.to(torch.int32)

    if antiquant_scale is not None and bias is not None:
        bias_roundtrip = bias.to(torch.float16).to(torch.float32)
        antiquant_scale_tensor = torch.as_tensor(
            antiquant_scale, dtype=torch.float32, device=bias.device
        )
        bias_int64 = torch.round(bias_roundtrip / antiquant_scale_tensor).to(
            torch.int64
        )
    elif bias is not None:
        bias_int64 = torch.round(bias.to(torch.float64)).to(torch.int64)
    else:
        bias_int64 = torch.zeros(
            num_out_channels, dtype=torch.int64, device=input_tensor.device
        )
    accumulator = _init_accumulator(
        bias_int64, broadcast_batch, num_rows, num_out_channels
    ).to(torch.float32)

    all_fixed_point, all_tile_max_exp = _to_fixed_point_all_tiles_v3(
        input_tensor, num_tiles
    )
    af = all_fixed_point  # already fp32, (..., R, K)
    wf = weight_int32.to(torch.float32)  # (..., N, K)
    all_tile_shift = fixed_shift_value - all_tile_max_exp  # (..., R, T)

    # tile views: (..., R, K) -> (..., T, R, 16); (..., N, K) -> (..., T, 16, N)
    af_t = af.view(*broadcast_batch, num_rows, num_tiles, K_BLOCK_SIZE).transpose(
        -3, -2
    )
    wf_t = (
        wf.view(*broadcast_batch, num_out_channels, num_tiles, K_BLOCK_SIZE)
        .transpose(-3, -2)
        .transpose(-1, -2)
    )
    # per (tile, row) shifts -> (..., T, R, 1)
    shift_t = (
        all_tile_shift.clamp(-26, 36).transpose(-1, -2).to(torch.float32)
    ).unsqueeze(-1)

    # chunk the tile axis: the (..., Tc, R, N) fp32 chunk is the
    # transient -- the budget divides by the FULL element count
    # including the broadcast batch dim (the same accounting as
    # _split_mac_chunk_for's batch_numel: conv2d_s8 / convt_s8 call
    # this entry with (B, M, K) activations, so a chunk actually holds
    # B * Tc * R * N elements)
    batch_numel = 1
    for dim in broadcast_batch:
        batch_numel *= dim
    chunk_tiles = max(
        1,
        _TILE_BATCH_BYTES_BUDGET
        // (4 * max(1, batch_numel) * max(1, num_rows) * max(1, num_out_channels)),
    )
    for tile_start in range(0, num_tiles, chunk_tiles):
        tile_end = min(tile_start + chunk_tiles, num_tiles)
        # ONE batched matmul covers the whole chunk of tiles (the tile
        # axis is a matmul batch dim; each (R, 16) x (16, N) slice is
        # the very dot the former per-tile matmul computed)
        mac = torch.matmul(
            af_t[..., tile_start:tile_end, :, :],
            wf_t[..., tile_start:tile_end, :, :],
        )
        scaled = mac * torch.exp2(-shift_t[..., tile_start:tile_end, :, :])
        # the FOLD keeps the original per-tile recurrence untouched
        # (round of the running accumulator + int32 clamp after every
        # tile -- the saturation-set parity with the exact path is a
        # pinned contract, see test_v2_positive_saturation_no_wraparound):
        # only the matmul launches batch, the sequential chain runs on
        # the precomputed chunk slices
        for offset in range(tile_end - tile_start):
            accumulator = torch.clamp(
                torch.round(accumulator + scaled[..., offset, :, :]),
                INT32_MIN,
                INT32_MAX,
            )
    # int64-domain exit clamp (see clamp_int32_exit)
    return clamp_int32_exit(accumulator).to(torch.int32)


def f16_matmul_f16(input_tensor, weight, bias, fixed_shift_value=42):
    """F16xF16 batched matmul, ``[..., M, K] x [..., N, K] -> [..., M, N]``.

    ``input_tensor`` / ``weight`` are fp16 tensors, returns the INT32
    accumulator.

    """
    if input_tensor.device.type == _NPU_FAST_PATH:
        return _fp32_carry_matmul_f16(input_tensor, weight, bias, fixed_shift_value)

    input_tensor, weight, broadcast_batch = _align_and_broadcast(input_tensor, weight)

    num_rows = input_tensor.shape[-2]
    num_out_channels = weight.shape[-2]
    reduction_size = input_tensor.shape[-1]
    num_tiles = reduction_size // K_BLOCK_SIZE

    input_sign, input_exponent_raw, input_mantissa_raw = _split_fp16_bits(input_tensor)
    weight_sign, weight_exponent_raw, weight_mantissa_raw = _split_fp16_bits(weight)
    input_is_normal = input_exponent_raw > 0
    weight_is_normal = weight_exponent_raw > 0

    # the bias is pre-scaled onto the accumulator grid and seeds the
    # accumulator before the first tile (numpy reference semantics);
    # the None-bias zeros follow the input device
    bias_int64 = _bias_to_int64(
        bias,
        num_out_channels,
        1 << (58 - fixed_shift_value),
        device=input_tensor.device,
    )
    accumulator = _init_accumulator(
        bias_int64, broadcast_batch, num_rows, num_out_channels
    )

    # vectorized: align all tiles of both operands at once
    input_all_fixed, input_tile_max_exp = _to_fixed_point_all_tiles(
        input_exponent_raw,
        input_mantissa_raw,
        input_is_normal,
        input_sign,
        num_tiles,
    )
    weight_all_fixed, weight_tile_max_exp = _to_fixed_point_all_tiles(
        weight_exponent_raw,
        weight_mantissa_raw,
        weight_is_normal,
        weight_sign,
        num_tiles,
    )

    # board semantics: chunked exact tile MACs + the integer half-even
    # fold (see _integer_tile_rescale). The MAC runs through the fp32
    # split BLAS (_split_blas_chunk_f16): the segment products stay
    # inside the fp32 exact integer domain, so one code path is bitwise
    # exact on CPU / GPU / NPU (the previous fp64 BLAS silently degraded
    # to fp32 on the NPU). Every tile is rounded FIRST (half-even, the
    # tie decided on the tile quotient alone), then folded into the
    # accumulator and saturated to INT32 after every tile.
    _warn_if_tf32_enabled()
    pow2_table = get_pow2_shift_table(input_tensor.device)
    input_fixed = input_all_fixed.reshape(
        *broadcast_batch, num_rows, num_tiles, K_BLOCK_SIZE
    )
    weight_fixed = weight_all_fixed.reshape(
        *broadcast_batch, num_out_channels, num_tiles, K_BLOCK_SIZE
    )
    batch_numel = 1
    for dim in broadcast_batch:
        batch_numel *= dim
    chunk_size = _split_mac_chunk_for(num_rows, num_out_channels, batch_numel)
    for chunk_start in range(0, num_tiles, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_tiles)
        tile_macs = _split_blas_chunk_f16(
            input_fixed[..., chunk_start:chunk_end, :],
            weight_fixed[..., chunk_start:chunk_end, :],
        )  # (..., C, M, N) int64
        for offset in range(chunk_end - chunk_start):
            tile_index = chunk_start + offset
            # raw shift of this tile: sv - Ea - Eb, clamped to [-26, 36]
            raw_shift = (
                fixed_shift_value
                - input_tile_max_exp[..., tile_index].unsqueeze(-1)
                - weight_tile_max_exp[..., tile_index].unsqueeze(-2)
            )
            tile_shift = raw_shift.clamp(-26, 36).to(torch.int64)
            accumulator = torch.clamp(
                _integer_tile_rescale(
                    tile_macs.select(-3, offset), tile_shift, accumulator, pow2_table
                ),
                INT32_MIN,
                INT32_MAX,
            )
    return accumulator.to(torch.int32)


def _to_fixed_point_all_tiles(
    exponent_raw_all, mantissa_raw_all, is_normal_all, sign_all, num_tiles
):
    """Align ALL tiles of the fp16 tensor at once (vectorized, int32 core).

    Inputs are the raw int32 bit fields of ``_split_fp16_bits`` plus the
    normal flag; the implicit-leading-1 restore (mantissa + 1024) and
    the alignment exponent base (normal 4 / subnormal 5) fold into the
    integer pipeline. Everything stays int32 until the final
    signed-fixed-point int64 carry: mantissa <= 2047 and |aligned| <= 16
    keep the shifted fixed point below 2**31, so the int32 core is exact
    and the int64 sign lift is a pure widening.

    Returns ``(all_fixed_point, all_tile_max_exp)`` where
    ``all_fixed_point`` is ``[..., M, K]`` int64 and
    ``all_tile_max_exp`` is ``[..., M, num_tiles]`` int32.
    """
    orig_shape = is_normal_all.shape  # (..., M, K)
    tiles_shape = (*orig_shape[:-1], num_tiles, K_BLOCK_SIZE)

    # reshape K -> (tiles, 16) for vectorized per-tile amax
    exp_tiles = exponent_raw_all.reshape(tiles_shape)
    tile_max_exp = exp_tiles.amax(dim=-1)  # (..., M, T) int32

    # Align all elements onto their tile max exponent: each element ends
    # up as its base minus the delta, with base 4 for normal numbers and
    # 5 for subnormal numbers (the implicit leading 1 of normals costs one
    # exponent bit).
    is_normal_tiles = is_normal_all.reshape(tiles_shape)
    exponent_delta = tile_max_exp.unsqueeze(-1) - exp_tiles  # int32
    is_normal_i32 = is_normal_tiles.to(torch.int32)
    aligned_exp = (5 - is_normal_i32 - exponent_delta).clamp(-16, 15)

    # restore the implicit leading 1 of normals, then shift onto the
    # tile grid (int32-exact: man <= 2047, |aligned| <= 16)
    mantissa_tiles = mantissa_raw_all.reshape(tiles_shape)
    man_adjusted = torch.where(is_normal_tiles, mantissa_tiles + 1024, mantissa_tiles)
    left_amt = aligned_exp.clamp_min(0)
    right_amt = (-aligned_exp).clamp_min(0)
    fixed = torch.where(
        aligned_exp >= 0, man_adjusted << left_amt, man_adjusted >> right_amt
    )

    # the signed fixed point value is carried in int64: an exact integer
    # carry on every backend. The previous float64 carry silently
    # degraded to fp32 inside the NPU fp64 matmul (verified bitwise
    # against a deliberate fp32 carry), which flipped ~1-4 accumulator
    # LSBs; the MAC itself now goes through the fp32 split BLAS below,
    # which is exact for these integer magnitudes
    sign_tiles = sign_all.reshape(tiles_shape)
    signed_fixed = torch.where(sign_tiles == 1, -fixed, fixed).to(torch.int64)
    return signed_fixed.reshape(*orig_shape[:-1], -1), tile_max_exp


def _to_fixed_point_all_tiles_v3(x, num_tiles):
    """Algebraic fast decode: fixed = trunc(value * 2**(29 - tile_max)).

    The bit-level chain computes ``man_adjusted * 2**clamp(...)`` which in
    the value domain equals ``value * 2**(29 - tile_max)`` truncated toward
    zero (the ``>>`` magnitude floor the chain applies before the sign
    restore). The fp32 product is exact -- an 11-bit significand times a
    power of two -- so ``trunc`` reproduces the integer fixed point
    including the right-shift truncation of small-magnitude tile members
    (the board's mantissa quantization), with the sign handled by trunc
    itself (trunc(-x) == -trunc(x) matches the shift-then-negate order).

    Bitwise equivalence with the bit chain (verified over randn / small
    values / extreme exponent spread / subnormal inputs: 100% identical
    fixed points and tile max exponents). The right-shift truncation of
    small-magnitude tile members (the board's mantissa quantization),
    subnormal handling, and sign order (shift-then-negate vs trunc on
    the signed value) all round-trip exactly.

    ~7 elementwise passes vs the bit chain's ~17 (the decode segment is
    71% of the naive profile).
    """
    bits = x.contiguous().view(torch.int16).to(torch.int32)
    exp = (bits >> 10) & 0x1F
    tiles_shape = (*x.shape[:-1], num_tiles, K_BLOCK_SIZE)
    tile_max = exp.reshape(tiles_shape).amax(-1)
    scale = torch.exp2((29 - tile_max).to(torch.float32))
    scaled = x.to(torch.float32).reshape(tiles_shape) * scale.unsqueeze(-1)
    fixed = torch.trunc(scaled)
    return fixed.reshape(x.shape), tile_max


def f16_matmul_s8(
    input_tensor, weight, bias, fixed_shift_value=13, antiquant_scale=None
):
    """F16xS8 batched matmul, ``[..., M, K] x [..., N, K] -> [..., M, N]``.

    ``input_tensor`` is fp16, ``weight`` is int8, returns the INT32
    accumulator, which lives on the ``2 ** (29 - fixed_shift_value)`` fixed
    point scale, i.e. one accumulator LSB corresponds to
    ``weight_scale * 2 ** (fixed_shift_value - 29)`` of real value.

    ``antiquant_scale`` is that accumulator-LSB real value: the raw fp32
    bias is internally scaled by ``1 / antiquant_scale`` into the int32
    domain and ``int32_dequant_to_fp16_s8`` multiplies the accumulator by
    it. Equivalently, ``bias`` may already be scaled to the accumulator
    domain by the caller (``round(fp16(bias) -> fp32 / antiquant_scale)``)
    with ``antiquant_scale=None``.

    """
    if input_tensor.device.type == _NPU_FAST_PATH:
        return _fp32_carry_matmul_s8(
            input_tensor, weight, bias, fixed_shift_value, antiquant_scale
        )

    input_tensor, weight, broadcast_batch = _align_and_broadcast(input_tensor, weight)

    num_rows = input_tensor.shape[-2]
    num_out_channels = weight.shape[-2]
    reduction_size = input_tensor.shape[-1]
    num_tiles = reduction_size // K_BLOCK_SIZE

    input_sign, input_exponent_raw, input_mantissa_raw = _split_fp16_bits(input_tensor)
    input_is_normal = input_exponent_raw > 0
    weight_int32 = weight.to(torch.int32)

    if antiquant_scale is not None and bias is not None:
        bias_roundtrip = bias.to(torch.float16).to(torch.float32)
        antiquant_scale_tensor = torch.as_tensor(
            antiquant_scale, dtype=torch.float32, device=bias.device
        )
        bias_int64 = torch.round(bias_roundtrip / antiquant_scale_tensor).to(
            torch.int64
        )
    elif bias is not None:
        bias_int64 = torch.round(bias.to(torch.float64)).to(torch.int64)
    else:
        # the numpy reference crashes on None here; zeros keeps the same
        # behaviour as the F16xF16 entry
        bias_int64 = torch.zeros(
            num_out_channels,
            dtype=torch.int64,
            device=bias.device if bias is not None else input_tensor.device,
        )
    accumulator = _init_accumulator(
        bias_int64, broadcast_batch, num_rows, num_out_channels
    )

    # vectorized: align all tiles at once (replaces the per-tile
    # per-tile to_fixed_point calls)
    all_fixed_point, all_tile_max_exp = _to_fixed_point_all_tiles(
        input_exponent_raw,
        input_mantissa_raw,
        input_is_normal,
        input_sign,
        num_tiles,
    )

    # the int8 weight joins no exponent search: the shift only removes
    # the input tile scale (see the docstring). all_tile_shift: (..., M, T)
    all_tile_shift = fixed_shift_value - all_tile_max_exp

    # board semantics: chunked exact tile MACs (the fp32 split BLAS of
    # _split_blas_chunk_s8: the int8 weight fits fp32 as-is and the fp16
    # fixed points split 2-way at 2**13, so the products stay inside the
    # fp32 exact integer domain -- one bitwise-exact code path on CPU /
    # GPU / NPU) + the integer half-even fold of each tile (rounding the
    # sum instead flips ~1.5% of .5-tie elements).
    _warn_if_tf32_enabled()
    pow2_table = get_pow2_shift_table(input_tensor.device)
    input_fixed = all_fixed_point.reshape(
        *broadcast_batch, num_rows, num_tiles, K_BLOCK_SIZE
    )
    weight_fixed = weight_int32.to(torch.int64).reshape(
        *broadcast_batch, num_out_channels, num_tiles, K_BLOCK_SIZE
    )
    batch_numel = 1
    for dim in broadcast_batch:
        batch_numel *= dim
    chunk_size = _split_mac_chunk_for(num_rows, num_out_channels, batch_numel)
    for chunk_start in range(0, num_tiles, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_tiles)
        tile_macs = _split_blas_chunk_s8(
            input_fixed[..., chunk_start:chunk_end, :],
            weight_fixed[..., chunk_start:chunk_end, :],
        )  # (..., C, M, N) int64
        for offset in range(chunk_end - chunk_start):
            tile_index = chunk_start + offset
            tile_shift = (
                all_tile_shift[..., tile_index].clamp(-26, 36).to(torch.int64)
            ).unsqueeze(-1)
            accumulator = torch.clamp(
                _integer_tile_rescale(
                    tile_macs.select(-3, offset), tile_shift, accumulator, pow2_table
                ),
                INT32_MIN,
                INT32_MAX,
            )
    return accumulator.to(torch.int32)


def _truncate_scale_significand_11bit(scale_tensor):
    """Quantize the dequant scale to an 11-bit significand (fp32 exponent kept).

    The 1952 FixPipe keeps only an 11-bit significand of the dequant scale
    (board-verified with controlled probes: clearing the low 13 mantissa
    bits of the fp32 scale reproduces the hardware bit-exactly, while a
    12/16-bit scale does not). Implemented as an int32 mask so it stays
    NPU-native (zero fp64 / zero int64).
    """
    return (scale_tensor.view(torch.int32) & ~0x1FFF).view(torch.float32)


def int32_dequant_to_fp16(accumulator, fixed_shift_value=42):
    """INT32 accumulator -> fp16, F16xF16 domain (÷ 2 ** (58 - sv)).

    The exit runs entirely in the int64 domain and assembles the fp16
    bit fields (``dequant_int_to_fp16``): an fp32/fp64 intermediate
    rounds the int32 grid first on the NPU (bitwise-verified) and flips
    accumulators beyond 2**24 by one fp16 ulp; the integer path is exact
    on every backend.
    """
    return dequant_int_to_fp16(accumulator, fixed_shift_value - 58)


def _dequant_s8_fp32_fast(int32_accumulator, antiquant_scale):
    """NPU fast path: fp32-domain dequant of the S8 accumulator.

    The int64-domain bit-assembly exit is bit-exact with the frozen
    reference, but its per-element int64 chain is the fast path's
    dispatch cost
    training forward (measured ~31 ns per output element, ~85% of a
    conv layer's engine time -- int64 elementwise throughput on the
    NPU is the bottleneck, not the MAC). The fast-path route is already a
    deploy-parity approximation (fp32-carry MAC, deploy-parity accuracy), so its
    exit may round in fp32: the 11-bit significand truncation of the
    scale is kept (board requirement, a cheap per-channel op), the
    accumulator converts to fp32 (relative error ~2**-24, the same
    order as the carry noise itself) and one multiply + one fp16 cast
    replace the int64 chain. CPU / GPU keep the bit-exact exit (the
    parity tests and the fp16_fp16 fixed shift value search pin it).
    """
    scale_tensor = torch.as_tensor(
        antiquant_scale, dtype=torch.float32, device=int32_accumulator.device
    )
    scale_tensor = _truncate_scale_significand_11bit(scale_tensor.reshape(-1)).reshape(
        scale_tensor.shape
    )
    if scale_tensor.dim() == 1 and scale_tensor.numel() == int32_accumulator.shape[-1]:
        scale_tensor = scale_tensor.reshape(
            *([1] * (int32_accumulator.dim() - 1)), int32_accumulator.shape[-1]
        )
    return (int32_accumulator.to(torch.float32) * scale_tensor).to(torch.float16)


def int32_dequant_to_fp16_s8(int32_accumulator, antiquant_scale):
    """INT32 accumulator -> fp16, F16xS8 domain (× antiquant_scale).

    The scale carries only an 11-bit significand on the hardware, so it is
    truncated before the multiply (board-bitwise requirement). The dequant
    runs entirely in the int64 domain: the truncated fp32 scale lifts to
    ``mant11 * 2**e`` exactly (the truncation cleared the low 13 mantissa
    bits), so ``acc * scale`` is the exact integer ``acc * mant11`` scaled
    by ``2**e`` -- the previous fp64 product silently ran at fp32
    precision on the NPU and flipped large accumulators by one fp16 ulp.
    The fp16 result is assembled from its bit fields
    (``dequant_int_to_fp16``). On the NPU fast path the exit takes the
    fp32-domain fast path (``_dequant_s8_fp32_fast``): the fp16_int8 sv
    search is disabled (the regime pins the fixed shift value at 13, the probe never runs)
    and the fp16_fp16 search uses the F16 exit, so no argmin
    determinism rides on this function; CPU / GPU keep the bit-exact
    chain.
    """
    if int32_accumulator.device.type == _NPU_FAST_PATH:
        return _dequant_s8_fp32_fast(int32_accumulator, antiquant_scale)
    scale_tensor = torch.as_tensor(
        antiquant_scale, dtype=torch.float32, device=int32_accumulator.device
    )
    scale_tensor = _truncate_scale_significand_11bit(scale_tensor.reshape(-1)).reshape(
        scale_tensor.shape
    )
    if scale_tensor.dim() == 1 and scale_tensor.numel() == int32_accumulator.shape[-1]:
        scale_tensor = scale_tensor.reshape(1, -1)
    bits = scale_tensor.view(torch.int32)
    m23 = bits & 0x7FFFFF
    biased = (bits >> 23) & 0xFF
    is_normal = biased > 0
    mant11 = torch.where(is_normal, (m23 >> 13) + 1024, m23 >> 13).to(torch.int64)
    # normals: scale = mant11 * 2**(biased - 137); a subnormal fp32 scale
    # (practically unreachable: ascale ~ 1e-3) lifts as mant11 * 2**-136
    exp_s = torch.where(is_normal, biased - 137, -136).to(torch.int64)
    acc64 = int32_accumulator.to(torch.int64)
    # a negative scale flips the accumulator sign (matches the previous
    # fp64 multiply); scale == 0 collapses to a signed zero
    acc64 = torch.where(bits < 0, -acc64, acc64)
    return dequant_int_to_fp16(acc64 * mant11, exp_s)


def _validate_ascale_finite(antiquant_scale, where):
    """One-shot INF / NaN guard at the ascale production / entry site.

    ``biased == 255`` (INF or NaN) flows through the dequant normal
    branch as mant11 = 1024 / exp_s = 118 and produces garbage values.
    Practically unreachable (ascale is a calibrated positive finite
    value ~1e-3 to 1e-5), but an upstream bug (div-by-zero,
    uninitialized buffer) should fail here fast instead of silently
    producing a dirty model. This runs ONCE at the ascale entry --
    NOT inside the per-element dequant hot path. Returns the fp32
    tensor so the caller reuses it (no double conversion); the INF /
    NaN check is ONE fused reduction (``logical_or(...).any()``),
    saving one device-to-host sync on the finite (common) path over
    the ``or``-of-two-``.any()`` form.
    """
    scale = torch.as_tensor(antiquant_scale, dtype=torch.float32)
    if bool(torch.logical_or(torch.isinf(scale), torch.isnan(scale)).any()):
        raise ValueError(
            'antiquant_scale contains INF or NaN ({}); the int32 '
            'dequant would produce garbage values'.format(where)
        )
    return scale


def _normalize_ascale(antiquant_scale, out_channels):
    """Broadcast a scalar antiquant scale to one entry per output channel.

    This is the SINGLE entry point every production ascale flows
    through (module construction from ``from_module``, and every
    functional engine -- conv2d_s8, convtranspose2d_s8,
    fake_quant, and linear_s8 -- routes its weight_scale through
    ``_normalize_ascale`` on every forward) -- the INF / NaN guard
    lives here so all dequant sites are covered at the
    production call frequency (once per layer per forward, NOT inside
    the per-element dequant hot path). Raises ValueError (unlike
    ``torch._assert``, this survives ``python -O`` and does not
    silently degrade to a dirty model).
    """
    ascale = _validate_ascale_finite(antiquant_scale, 'ascale normalization').reshape(
        -1
    )
    if ascale.shape[0] == 1:
        ascale = ascale.repeat(out_channels)
    if ascale.shape[0] != out_channels:
        raise ValueError(
            'antiquant_scale size {} does not match the output channel count {}'.format(
                ascale.shape[0], out_channels
            )
        )
    return ascale


def _s8_bias_to_int32(bias, antiquant_scale):
    """Scale an fp16 bias into the S8 accumulator domain.

    The bias passes through fp16 precision (numpy reference semantics),
    is divided by the accumulator-LSB real value and rounded; a zero
    scale (dead output channel) is treated as one so the division never
    blows up -- the defensive guard of the reference implementation, kept by the
    conv / conv transpose / linear operator paths (the engine's own bias
    branch in ``f16_matmul_s8`` stays faithful to the unguarded numpy
    reference).
    """
    if bias is None:
        return None
    bias_f32 = bias.to(torch.float16).to(torch.float32)
    ascale = antiquant_scale.to(torch.float32)
    ascale = torch.where(ascale == 0, torch.ones_like(ascale), ascale)
    return torch.round(bias_f32 / ascale).to(torch.int64)


def _check_int8_weight(int8_weight, reference_weight):
    """Validate the deployed int8 weight against the module weight."""
    if int8_weight.dtype != torch.int8:
        raise ValueError(
            'the int8 weight must be an int8 tensor, got dtype {}'.format(
                int8_weight.dtype
            )
        )
    if int8_weight.shape != reference_weight.shape:
        raise ValueError(
            'the int8 weight shape {} does not match the module weight shape {}'.format(
                tuple(int8_weight.shape), tuple(reference_weight.shape)
            )
        )

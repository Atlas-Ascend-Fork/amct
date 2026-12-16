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
"""Shared fp16 fixed point primitives for the fp16fixed engine family.

Each engine carries its own frozen reference contract (clamp bounds,
rounding carrier, bias ordering), but the low-level primitives -- the
INT32 saturation and the per-element tile alignment -- are structurally
identical apart from the alignment clamp range. They live here once,
parameterized by the engine's contract, so the "hardware alignment
range" has a single code-level definition point (PR review: the
duplicate drift surface bit us once already with the ``_rint_half_even``
/ ``rint_process`` shift == 0 divergence).
"""

import torch

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1

_POW2_INT64_CACHE = {}


def _pow2_int64_table(device, size):
    """2**i table (i in [0, size)) gathered instead of int64 left shifts
    (int64 ``<<`` is not NPU-native; gather + mul are). The single
    per-device cache serves every consumer (the 37-entry fold table of
    the engines and the 63-entry exit table)."""
    key = (str(device), size)
    table = _POW2_INT64_CACHE.get(key)
    if table is None:
        table = torch.tensor(
            [2**i for i in range(size)], dtype=torch.int64, device=device
        )
        _POW2_INT64_CACHE[key] = table
    return table


def _pow2_int64_table_63(device):
    """2**i table (i in [0, 62]) -- 2**63 overflows int64."""
    return _pow2_int64_table(device, 63)


def get_pow2_shift_table(device):
    """2**i table (i in [0, 36]) for the tile fold (the shift clamps)."""
    return _pow2_int64_table(device, 37)


def _int_half_even_rshift(mag, sh):
    """round_half_even(mag / 2**sh) for mag >= 0, sh >= 0 (int64, sh may
    be a tensor). int64-native only: >>, &, *, + -- no <<, no division.
    sh >= 63 rounds to zero: mag <= 2**62 keeps the fraction below 0.5
    (at sh = 62, mag in (2**62, 2**63) half-evens to 1, not 0 -- the
    too_deep guard above only covers sh >= 63)."""
    too_deep = sh >= 63
    sh_safe = sh.clamp_min(0).clamp_max(62)
    den = _pow2_int64_table_63(mag.device)[sh_safe]
    q = mag >> sh_safe
    r = mag & (den - 1)
    inc = ((r * 2 + (q & 1)) > den).to(torch.int64)
    return torch.where(too_deep, torch.zeros_like(q), q + inc)


def _int_bitlen(mag):
    """Bit length of mag >= 0 int64: 6-step binary leading-zero count."""
    bl = torch.zeros_like(mag)
    rem = mag
    for step in (32, 16, 8, 4, 2, 1):
        big = (rem >> step) > 0
        bl = torch.where(big, bl + step, bl)
        rem = torch.where(big, rem >> step, rem)
    return bl + rem  # rem in {0, 1}


def dequant_int_to_fp16(acc, exp2):
    """fp16 single-round of ``acc * 2**exp2`` in the pure int64 domain.

    The board exit quantizes the int32 accumulator (times an exact power
    of two for the F16xF16 domain, times an 11-bit-significand scale for
    F16xS8) onto the fp16 grid. The previous fp64 dequant arithmetic
    silently ran at fp32 precision on the NPU (bitwise-verified) and
    flipped accumulators beyond 2**24 by one fp16 ulp; the int64
    pipeline below is native and exact on every backend and assembles
    the fp16 bit fields directly, so no cast rounds anything.

    ``acc``: int32/int64 accumulator tensor. ``exp2``: int or int tensor
    (the power-of-two exponent, ``sv - 58`` for F16xF16; per-channel for
    F16xS8 after the scale's 11-bit significand is lifted out).
    """
    # widen BEFORE abs: int32 INT32_MIN saturates and its int32 abs
    # overflows back to INT32_MIN (the fold loop's clamp value), which
    # _int_bitlen would read as negative -- widen first, then abs
    mag = acc.to(torch.int64).abs()
    negative = acc < 0
    exp2 = torch.as_tensor(exp2, dtype=torch.int64, device=acc.device)
    table = _pow2_int64_table_63(mag.device)
    bl = _int_bitlen(mag)

    # normal fp16 form: value = m * 2**(E - 25) with m in [1024, 2048):
    # m = round_half_even(mag >> (bl - 11)) and E = bl + exp2 + 14
    e_target = bl + exp2 + 14
    subnormal = e_target < 1
    # bl < 11 needs an exact left lift of mag into [1024, 2048)
    lift = bl < 11
    m = _int_half_even_rshift(mag, (bl - 11).clamp_min(0))
    m = torch.where(lift, mag * table[(11 - bl).clamp(0, 10)], m)
    carry = m >= 2048
    m = torch.where(carry, m - 1024, m)  # only the 2048 carry hits this
    e_normal = torch.where(carry, e_target + 1, e_target)

    # subnormal branch: grid step 2**-24, m_sub = round_he(mag * 2**(exp2+24));
    # the subnormal mask pins exp2 <= -15 - bl, so the live range of k is
    # tiny -- the clamps only keep the gather in bounds on the dead lane
    k = exp2 + 24
    m_sub = torch.where(
        k >= 0,
        mag * table[k.clamp(0, 62)],
        _int_half_even_rshift(mag, (-k).clamp_min(0)),
    )
    # a subnormal result of exactly 1024 lands on the smallest normal
    bits_sub = torch.where(m_sub >= 1024, torch.zeros_like(m_sub) + 1024, m_sub)

    # bit-field assembly: (E_b << 10) | mantissa without int64 shifts.
    # The zero accumulator assembles as E = 0 / mantissa = 0 (signed zero
    # passes the sign bit through below); a nonzero m always lands in
    # [1024, 2048] so only the zero case needs the explicit override.
    bits_normal = e_normal * 1024 + (m - 1024)
    bits = torch.where(subnormal, bits_sub, bits_normal)
    overflow = (~subnormal) & (e_normal >= 31)
    bits = torch.where(overflow, torch.zeros_like(bits) + 0x7C00, bits)
    bits = torch.where(mag == 0, torch.zeros_like(bits), bits)
    # sign bit (bit fields are disjoint, + acts as the OR); signed zero
    # keeps its sign because the zero path carries the sign bit through
    bits = torch.where(negative, bits + 0x8000, bits)
    # int16 -> float16 view is a BIT-PATTERN reinterpretation: the
    # .to(torch.int16) cast must WRAP (not saturate) so the bit pattern
    # survives. torch integer casts wrap, but do not "fix" this to a
    # saturating/clamping cast -- that would corrupt every reinterpreted
    # value (the int32 exit relies on the same wrap semantics).
    return bits.to(torch.int16).view(torch.float16)


def saturate_to_int32(values_int64):
    """Saturate out-of-range values to INT32_MIN (hardware behaviour).

    Overflow in either direction collapses to INT32_MIN, not to the
    respective bound of the int32 range.
    """
    out_of_bounds = (values_int64 > INT32_MAX) | (values_int64 < INT32_MIN)
    return torch.where(
        out_of_bounds, torch.full_like(values_int64, INT32_MIN), values_int64
    )


# row-block budget of the EXACT engine paths: the batch-folded rows make
# the decode-side buffers (bits / sign / exponent / mantissa int32 slices
# + int64 aligned fixed points + fp32 decode intermediates) linear in
# B * M -- ~64 B per (row, K) element. The budget keeps the
# single-sample peak as the ceiling; the engine math is
# row-independent, so blocking is bit-identical and each block still
# spans many samples' rows (fewer engine calls than the former
# per-sample loop). The NPU fast path stays on the single call: its
# row-linear footprint is lighter still.
_ROW_BLOCK_BYTES_BUDGET = 384 * 1024 * 1024
_ROW_BLOCK_BYTES_PER_ELEM = 64


def run_row_blocked(total_rows, k, call):
    """Run an engine call over row blocks of the batch-folded rows.

    ``call(start, end)`` must return the ``(end - start, ...)`` block
    result of the SAME row-independent engine; the blocks concatenate
    on dim 0. Single-call fast path when the rows fit one block.
    """
    row_block = max(
        1, _ROW_BLOCK_BYTES_BUDGET // (_ROW_BLOCK_BYTES_PER_ELEM * max(1, k))
    )
    if total_rows <= row_block:
        return call(0, total_rows)
    pieces = [
        call(start, min(start + row_block, total_rows))
        for start in range(0, total_rows, row_block)
    ]
    return torch.cat(pieces, dim=0)


def clamp_int32_exit(accumulator):
    """Saturate an fp32 accumulator onto the int32 domain (int64 carrier).

    The clamp MUST run on the int64 carrier BEFORE any int32 cast: the
    fp32 clamp bounds round INT32_MAX up to ``2**31`` and a
    float->int32 cast of ``2**31`` wraps to INT32_MIN on wrapping
    backends (the CPU cast saturates), so a
    positive-saturating layer would flip its sign. Returns int64 (the
    convT exit contract); the int32 exits cast AFTER this clamp. The
    shared function keeps the four fast-path exits on one saturating form
    that is unit-testable on the CPU gate (see
    test_convt_integer_parity.py::test_int32_exit_clamp_helper).
    """
    return torch.clamp(accumulator.to(torch.int64), INT32_MIN, INT32_MAX)


def to_fixed_point_source(
    exponent_raw,
    mantissa_raw,
    sign_bit,
    is_normal,
    tile_max_exponent,
    align_low,
    align_high,
):
    """Align one fp16 tile element onto the tile max exponent.

    Every element of the tile is expressed on the grid of the tile max
    raw exponent: ``value = fixed_point_source * 2 ** (tile_max_exponent
    - 29)``. Normal numbers carry the implicit leading 1 (mantissa +
    1024, 11 bits) with an exponent base of 4, subnormals use the raw
    10-bit mantissa with a base of 5 and no implicit bit -- both maximal
    left shifts (2047 << 4, 1023 << 5) stay inside int16, the fixed
    point container of the hardware. The per-element alignment shift is
    clamped to ``[align_low, align_high]`` (the engine's hardware
    alignment range): elements far below the tile max are truncated
    instead of overflowing.

    Args:
        exponent_raw: (..., K) int32, the raw 5-bit exponent field.
        mantissa_raw: (..., K) int32, the raw 10-bit mantissa field.
        sign_bit: (..., K) int32, 0 or 1.
        is_normal: (..., K) bool, exponent_raw > 0.
        tile_max_exponent: (...,) int32, the per-tile max exponent (the
            implementation unsqueezes a trailing dim for broadcasting).
        align_low: int, the engine's alignment clamp lower bound
            (conv2d: -11, convt / matmul: -16).
        align_high: int, the engine's alignment clamp upper bound
            (conv2d: 5, convt / matmul: 15).

    Returns:
        (..., K) int64, the signed fixed point source values.
    """
    exponent_delta = tile_max_exponent.unsqueeze(-1) - exponent_raw
    exponent_base = torch.where(is_normal, 4, 5)
    aligned_exponent = torch.clamp(
        exponent_base - exponent_delta, align_low, align_high
    )
    mantissa = torch.where(
        is_normal,
        mantissa_raw.to(torch.int64) + 1024,
        mantissa_raw.to(torch.int64),
    )
    zero_shift = torch.zeros_like(aligned_exponent)
    left_shift_amount = torch.where(
        aligned_exponent >= 0, aligned_exponent, zero_shift
    ).to(torch.int64)
    right_shift_amount = torch.where(
        aligned_exponent < 0, -aligned_exponent, zero_shift
    ).to(torch.int64)
    fixed_point_source = torch.where(
        aligned_exponent >= 0,
        mantissa << left_shift_amount,
        mantissa >> right_shift_amount,
    )
    sign = torch.where(sign_bit == 1, -1, 1).to(torch.int64)
    return fixed_point_source * sign

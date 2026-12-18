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
"""fp16fixed F16xS8 Conv2d reference (weight-only regime).

Refactored from the frozen F16xS8 conv reference (bit-exact,
parity-pinned contract): a fp16 activation meets an int8
weight, the regime of the weight-only shift value path (candidates
{5, ..., 14}). ``Fp16FixedConv2dS8`` wraps the functional entry for the
``ShiftValueSearchMixin`` based per-layer shift value search.

Pipeline of one F16xS8 Cube tile (engine: ``matmul.f16_matmul_s8``,
shared with the matmul reference):

1. only the fp16 activation is reinterpreted and decoded into sign /
   raw exponent / raw mantissa; the int8 weight joins the MAC as-is and
   takes part in no exponent search;
2. within a 16-element K tile every activation element is aligned onto
   the tile max raw exponent and converted to a fixed point mantissa
   (grid ``value = fixed_point * 2 ** (tile_max_exponent - 29)``,
   alignment clamp ``[-16, 15]``);
3. the 16-element integer MAC is rescaled by ``tile_shift =
   fixed_shift_value - input_tile_max_exponent`` with the clamp
   ``[-26, 36]`` (same window as the F16xF16 engine) -- the S8 shift
   range (``sv - a_max`` for ``sv`` in ``[5, 14]`` and ``a_max`` in
   ``[0, 31]`` spans ``[-26, 14]``) sits inside the window, so the
   clamp never actually binds on the S8 path;
4. the accumulator is rounded and saturated to INT32 after every tile.

The accumulator LSB is worth ``weight_scale * 2 ** (sv - 29)`` of real
value, which is exactly the ``antiquant_scale`` argument: it is the
accumulator-LSB real value, so it depends on the shift value and must
be recomputed when ``fixed_shift_value`` changes. ``Fp16FixedConv2dS8``
derives it from the stored weight scale per shift value, the functional
entry takes it as an argument.

Layout and semantics kept from the reference implementation:

- K axis: (channel_block, kh, kw, 16 channels) via the shared
  ``conv2d`` im2col helpers, the channel axis zero padded up to a
  multiple of 16 so no tile is partially populated;
- the pre-scaled bias is added after the last tile (one clamp), unlike
  conv transpose's pre-loaded accumulator;
- a zero ``antiquant_scale`` (dead output channel) is treated as one
  when scaling the bias.

``x`` must be fp16 and ``w`` int8; the dequantized fp16 output layout
matches ``torch.nn.functional.conv2d``.
"""

import torch
import torch.nn.functional as F

from ....utils.vars import FIXED_SHIFT_VALUE_FP16_INT8_CANDIDATES
from ....utils.vars import FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT
from .conv2d import _ceil_divide
from .conv2d import _conv_im2col
from .conv2d import _conv_weight_to_dense_matrix
from .conv2d import _conv_weight_to_matrix
from .matmul import _check_int8_weight
from .matmul import _NPU_FAST_PATH
from .common import run_row_blocked
from .matmul import _normalize_ascale
from .matmul import _s8_bias_to_int32
from .matmul import f16_matmul_s8
from .matmul import int32_dequant_to_fp16_s8
from .shift_value_search import ShiftValueSearchMixin

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
CHANNEL_BLOCK_SIZE = 16


def conv_f16s8(
    x,
    w,
    bias,
    antiquant_scale,
    pads,
    strides,
    dilations,
    groups,
    fixed_shift_value=FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT,
):
    """fp16fixed F16xS8 conv2d, functional entry (signature kept from the reference).

    ``x`` is the fp16 activation ``[N, Cin, H, W]``, ``w`` the int8
    weight ``[Cout, Cin // groups, kh, kw]``, ``antiquant_scale`` the
    accumulator-LSB real value (see the module docstring); ``pads`` is
    (top, bottom, left, right), ``strides`` / ``dilations`` are (h, w)
    pairs. Returns the fp16 output, layout as ``F.conv2d``.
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

    ascale = _normalize_ascale(antiquant_scale, out_channels)

    in_channels_per_group = in_channels // groups
    out_channels_per_group = out_channels // groups
    # Board semantics for grouped conv: ONE dense block-diagonal matmul over
    # all input channels (per-group accumulation differs on ~1-2% of the
    # elements and is not board-bitwise).
    use_dense_groups = groups > 1
    if use_dense_groups:
        num_channel_blocks = _ceil_divide(in_channels, CHANNEL_BLOCK_SIZE)
    else:
        num_channel_blocks = _ceil_divide(in_channels_per_group, CHANNEL_BLOCK_SIZE)

    if use_dense_groups:
        weight_matrix = _conv_weight_to_dense_matrix(
            w,
            in_channels,
            kernel_h,
            kernel_w,
            groups,
            num_channel_blocks,
            CHANNEL_BLOCK_SIZE,
        )
        # batch-vectorized (mirrors the groups == 1 branch below): the
        # whole batch goes through _conv_im2col / f16_matmul_s8 in ONE
        # engine call -- the engines broadcast the shared weight over
        # the batch dim and every row is computed independently, so the
        # result is bit-identical to the former per-sample loop, without
        # its batch_size-fold engine-call overhead (each call carries a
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
            CHANNEL_BLOCK_SIZE,
        )  # (B, M, K)
        # memory guard on the exact path: the folded rows scale the
        # decode buffers linearly in B * M, row-block them (bit-exact,
        # see run_row_blocked); the NPU fast path keeps the single 3D
        # call (its footprint is row-linear and lighter)
        flat = input_columns.reshape(-1, input_columns.shape[-1])
        if flat.device.type == _NPU_FAST_PATH:
            accumulator = f16_matmul_s8(
                input_columns, weight_matrix, None, fixed_shift_value
            )  # (B, M, N) int32
        else:
            accumulator = run_row_blocked(
                flat.shape[0],
                flat.shape[1],
                lambda s, e: f16_matmul_s8(
                    flat[s:e], weight_matrix, None, fixed_shift_value
                ),
            ).view(
                input_columns.shape[0], input_columns.shape[1], -1
            )  # (B, M, N) int32
        if bias is not None:
            bias_int = _s8_bias_to_int32(bias, ascale)
            accumulator = torch.clamp(
                accumulator.to(torch.int64) + bias_int.unsqueeze(0).unsqueeze(0),
                INT32_MIN,
                INT32_MAX,
            ).to(torch.int32)
        dequantized = int32_dequant_to_fp16_s8(accumulator, ascale)
        out = dequantized.transpose(-1, -2).reshape(
            batch_size, out_channels, out_h, out_w
        )
        return out

    # one group per matmul when groups == 1 (same dense layout)
    # vectorized over the whole batch: the 4D (B, C, H, W) input goes
    # through _conv_im2col / f16_matmul_s8 in one pass, replacing the
    # per-sample Python loop (B sequential iterations)
    out = torch.zeros(
        batch_size,
        out_channels,
        out_h,
        out_w,
        dtype=torch.float16,
        device=x.device,
    )
    for group_idx in range(groups):
        in_start = group_idx * in_channels_per_group
        input_group = x[:, in_start : in_start + in_channels_per_group]
        input_columns = _conv_im2col(
            input_group,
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
            CHANNEL_BLOCK_SIZE,
        )  # (B, M, K)
        out_start = group_idx * out_channels_per_group
        weight_group = w[out_start : out_start + out_channels_per_group]
        weight_matrix = _conv_weight_to_matrix(
            weight_group,
            in_channels_per_group,
            kernel_h,
            kernel_w,
            num_channel_blocks,
            CHANNEL_BLOCK_SIZE,
        )
        ascale_group = ascale[out_start : out_start + out_channels_per_group]
        # the engine runs without bias: conv adds the pre-scaled
        # bias after the last tile (reference semantics)
        flat = input_columns.reshape(-1, input_columns.shape[-1])
        if flat.device.type == _NPU_FAST_PATH:
            accumulator = f16_matmul_s8(
                input_columns, weight_matrix, None, fixed_shift_value
            )  # (B, M, N) int32
        else:
            accumulator = run_row_blocked(
                flat.shape[0],
                flat.shape[1],
                lambda s, e: f16_matmul_s8(
                    flat[s:e], weight_matrix, None, fixed_shift_value
                ),
            ).view(
                input_columns.shape[0], input_columns.shape[1], -1
            )  # (B, M, N) int32
        if bias is not None:
            bias_group_int = _s8_bias_to_int32(
                bias[out_start : out_start + out_channels_per_group],
                ascale_group,
            )
            accumulator = torch.clamp(
                accumulator.to(torch.int64) + bias_group_int.unsqueeze(0).unsqueeze(0),
                INT32_MIN,
                INT32_MAX,
            ).to(torch.int32)
        dequantized = int32_dequant_to_fp16_s8(accumulator, ascale_group)
        # (B, M, N) -> (B, N, ho, wo)
        out[:, out_start : out_start + out_channels_per_group] = dequantized.transpose(
            -1, -2
        ).reshape(batch_size, out_channels_per_group, out_h, out_w)

    return out


class Fp16FixedConv2dS8(ShiftValueSearchMixin, torch.nn.Conv2d):
    """Conv2d running the fp16fixed F16xS8 (weight-only) fixed point simulation.

    The class owns the antiquant scale derivation: it stores the
    symmetric weight scale and derives the accumulator-LSB real value
    ``weight_scale * 2 ** (sv - 29)`` per shift value. The search
    primitives (``ShiftValueSearchMixin``) compare against the fp32 conv
    run with the dequantized int8 weight, bias included on both sides.
    """

    # the S8 regime searches over {5, ..., 14}, not the F16xF16 range
    candidates = list(FIXED_SHIFT_VALUE_FP16_INT8_CANDIDATES)
    default_value = FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT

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
        fixed_shift_value=FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT,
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
        # registered as buffers so .to(device) / .cuda() moves them
        # together with the module parameters
        self.register_buffer('int8_weight', None)
        self.register_buffer('weight_scale', None)
        self._sse_sum = None

    @classmethod
    def from_module(
        cls,
        module,
        int8_weight,
        weight_scale,
        fixed_shift_value=FIXED_SHIFT_VALUE_FP16_INT8_DEFAULT,
    ):
        """Build from an existing Conv2d module plus its deployed int8 weight.

        Args:
            module: the wrapped ``torch.nn.Conv2d`` (geometry and bias
                are copied).
            int8_weight: the deployed int8 weight with the Conv2d layout
                ``[Cout, Cin // groups, kh, kw]``.
            weight_scale: a scalar tensor or one float entry per output
                channel (symmetric weight quantization scale).
        """
        _check_int8_weight(int8_weight, module.weight)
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
        new_module.int8_weight = int8_weight
        new_module.weight_scale = _normalize_ascale(
            torch.as_tensor(weight_scale, dtype=torch.float32),
            module.out_channels,
        )
        # keep on the source module device
        new_module = new_module.to(module.weight.device)
        return new_module

    def _accumulator_scale(self, fixed_shift_value):
        """Accumulator-LSB real value: ``weight_scale * 2 ** (sv - 29)``."""
        return self.weight_scale * float(2.0 ** (fixed_shift_value - 29))

    def _pads(self):
        padding = self.padding
        if isinstance(padding, int):
            padding = (padding, padding)
        return (padding[0], padding[0], padding[1], padding[1])

    def _forward_impl(self, x, fixed_shift_value):
        # the functional entry scales the bias into the accumulator
        # domain itself (with the zero-scale guard)
        return conv_f16s8(
            x.to(torch.float16),
            self.int8_weight,
            self.bias,
            self._accumulator_scale(fixed_shift_value),
            self._pads(),
            tuple(self.stride),
            tuple(self.dilation),
            self.groups,
            fixed_shift_value,
        )

    def forward(self, x):
        return self._forward_impl(x, self.fixed_shift_value)

    def _reference_output(self, x):
        dequant_weight = self.int8_weight.to(torch.float32) * (
            self.weight_scale.reshape(-1, 1, 1, 1)
        )
        return F.conv2d(
            x.to(torch.float32),
            dequant_weight,
            bias=self.bias.to(torch.float32) if self.bias is not None else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

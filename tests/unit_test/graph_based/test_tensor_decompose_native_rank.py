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
"""原生 tensor_decompose 秩估计回归用例（issue #387）。

通过 ctypes 直接加载 ``libtensor_decompose.so`` 的 ``GetRank``，锁定修复后
三组期望行为：

- 精确秩亏谱：走 ``EstimateRanks`` 的 clamp / 16 对齐；
- 全零谱：退化输入保留 ``rank == 0`` 告警 + clamp 兜底，不回退 ``originRank``；
- ``s = 1e308``（``s ** 2 == inf``）非法谱：错误经 ``ArgMin`` 上抛后回退 ``originRank``。

``.so`` 由 ``tensor_decompose_install_pytorch`` 在 utest 构建时产出；缺失时跳过。
"""

import ctypes
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NATIVE_LIB = ROOT / "amct_pytorch/classic/graph_based/lib/libtensor_decompose.so"


class ConvInfo(ctypes.Structure):
    """Mirror of the C++ ``TensorDecompose::ConvInfo`` struct."""

    _fields_ = [
        ("in_channel", ctypes.c_int),
        ("out_channel", ctypes.c_int),
        ("kernel_size_h", ctypes.c_int),
        ("kernel_size_w", ctypes.c_int),
        ("stride_h", ctypes.c_int),
        ("stride_w", ctypes.c_int),
        ("group", ctypes.c_int),
        ("dilation_h", ctypes.c_int),
        ("dilation_w", ctypes.c_int),
    ]


@pytest.fixture(scope="module")
def get_rank():
    if not NATIVE_LIB.is_file():
        pytest.skip(f"native tensor decompose library not built: {NATIVE_LIB}")
    lib = ctypes.CDLL(str(NATIVE_LIB))
    double_p = ctypes.POINTER(ctypes.c_double)
    lib.GetRank.argtypes = [ConvInfo, double_p, ctypes.c_uint]
    lib.GetRank.restype = ctypes.c_int

    def _get_rank(singular_values, conv_info):
        values = (ctypes.c_double * len(singular_values))(*singular_values)
        return lib.GetRank(conv_info, values, len(singular_values))

    return _get_rank


def _conv_info(in_channel, out_channel, kernel):
    return ConvInfo(in_channel, out_channel, kernel, kernel, 1, 1, 1, 1, 1)


def test_exact_rank_deficient_spectrum_clamps(get_rank):
    # 3x3 64->64 => sizeL = sizeM = 3 * 64 = 192; exact numerical rank 16.
    info = _conv_info(64, 64, 3)
    singular_values = [1.0 / (i + 1) for i in range(16)] + [0.0] * (192 - 16)
    assert get_rank(singular_values, info) == 32


def test_all_zero_spectrum_keeps_clamp_fallback(get_rank):
    # 5x5 64->64 => sizeL = sizeM = 5 * 64 = 320; degenerates to rank 0 then clamps to 48.
    info = _conv_info(64, 64, 5)
    assert get_rank([0.0] * 320, info) == 48


def test_overflow_spectrum_falls_back_to_origin_rank(get_rank):
    # 1e308 ** 2 == inf -> illegal interval; ArgMin error bubbles up -> originRank == 192.
    info = _conv_info(64, 64, 3)
    singular_values = [1e308] + [0.0] * (192 - 1)
    assert get_rank(singular_values, info) == 192

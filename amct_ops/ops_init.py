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
"""
amct_ops — AMCT custom operators for Ascend NPU
===============================================

Available submodules
--------------------
amct_ops.hifloat8_cast
    FP16 / BF16  ↔  HiFloat8 (8-bit float) conversion.

    Functions
    ~~~~~~~~~
    encode_to_hifloat8(x)                    FP16/BF16 → uint8 (HiFloat8)
    decode_from_hifloat8(x, dtype=bfloat16)  uint8 → FP16/BF16

    Also accessible as:
        torch.ops.amct.encode_to_hifloat8
        torch.ops.amct.decode_from_hifloat8

amct_ops.hifloat4_cast
    FP16 / BF16  →  HiFloat4 (4-bit block-scaling float)  →  FP16 / BF16 fake-quant.

    Functions
    ~~~~~~~~~
    hifloat4_fake_quant(x, qdim=-1)          FP16/BF16 → HiF4 → FP16/BF16 (simulation)

    Also accessible as:
        torch.ops.amct.hifloat4_fake_quant(x, qdim)

Quick start
-----------
>>> import torch
>>> from amct_ops.hifloat8_cast import encode_to_hifloat8, decode_from_hifloat8
>>>
>>> x = torch.randn(1024, dtype=torch.float16, device="npu")
>>> y = encode_to_hifloat8(x)           # → uint8, same shape
>>> z = decode_from_hifloat8(y)         # → bfloat16, same shape
"""

import glob
import os

_SUBMODULES = ('svd_quant', 'hifloat8_cast', 'hifloat4_cast')

# Kernels are optional per-SOC (ops_build.sh skips svd_quant unless Ascend950,
# hifloat8_cast / hifloat4_cast are not built for Ascend950), and a staged
# subpackage without its extension .so (e.g. python-only leftovers of a
# single-op build) cannot be imported, so __all__ lists only submodules that
# actually ship the built .so next to their python wrapper.
__all__ = [
    name
    for name in _SUBMODULES
    if glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), name, '*.so'))
]


def __getattr__(name):
    # Lazy submodule loading (PEP 562).
    if name in _SUBMODULES:
        import importlib

        try:
            return importlib.import_module(f'.{name}', __name__)
        except ImportError as exc:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}: {exc}"
            ) from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

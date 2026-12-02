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

"""Unit tests for the CPU hifloat8_cast extension (issue cann/amct#386).

Covers the four defects reported in the issue:
1. HiFloat8 -> FP16 decode exponent wrap-around for ``biasedExp <= 0``.
2. Signed shift UB on the FP32 path.
3. 32-bit loop length/index narrowing.
4. Missing device/dtype validation on the four exported functions.

The reference decoder below follows the HiFloat8 format documented in
``docs/zh/context/hifloat8_quantization.md`` and mirrors the NPU host
implementation in ``amct_ops/hifloat8_cast/op_extension/hifloat8_cast_torch.cpp``.
"""

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.cpu

_HIF8_DIR = (
    Path(__file__).resolve().parents[4] / "amct_pytorch" / "experimental" / "hifloat8"
)

# dot -> (exp mask, frac bits, exp sign shift, exp bits, frac mask)
_HIF8_DOT_TABLE = {
    0b0000: (0x00, 3, 0, 0, 0x7),
    0b0001: (0x00, 3, 1, 0, 0x7),
    0b0010: (0x08, 3, 3, 1, 0x7),
    0b0011: (0x08, 3, 3, 1, 0x7),
    0b0100: (0x18, 3, 4, 2, 0x7),
    0b0101: (0x18, 3, 4, 2, 0x7),
    0b0110: (0x18, 3, 4, 2, 0x7),
    0b0111: (0x18, 3, 4, 2, 0x7),
    0b1000: (0x1C, 2, 4, 3, 0x3),
    0b1001: (0x1C, 2, 4, 3, 0x3),
    0b1010: (0x1C, 2, 4, 3, 0x3),
    0b1011: (0x1C, 2, 4, 3, 0x3),
    0b1100: (0x1E, 1, 4, 4, 0x1),
    0b1101: (0x1E, 1, 4, 4, 0x1),
    0b1110: (0x1E, 1, 4, 4, 0x1),
    0b1111: (0x1E, 1, 4, 4, 0x1),
}


def reference_hif8_value(code):
    """Decode one HiFloat8 code exactly per the format specification."""
    if code == 0x00:
        return 0.0
    if code == 0x80:
        return float("nan")
    if code == 0x6F:
        return float("inf")
    if code == 0xEF:
        return float("-inf")
    sign = -1.0 if code >> 7 else 1.0
    dot = (code & 0x78) >> 3
    exp_mask, frac_bits, exp_sign_shift, exp_bits, frac_mask = _HIF8_DOT_TABLE[dot]
    frac = code & frac_mask
    if exp_sign_shift == 0:  # DML denormal: value = 2^(frac - 23)
        return sign * 2.0 ** (frac - 23)
    if exp_sign_shift == 1:  # d0: exponent 0
        return sign * (1.0 + frac / 8.0)
    exp_hif8 = (code & exp_mask) >> frac_bits
    sign_exp = (code >> exp_sign_shift) & 0x1
    exp_no_bias = (exp_hif8 | (1 << (exp_bits - 1))) * (-1 if sign_exp else 1)
    return sign * (1.0 + frac / float(1 << frac_bits)) * 2.0**exp_no_bias


_REFERENCE = {code: reference_hif8_value(code) for code in range(256)}


def _find_modern_cxx():
    """Return a usable (cc, cxx) pair, preferring GCC >= 9.

    torch headers refuse to compile with GCC < 9, and some CANN CI images
    shadow the system compiler with an older one on PATH, so versioned
    binaries are probed as well. Returns None when no usable compiler
    exists in the environment.
    """
    for cxx in (
        "g++",
        "g++-15",
        "g++-14",
        "g++-13",
        "g++-12",
        "g++-11",
        "g++-10",
        "g++-9",
    ):
        cxx_path = shutil.which(cxx)
        if not cxx_path:
            continue
        try:
            version = subprocess.run(
                [cxx_path, "-dumpversion"], capture_output=True, text=True, check=True
            ).stdout.strip()
            major = int(version.split(".")[0])
        except (OSError, subprocess.CalledProcessError, ValueError):
            continue
        if major >= 9:
            cc = os.path.join(
                os.path.dirname(cxx_path),
                os.path.basename(cxx_path).replace("g++", "gcc"),
            )
            if not os.path.exists(cc):
                cc = cxx_path
            return cc, cxx_path
    return None


_BUILD_RUNNER = """\
import runpy
import sys
import sysconfig

cc, cxx = sys.argv[1], sys.argv[2]
cfg = sysconfig.get_config_vars()
cfg["CC"] = cc
cfg["CXX"] = cxx
cfg["LDSHARED"] = cxx + " -shared"
cfg["LDCXXSHARED"] = cxx + " -shared"
sys.argv = ["setup.py", "build_ext", "--inplace"]
runpy.run_path("setup.py", run_name="__main__")
"""

_GCC_TOO_OLD_MARKERS = (
    "too old version of GCC",
    "We need GCC 9 or later",
)


@pytest.fixture(scope="module")
def hif8():
    """Build the extension with its own setup.py, then import it.

    The extension is not wired into the root UT build chain, so the fixture
    builds it on demand: a clean checkout only needs this test file to get
    real coverage. The build subprocess rewrites the CC/CXX/LDSHARED entries
    of sysconfig to the probed GCC >= 9 pair, because some CI Pythons pin an
    old compiler (e.g. devtoolset-7) in their build config and ignore the
    CC/CXX environment variables. Real build or import problems fail the
    suite; the only tolerated skips are documented toolchain gaps (no GCC
    >= 9 at all, or the environment still resolving an old compiler that
    torch headers reject), which are CI coverage gaps to be aligned by the
    maintainers and tracked in the PR !621 review.
    """
    compilers = _find_modern_cxx()
    if compilers is None:
        pytest.skip(
            "no GCC >= 9 compiler found (tried g++, g++-15..g++-9); torch "
            "headers refuse older compilers, so hifloat8_cast cannot be "
            "built in this environment - CI coverage gap tracked in the "
            "PR !621 review"
        )
    env = dict(os.environ, CC=compilers[0], CXX=compilers[1])
    try:
        subprocess.run(
            [sys.executable, "-c", _BUILD_RUNNER, compilers[0], compilers[1]],
            cwd=str(_HIF8_DIR),
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        output = exc.stderr or exc.output or str(exc)
        if any(marker in output for marker in _GCC_TOO_OLD_MARKERS):
            pytest.skip(
                "hifloat8_cast build still resolved a pre-GCC-9 compiler "
                "(this environment's Python build config pins an old GCC "
                "and overrides CC/CXX); UT image toolchain alignment is "
                "required - CI coverage gap tracked in the PR !621 review. "
                "Build output:\n{}".format(output)
            )
        pytest.fail(
            "failed to build hifloat8_cast in {}:\n{}".format(_HIF8_DIR, output)
        )
    sys.path.insert(0, str(_HIF8_DIR))
    try:
        return importlib.import_module("hifloat8_cast")
    except ImportError as exc:
        pytest.fail(
            "failed to import hifloat8_cast built in {}: {}".format(_HIF8_DIR, exc)
        )
    finally:
        sys.path.remove(str(_HIF8_DIR))


def _assert_matches_reference(hif8, decode_api):
    codes = torch.tensor(list(range(256)), dtype=torch.uint8)
    out = decode_api(codes).float().tolist()
    for code, value in enumerate(out):
        expected = _REFERENCE[code]
        if code == 0x80:
            assert value != value, "code 0x80 must decode to NaN, got {}".format(value)
        else:
            assert value == expected, "code 0x{:02X}: got {}, want {}".format(
                code, value, expected
            )


def test_hifloat8_to_float16_matches_reference(hif8):
    """FP16 decode is exact for all 256 codes; no -Inf wrap-around (issue #386-1)."""
    _assert_matches_reference(hif8, hif8.hifloat8_to_float16)


def test_hifloat8_to_float32_matches_reference(hif8):
    """FP32 decode stays exact for all 256 codes (issue #386-2 keeps semantics)."""
    _assert_matches_reference(hif8, hif8.hifloat8_to_float32)


def test_hifloat8_to_bfloat16_matches_reference(hif8):
    """BF16 decode is exact for all 256 codes."""
    _assert_matches_reference(hif8, hif8.hifloat8_to_bfloat16)


def test_roundtrip_fp16_subnormal_range(hif8):
    """Round trip of the README sample keeps sub-2^-14 magnitudes exact (issue #386-1)."""
    inputs = torch.tensor(
        [1.19e-7, 1.01e-6, 1.00e-5, 3.05e-5, 4.5e-5, 6.1e-5], dtype=torch.float16
    )
    codes = hif8.float_to_hifloat8(inputs)
    assert codes.tolist() == [0x01, 0x03, 0x06, 0x7E, 0x7F, 0x7C]
    decoded = hif8.hifloat8_to_float16(codes).float().tolist()
    expected = [2.0**-22, 2.0**-20, 2.0**-17, 2.0**-15, 1.5 * 2.0**-15, 2.0**-14]
    assert decoded == expected


def test_roundtrip_normal_values(hif8):
    """Encode->decode identity for exactly representable values in every dot range."""
    values = [
        1.0,
        -1.0,
        1.25,
        2.0,
        -2.0,
        3.0,
        0.5,
        -0.5,
        -0.25,
        12.0,
        224.0,
        24576.0,
        32768.0,
    ]
    for dtype, decode_api in (
        (torch.float16, hif8.hifloat8_to_float16),
        (torch.float32, hif8.hifloat8_to_float32),
        (torch.bfloat16, hif8.hifloat8_to_bfloat16),
    ):
        inputs = torch.tensor(values, dtype=dtype)
        decoded = decode_api(hif8.float_to_hifloat8(inputs)).float().tolist()
        for value, got in zip(values, decoded):
            assert got == value, "{} round trip: got {}, want {}".format(
                dtype, got, value
            )


def test_float_to_hifloat8_rejects_unsupported_dtype(hif8):
    """float_to_hifloat8 must reject non-fp32/fp16/bf16 dtypes (issue #386-4)."""
    for dtype in (torch.uint8, torch.int8, torch.int64, torch.float64, torch.bool):
        with pytest.raises(RuntimeError):
            hif8.float_to_hifloat8(torch.zeros(4, dtype=dtype))


def test_decode_rejects_non_uint8_dtype(hif8):
    """Decode APIs must reject non-uint8 dtypes instead of over-reading (issue #386-4)."""
    for decode_api in (
        hif8.hifloat8_to_float32,
        hif8.hifloat8_to_float16,
        hif8.hifloat8_to_bfloat16,
    ):
        with pytest.raises(RuntimeError):
            decode_api(torch.zeros(4, dtype=torch.float32))


def test_empty_tensors_pass_through(hif8):
    """Empty tensors stay valid inputs; every API returns an empty output."""
    for tensor, api in (
        (torch.zeros(0, dtype=torch.float32), hif8.float_to_hifloat8),
        (torch.zeros(0, dtype=torch.uint8), hif8.hifloat8_to_float32),
        (torch.zeros(0, dtype=torch.uint8), hif8.hifloat8_to_float16),
        (torch.zeros(0, dtype=torch.uint8), hif8.hifloat8_to_bfloat16),
    ):
        out = api(tensor)
        assert out.numel() == 0, "expected empty output, got {}".format(out.numel())
        assert out.is_cpu


def test_rejects_non_cpu_device(hif8):
    """All APIs must reject non-CPU tensors (issue #386-4)."""
    for tensor, api in (
        (torch.zeros(4, dtype=torch.float32, device="meta"), hif8.float_to_hifloat8),
        (torch.zeros(4, dtype=torch.uint8, device="meta"), hif8.hifloat8_to_float32),
    ):
        with pytest.raises(RuntimeError):
            api(tensor)

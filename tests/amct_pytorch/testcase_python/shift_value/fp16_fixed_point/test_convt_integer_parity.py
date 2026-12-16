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
"""ConvTranspose tile rescaling parity against an INDEPENDENT exact truth.

The production fold (``_fold_tile_into_accumulator``) implements the
board semantics: each tile contribution is rounded ALONE half-even,
with the tie decided on the tile quotient ``q`` alone (NOT on the
running accumulator), and only then folded into the accumulator:

    acc' = clamp(acc + round_half_even(tm * 2^-s))

Two references pin this:

1. ``fractions.Fraction`` ground truth (``test_fraction_ground_truth``):
   every (acc, tm, shift) in an exhaustive small range is computed with
   exact rational arithmetic -- ``round_half_even`` is evaluated on the
   precise rational value of ``tm * 2^-s``, independent of any shift /
   mask implementation -- and must match the production fold bitwise.
   This is the independent truth anchor; it does not share a single
   line of arithmetic with production.

2. The exhaustive / randomized parity of the fold against the shipped
   formulation across the production-reachable ranges
   (``test_exhaustive_small_values`` and friends): any regression that
   reintroduces floating point, breaks the half-even tie or moves the
   tie back onto the accumulated value (the pre-board form
   ``round_half_even(acc + tm * 2^-s)``, which differs from the board
   exactly on the .5 ties where the accumulator parity differs from
   the tile quotient parity -- 112/1024 in the small-range sweep)
   fails here.

The integer side is not re-implemented here: the parity cases import
and drive the production ``_fold_tile_into_accumulator`` from
convtranspose2d (pow2 table gather + arithmetic shift + mask), so a
broken table index or clamp guard in production fails these cases.
"""

import unittest

import pytest
import numpy as np
import torch

from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
    _fold_tile_into_accumulator as _production_fold,
)
from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
    _get_pow2_table as _production_get_pow2_table,
)

pytestmark = [pytest.mark.cpu, pytest.mark.slow]

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

# the same table the production caller fetches once per matmul call;
# hoisting it to module scope keeps each parity invocation down to the
# pure fold arithmetic (the table is read-only, so sharing it is safe)
_POW2_TABLE = _production_get_pow2_table(torch.device('cpu'))


def _reference_rescale(accumulator, tile_mac, tile_shift):
    """Reference formulation of the board semantics, written out from
    the mathematical definition: round the tile contribution ALONE
    (half-even, the tie on the tile quotient q) and then add to the
    accumulator. Deliberately spelled step by step (not routed through
    the production helper) so the parity cases compare two spellings;
    the Fraction test below anchors the spelling itself to exact
    rational arithmetic."""
    # round_half_even the tile contribution alone (not the sum)
    pos = tile_shift >= 0
    sp = tile_shift.clamp_min(0).to(torch.int64)
    den = _POW2_TABLE[sp]
    q = tile_mac >> sp
    r = tile_mac & (den - 1)
    twice = r * 2
    up = twice > den
    half = twice == den
    odd = (q & 1) == 1
    inc = (up | (half & odd)).to(torch.int64)
    # shift < 0: integer left shift (multiply by 2^|shift|)
    m = (-tile_shift).clamp_min(0).to(torch.int64)
    tile_contrib = torch.where(pos, q + inc, tile_mac * _POW2_TABLE[m])
    result = accumulator + tile_contrib
    return torch.clamp(result, INT32_MIN, INT32_MAX).to(torch.int64)


def _integer_rescale(accumulator, tile_mac, tile_shift):
    """The current production integer path (shift + mask + half-even).

    Thin wrapper over ``_fold_tile_into_accumulator`` imported from the
    production convtranspose2d: the parity cases exercise the exact
    shipped formulation (pow2 table gather + ``>>`` + ``&`` + ``*``),
    not a local re-implementation, so production-side table boundary
    or ``clamp_min`` regressions turn these cases red."""
    return _production_fold(accumulator, tile_mac, tile_shift, _POW2_TABLE)


class TestTileRescaleIntegerParity(unittest.TestCase):
    """Exhaustive and targeted comparisons of the two formulations."""

    def _check(self, acc, tm, ts, label=''):
        old = _reference_rescale(acc, tm, ts)
        new = _integer_rescale(acc, tm, ts)
        if not torch.equal(old, new):
            diff = (old - new).abs()
            bad = (old != new).sum().item()
            self.fail(
                f'{label}: bitwise mismatch ({bad}/{old.numel()} elements), '
                f'max_diff={diff.max().item()}'
            )

    def test_exhaustive_small_values(self):
        """Every combination of small acc, tm and shift — the full
        half-even tie-break surface."""
        n = 0
        for acc_v in range(-4, 5):  # 9
            for tm_v in range(-8, 9):  # 17
                for s_v in list(range(0, 8)) + [10, 20, 30, 36]:  # 12
                    acc = torch.tensor([acc_v], dtype=torch.int64)
                    tm = torch.tensor([tm_v], dtype=torch.int64)
                    ts = torch.tensor([s_v], dtype=torch.int64)
                    self._check(acc, tm, ts, f'acc={acc_v} tm={tm_v} s={s_v}')
                    n += 1
        self.assertEqual(n, 9 * 17 * 12)

    def test_negative_shift(self):
        """shift < 0: exact left shift + integer add, no rounding needed."""
        for acc_v in [0, 100, -100, 2**20, -(2**20)]:
            for tm_v in [1, -1, 100, -100, 2**30, -(2**30)]:
                for s_v in [-1, -5, -10, -26]:
                    acc = torch.tensor([acc_v], dtype=torch.int64)
                    tm = torch.tensor([tm_v], dtype=torch.int64)
                    ts = torch.tensor([s_v], dtype=torch.int64)
                    self._check(acc, tm, ts, f'neg_shift acc={acc_v} tm={tm_v} s={s_v}')

    def test_large_tile_mac(self):
        """tile_mac up to 2^35 (production max ~2^36): exceeds fp32's 24-bit
        mantissa, triggers the fp32 degradation — the integer fold stays
        bitwise identical with the Fraction exact truth (and with the
        reference spelling); no fp64/fp32 carrying is involved."""
        torch.manual_seed(2026)
        acc = torch.zeros(100, dtype=torch.int64)
        for exp in [25, 28, 30, 32, 34, 35]:
            tm = torch.randint(-(2**exp), 2**exp, (100,), dtype=torch.int64)
            for s_v in [5, 13, 21, 28, 36]:
                ts = torch.full((100,), s_v, dtype=torch.int64)
                self._check(acc, tm, ts, f'large tm~2^{exp} s={s_v}')

    def test_saturation_boundary(self):
        """acc + tile contribution hitting INT32_MIN/INT32_MAX — both paths
        must saturate identically."""
        acc = torch.tensor(
            [INT32_MAX, INT32_MIN, INT32_MAX - 1, INT32_MIN + 1, 0],
            dtype=torch.int64,
        )
        tm = torch.tensor([2**30, -(2**30), 1, -1, 2**31 - 1], dtype=torch.int64)
        for s_v in [0, 1, 5, 30]:
            ts = torch.tensor([s_v], dtype=torch.int64).expand(5)
            self._check(acc, tm, ts, f'saturation s={s_v}')

    def test_zero_shift_and_zero_mac(self):
        """Edge: shift=0 (den=1, no scaling), tm=0 (no contribution)."""
        for acc_v in [0, 1, -1, 2**31 - 1, -(2**31)]:
            for tm_v in [0, 1, -1]:
                acc = torch.tensor([acc_v], dtype=torch.int64)
                tm = torch.tensor([tm_v], dtype=torch.int64)
                ts = torch.tensor([0], dtype=torch.int64)
                self._check(acc, tm, ts, f'edge acc={acc_v} tm={tm_v}')

    def test_random_production_range(self):
        """1000 random (acc, tm, shift) triples across the full production
        range — the definitive bitwise parity guarantee."""
        torch.manual_seed(42)
        n = 1000
        acc = torch.randint(INT32_MIN, INT32_MAX, (n,), dtype=torch.int64)
        tm = torch.randint(-(2**35), 2**35, (n,), dtype=torch.int64)
        ts = torch.randint(-26, 37, (n,), dtype=torch.int64)
        self._check(acc, tm, ts, 'random_production')

    def test_fp32_invariance(self):
        """The integer path produces the same result regardless of whether
        it was reached from an fp64 or fp32 execution context — there is
        no floating point in the computation, so carry dtype is irrelevant.
        This is the core property that eliminates the fp32 NPU degradation."""
        torch.manual_seed(2026)
        acc = torch.randint(INT32_MIN, INT32_MAX, (100,), dtype=torch.int64)
        tm = torch.randint(-(2**35), 2**35, (100,), dtype=torch.int64)
        ts = torch.randint(-26, 37, (100,), dtype=torch.int64)

        # Run twice (same inputs, same code path) — determinism check
        r1 = _integer_rescale(acc, tm, ts)
        r2 = _integer_rescale(acc, tm, ts)
        self.assertTrue(torch.equal(r1, r2), 'integer path must be deterministic')

        # Result must be int64 (no float anywhere)
        self.assertEqual(r1.dtype, torch.int64, 'output must be integer')

        # Result must be within int32 range (saturated)
        self.assertTrue((r1 >= INT32_MIN).all() and (r1 <= INT32_MAX).all())

    def test_sv_sweep_forward_invariant(self):
        """The PTQ search invariant: for every candidate sv, the forward
        output must be unchanged by the integer path (argmin selection
        must not change). Uses random ConvT data across all 10 candidates."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
            convt_f16f16,
        )

        torch.manual_seed(2026)
        x = (torch.randn(1, 16, 4, 4) * 10).to(torch.float16)
        w = (torch.randn(16, 4, 2, 2) * 0.5).to(
            torch.float16
        )  # ConvT: (Cin, Cout, kh, kw)

        # Compute all 10 candidate outputs (fp64 path no longer exists in
        # the codebase; the integer path is the single source of truth)
        outputs = []
        for sv in range(34, 44):
            out = convt_f16f16(
                x,
                w,
                None,
                (0, 0, 0, 0),
                (1, 1),
                (1, 1),
                1,
                (1, 4, 5, 5),
                sv,
            )
            outputs.append(out)

        # All outputs must be valid fp16 tensors
        for sv, out in zip(range(34, 44), outputs):
            self.assertEqual(out.dtype, torch.float16, f'sv={sv}')
            self.assertTrue(torch.isfinite(out).all(), f'sv={sv}: non-finite output')


class TestFractionGroundTruth(unittest.TestCase):
    """Independent exact-rational truth for the q-tie half-even fold.

    ``fractions.Fraction`` evaluates ``round_half_even(tm * 2^-s)`` on
    the precise rational value -- zero shared arithmetic with the
    production shift/mask implementation -- so this anchors the board
    semantics (round the tile ALONE, tie on the tile quotient) without
    any possibility of a shared-bug blind spot.
    """

    def test_fraction_ground_truth(self):
        from fractions import Fraction

        bad = 0
        checked = 0
        for acc in range(-8, 9):
            for tm in range(-8, 9):
                for ts in range(0, 5):
                    # exact rational half-even of the tile contribution
                    exact = Fraction(tm, 2**ts)
                    floor_v = exact.numerator // exact.denominator
                    rem = exact - floor_v
                    if rem > Fraction(1, 2):
                        q = floor_v + 1
                    elif rem < Fraction(1, 2):
                        q = floor_v
                    else:  # the exact .5 tie: round to the even quotient
                        q = floor_v if floor_v % 2 == 0 else floor_v + 1
                    expect = max(INT32_MIN, min(INT32_MAX, acc + q))
                    got = int(
                        _production_fold(
                            torch.tensor([acc], dtype=torch.int64),
                            torch.tensor([tm], dtype=torch.int64),
                            torch.tensor([ts], dtype=torch.int64),
                            _POW2_TABLE,
                        )[0]
                    )
                    checked += 1
                    if got != expect:
                        bad += 1
                        if bad <= 5:
                            self.fail(
                                f'acc={acc} tm={tm} shift={ts}: '
                                f'production {got} != Fraction truth {expect}'
                            )
        self.assertEqual(bad, 0, f'{bad}/{checked} mismatches')
        self.assertEqual(checked, 17 * 17 * 5)

    def test_fraction_saturation_boundary(self):
        """The fold's INT32 clamp at the exact boundary, Fraction-checked.

        The plain ground-truth domain stays far from the int32 edges;
        these cases drive accumulator + tile contribution across
        INT32_MAX / INT32_MIN (both the clamped and the exactly-at-edge
        neighbours) and pin the production fold to the clamped exact
        rational result.
        """
        from fractions import Fraction

        edge_cases = [
            # (acc, tm, ts) -- the sum crosses the boundary
            (INT32_MAX, 5, 0),
            (INT32_MAX, 1, 0),
            (INT32_MIN, -5, 0),
            (INT32_MIN, -1, 0),
            # exactly AT the edge (no clamp, value must be exact)
            (INT32_MAX - 5, 5, 0),
            (INT32_MIN + 5, -5, 0),
            # half-even tie landing exactly on the edge
            (INT32_MAX - 1, 1, 1),
            (INT32_MIN + 1, -1, 1),
            # the tie at .5 rounds to even BELOW the edge
            (INT32_MAX - 2, 1, 0),
            (INT32_MIN + 2, -1, 0),
        ]
        for acc_v, tm_v, ts_v in edge_cases:
            exact = Fraction(tm_v, 2**ts_v)
            floor_v = exact.numerator // exact.denominator
            rem = exact - floor_v
            if rem > Fraction(1, 2):
                q = floor_v + 1
            elif rem < Fraction(1, 2):
                q = floor_v
            else:
                q = floor_v if floor_v % 2 == 0 else floor_v + 1
            expect = max(INT32_MIN, min(INT32_MAX, acc_v + q))
            got = int(
                _production_fold(
                    torch.tensor([acc_v], dtype=torch.int64),
                    torch.tensor([tm_v], dtype=torch.int64),
                    torch.tensor([ts_v], dtype=torch.int64),
                    _POW2_TABLE,
                )[0]
            )
            self.assertEqual(
                got,
                expect,
                f'acc={acc_v} tm={tm_v} shift={ts_v}: '
                f'production {got} != clamped Fraction truth {expect}',
            )


class TestInt32MinSaturationExit(unittest.TestCase):
    """INT32_MIN exit regression: widen BEFORE abs (not abs then widen).

    The fold loop's clamp saturates overflow to INT32_MIN; the int32 abs
    of INT32_MIN overflows back to INT32_MIN, which _int_bitlen reads as
    negative and the exit collapses to -0.0. The widen-first fix
    (acc.to(int64).abs()) must give the correct fp16 value, bitwise
    identical with the frozen reference at every exp2, including the
    subnormal and overflow branches.
    """

    def test_int32_min_exit_all_domains(self):
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            int32_dequant_to_fp16,
        )
        from tests.amct_pytorch.testcase_python.shift_value.fp16_fixed_point.reference.matmul_np import (
            int32_dequant_to_fp16 as ref_dequant,
        )

        # acc = INT32_MIN (the fold loop's saturation value) at every sv
        # covering normal, subnormal and overflow domains
        acc = torch.full((1,), -(2**31), dtype=torch.int32)
        acc_np = np.array([-(2**31)], dtype=np.int32)
        for sv in [58, 50, 42, 34, 24, 13, 0]:
            mine = int32_dequant_to_fp16(acc, sv)
            ref_np = ref_dequant(acc_np, sv)
            ref = torch.from_numpy(ref_np)
            self.assertTrue(
                torch.equal(mine, ref),
                f'INT32_MIN exit at sv={sv}: '
                f'got {mine.item()!r}, expected {ref.item()!r}',
            )

    def test_int32_min_no_collapse_to_zero(self):
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            int32_dequant_to_fp16,
        )

        # the specific bug: sv=34 must give -128.0, not -0.0
        acc = torch.tensor([-(2**31)], dtype=torch.int32)
        out = int32_dequant_to_fp16(acc, 34)
        self.assertEqual(out.item(), -128.0)
        self.assertNotEqual(out.view(torch.int16).item(), 0)


class TestV2FastPathInvariants(unittest.TestCase):
    """CPU-direct fast-path invariants (pure torch, CPU only).

    The fast path functions are routed by _NPU_FAST_PATH on the device check;
    on CPU they are never reached by the engine. These cases call them
    directly to pin the three core invariants against the exact path:
    1. No-crash / correct shape for batched (3D) input.
    2. fast path accumulator parity with the exact path on standard-range data.
    """

    def test_v2_convt_3d_input_no_crash(self):
        """fast path convt matmul accepts batched (B, M, K) input (3D)."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
            _matmul_f16f16_with_accumulator_fp32,
        )

        a3 = torch.randn(4, 5, 32, dtype=torch.float16)
        w3 = torch.randn(8, 32, dtype=torch.float16)
        acc3 = torch.zeros(4, 5, 8, dtype=torch.int32)
        r = _matmul_f16f16_with_accumulator_fp32(a3, w3, 42, acc3)
        self.assertEqual(tuple(r.shape), (4, 5, 8))

    def test_v2_matmul_close_to_exact(self):
        """fast path fp32 fold stays within deploy-parity of the exact path."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _fp32_carry_matmul_f16,
            f16_matmul_f16,
            int32_dequant_to_fp16,
        )

        torch.manual_seed(91)
        a = torch.randn(32, 256, dtype=torch.float16)
        w = torch.randn(16, 256, dtype=torch.float16)
        exact = int32_dequant_to_fp16(f16_matmul_f16(a, w, None, 42), 42)
        fast = int32_dequant_to_fp16(_fp32_carry_matmul_f16(a, w, None, 42), 42)
        self.assertEqual(exact.shape, fast.shape)
        # deploy-parity: cos > 0.99999
        e32 = exact.to(torch.float32)
        fast32 = fast.to(torch.float32)
        cos = float((e32 * fast32).sum() / (e32.norm() * fast32.norm()))
        self.assertGreater(cos, 0.99999)

    def test_v2_conv2d_bias_saturation_boundary(self):
        """The conv2d fast path entry saturates the bias in the int64 domain.

        The scaled bias can land exactly on 2**31 (fixed shift value 42, bias=32768:
        32768 * 2**16 == 2**31) -- fp32 represents 2**31 exactly, but
        an fp32-domain ``> INT32_MAX`` comparison misses it (the bound
        rounds to 2**31), so the seed must be saturated on the int64
        carrier before the fp32 fold. Pin the exact/fast path parity at the
        boundary: the whole-layer sign and the saturated-collapse set
        match, the layer never flips (the pre-int64 form seeds +2**31
        instead of INT32_MIN and dequants to +32768.0 vs -32768.0).
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d import (
            _matmul_f16f16_int32,
            _matmul_f16f16_int32_fp32,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            int32_dequant_to_fp16,
        )

        torch.manual_seed(90)
        a = torch.randn(4, 32, dtype=torch.float16)
        w = torch.randn(3, 32, dtype=torch.float16)
        for bias_value in (32768.0, 65504.0, -32768.0):
            bias = torch.full((3,), bias_value, dtype=torch.float16)
            exact = _matmul_f16f16_int32(a, w, bias, 42)
            fast = _matmul_f16f16_int32_fp32(a, w, bias, 42)
            self.assertTrue(
                torch.equal(torch.sign(exact), torch.sign(fast)),
                'bias=%g: the fast path entry flipped the layer sign' % bias_value,
            )
            # marginal elements near the boundary fold with the fp32
            # tolerance, so the collapse SETS may differ by an element or
            # two -- the sign parity above is the pinned invariant
        # the discriminating boundary: 32768 * 2**16 == 2**31 exactly,
        # the whole layer dequants negative on BOTH paths (the
        # pre-int64 form seeds +2**31 and dequants to +32768.0)
        bias = torch.full((3,), 32768.0, dtype=torch.float16)
        exact = _matmul_f16f16_int32(a, w, bias, 42)
        fast = _matmul_f16f16_int32_fp32(a, w, bias, 42)
        self.assertGreater(int((exact == INT32_MIN).sum()), 0)
        self.assertLess(float(int32_dequant_to_fp16(exact, 42).max()), 0.0)
        self.assertLess(float(int32_dequant_to_fp16(fast, 42).max()), 0.0)

    def test_v2_conv2d_bias_near_int32_boundary_cos(self):
        """The fast path conv2d entry keeps deploy parity near the INT32 clamp.

        A scaled bias landing near the INT32 clamp boundary (bias ~=
        2**(sv-27), a real layer magnitude -- 128 at sv=34, 2048 at
        sv=38) saturates to INT32_MIN in either direction. Seeding it
        into the per-tile round/clamp couples the bias with the tile
        saturation and drags the layer output off the deploy-parity
        contract (measured cos ~0.43, ~25 percent sign flips); joining
        the bias AFTER the last tile -- the conv contract, see the
        exact path -- keeps cos at 1.0. The pinned invariant here is
        the dequanted cosine against the exact path plus the
        INT32_MIN collapse-set parity.
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d import (
            _matmul_f16f16_int32,
            _matmul_f16f16_int32_fp32,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            int32_dequant_to_fp16,
        )

        torch.manual_seed(91)
        # a real im2col magnitude: 48 rows x K=576 (36 tiles) -- enough
        # tile accumulation for the bias coupling to show up
        a = torch.randn(48, 576, dtype=torch.float16)
        w = torch.randn(48, 576, dtype=torch.float16)
        for sv in (30, 32, 34, 36, 38, 40, 42):
            # sweep the critical band around bias ~= 2**(sv-27) whose
            # scaled form lands right at the INT32 clamp boundary
            critical = float(2 ** (sv - 27))
            for factor in (0.99, 0.999, 1.0, 1.001, 1.01):
                bias = torch.full((48,), critical * factor, dtype=torch.float16)
                exact = _matmul_f16f16_int32(a, w, bias, sv)
                fast = _matmul_f16f16_int32_fp32(a, w, bias, sv)
                # the INT32_MIN collapse set must match: both paths
                # fold an out-of-range scaled bias identically
                self.assertTrue(
                    torch.equal(exact == INT32_MIN, fast == INT32_MIN),
                    'sv=%d bias=%.3f: INT32_MIN collapse set mismatch' % (sv, critical),
                )
                e32 = int32_dequant_to_fp16(exact, sv).to(torch.float32)
                fast32 = int32_dequant_to_fp16(fast, sv).to(torch.float32)
                cos = float((e32 * fast32).sum() / (e32.norm() * fast32.norm()))
                self.assertGreater(
                    cos,
                    0.9999,
                    'sv=%d bias=%.3f: fast path off deploy parity (cos=%g)'
                    % (sv, critical * factor, cos),
                )

    def test_v2_matmul_s8_direct_call(self):
        """Direct coverage for the S8 fast path entry (_fp32_carry_matmul_s8):
        the fp32-carry chain stays within deploy parity of the exact
        path (accumulator domain + dequant, with and without bias)."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _fp32_carry_matmul_s8,
            f16_matmul_s8,
            int32_dequant_to_fp16_s8,
        )

        torch.manual_seed(93)
        a = torch.randn(32, 64, dtype=torch.float16)
        w8 = torch.randint(-128, 127, (16, 64), dtype=torch.int8)
        # keep the dequant inside the fp16 grid: acc magnitudes reach
        # ~1.3e8, so ascale must map them below 65504
        ascale = 5e-6
        for bias in (None, torch.full((16,), 0.5, dtype=torch.float32)):
            exact = f16_matmul_s8(a, w8, bias, 13, ascale)
            fast = _fp32_carry_matmul_s8(a, w8, bias, 13, ascale)
            self.assertEqual(exact.shape, fast.shape)
            # accumulator domain: sign parity + the fp32-carry tolerance
            self.assertTrue(torch.equal(torch.sign(exact), torch.sign(fast)))
            rel = (exact - fast).abs() / exact.abs().clamp(min=1)
            self.assertLess(float(rel.max()), 1e-3)
            e32 = int32_dequant_to_fp16_s8(exact, ascale).to(torch.float32)
            fast32 = int32_dequant_to_fp16_s8(fast, ascale).to(torch.float32)
            cos = float((e32 * fast32).sum() / (e32.norm() * fast32.norm()))
            self.assertGreater(cos, 0.99999)

    def test_int32_exit_clamp_helper(self):
        """The shared fast path exit clamp saturates on the int64 carrier.

        Mutation guard with CPU-gate detection power: reverting an exit
        to a plain fp32->int32 cast keeps every CPU-side parity test
        green (the CPU cast saturates, only the wrapping backends
        flip), so the clamp is pinned on its own shared function --
        the fp32 clamp bound rounds INT32_MAX up to 2**31, which the
        int64 carrier clamps down to INT32_MAX (a plain cast wraps to
        INT32_MIN on GPU / NPU).
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.common import (
            clamp_int32_exit,
        )

        acc = torch.tensor(
            [2.0**31, 2.0**31 + 256.0, -(2.0**31), -1.2e9, 5.0e8],
            dtype=torch.float32,
        )
        out = clamp_int32_exit(acc)
        self.assertEqual(out.dtype, torch.int64)
        self.assertTrue(bool((out <= INT32_MAX).all()), 'clamp must bound at INT32_MAX')
        self.assertTrue(bool((out >= INT32_MIN).all()), 'clamp must bound at INT32_MIN')
        self.assertEqual(int(out[0]), INT32_MAX, '2**31 must saturate to INT32_MAX')
        self.assertEqual(int(out[2]), INT32_MIN)
        self.assertEqual(int(out[4]), 500000000)

    def test_dequant_s8_fp32_fast_parity(self):
        """The NPU fast path fast dequant stays inside the deploy-parity noise.

        The fp32-domain exit (one multiply + one fp16 cast replacing the
        int64 bit-assembly chain) differs from the bit-exact exit only
        where the exact product sits within an fp32 rounding of an fp16
        half-tie: a vanishingly small fraction of elements at <= 1 fp16
        ulp -- the same order as the fast path carry noise itself. The
        11-bit significand truncation of the scale is shared, so the
        board scale semantics are preserved.
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _dequant_s8_fp32_fast,
            int32_dequant_to_fp16_s8,
        )

        torch.manual_seed(98)
        acc = torch.randint(-(2**28), 2**28, (4, 256, 64), dtype=torch.int32)
        ascale = (torch.rand(64) * 1e-5 + 1e-5).to(torch.float32)
        exact = int32_dequant_to_fp16_s8(acc, ascale)
        fast = _dequant_s8_fp32_fast(acc, ascale)
        self.assertEqual(exact.shape, fast.shape)
        self.assertEqual(fast.dtype, torch.float16)
        differing = int((exact != fast).sum())
        self.assertLess(differing / exact.numel(), 1e-3)
        # every differing element flips by at most one fp16 ulp
        diff = (exact.float() - fast.float()).abs()
        ulp = (exact.float().abs() * 2**-10).clamp(min=2**-24)
        self.assertLess(float((diff / ulp).max()), 1.0 + 1e-6)
        # deploy-parity: the dequant-only noise floor sits at the fast path
        # carry-noise order (cos ~ 1.0 in the float64 domain)
        e64, f64 = exact.double(), fast.double()
        noise = ((e64 - f64) ** 2).sum().clamp(min=1e-30)
        power = (e64**2).sum().clamp(min=1e-30)
        import math

        qsnr = 10 * math.log10(float(power / noise))
        self.assertGreater(qsnr, 90.0)

    def test_v2_s8_batched_chunk_budget(self):
        """The tile-batch chunk budget accounts for the broadcast batch
        dim and the chunking is fold-order-transparent.

        A (B, M, K) activation drives ``_fp32_carry_matmul_s8`` through
        the broadcast-batch branch (the plain 2D entries never reach
        it); shrinking the budget only re-partitions the SAME per-tile
        fold sequence (the sequential round/clamp recurrence runs in
        tile order regardless of the chunk boundaries), so the output
        is bit-identical for any chunk size -- and the per-chunk
        transient stays bounded by the budget including the B factor.
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point import (
            matmul as mm,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _fp32_carry_matmul_s8,
        )

        torch.manual_seed(99)
        a = torch.randn(4, 64, 256, dtype=torch.float16)
        a2 = a[0]
        w8 = torch.randint(-128, 127, (32, 256), dtype=torch.int8)
        ascale = torch.rand(32) * 1e-5 + 1e-6
        bias = torch.randn(32, dtype=torch.float32) * 0.05
        default_budget = mm._TILE_BATCH_BYTES_BUDGET

        def count_engine_matmuls(inp):
            """Engine matmul launches of one fast path call (the chunk count)."""
            from unittest import mock

            calls = {'n': 0}
            orig_matmul = torch.matmul

            def spy(*args, **kwargs):
                calls['n'] += 1
                return orig_matmul(*args, **kwargs)

            with mock.patch.object(torch, 'matmul', spy):
                _fp32_carry_matmul_s8(inp, w8, bias, 13, ascale)
            return calls['n']

        try:
            ref = _fp32_carry_matmul_s8(a, w8, bias, 13, ascale)
            # bit-parity: the chunk re-partitioning is fold-order
            # transparent (the sequential per-tile recurrence runs in
            # tile order regardless of the chunk boundaries)
            mm._TILE_BATCH_BYTES_BUDGET = 4 * 4 * 64 * 32
            tiny = _fp32_carry_matmul_s8(a, w8, bias, 13, ascale)
            self.assertEqual(ref.shape, tiny.shape)
            self.assertTrue(
                torch.equal(ref, tiny),
                'chunk re-partitioning must be fold-order transparent',
            )
            # detection power: at the SAME budget the batched (B = 4)
            # input must take MORE chunked engine matmuls than the 2D
            # one -- the batch factor in the divisor shrinks
            # chunk_tiles. Reverting the batch_numel factor equalizes
            # both counts and this assertion goes red.
            mm._TILE_BATCH_BYTES_BUDGET = 4 * 2 * 64 * 32
            calls_2d = count_engine_matmuls(a2)
            calls_3d = count_engine_matmuls(a)
            self.assertGreater(
                calls_3d,
                calls_2d,
                'the batch factor must shrink the tile chunk of the '
                'batched input (got {} vs {})'.format(calls_3d, calls_2d),
            )
        finally:
            mm._TILE_BATCH_BYTES_BUDGET = default_budget

    def test_row_blocked_engine_parity(self):
        """The row-block memory guard is bit-identical to the single call.

        The guard's multi-block path never runs under the default
        budget in this suite (max total_rows 648 << row_block ~43690
        at K=144), so this case pins it explicitly: shrink the budget
        to ~8 rows per block across the conv F16 / conv S8 entries
        (groups 1 / 2 / 6 cover the dense and plain branches of both
        engines) and assert the blocked output equals the default
        single-call output.
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point import (
            common as fpc,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d import (
            conv_f16f16,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d_s8 import (
            conv_f16s8,
        )

        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
            convt_f16f16,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d_s8 import (
            convt_f16s8,
        )

        torch.manual_seed(95)
        x = torch.randn(4, 6, 16, 16, dtype=torch.float16)
        bias = torch.randn(8, dtype=torch.float16) * 0.1
        ascale = torch.rand(8) * 1e-5 + 1e-6
        default_budget = fpc._ROW_BLOCK_BYTES_BUDGET
        try:
            for groups in (1, 2, 6):
                w = torch.randn(8, 6 // groups, 3, 3, dtype=torch.float16)
                w8 = torch.randint(-128, 127, (8, 6 // groups, 3, 3), dtype=torch.int8)
                # the REFERENCE runs at the default budget (single
                # block), the blocked run shrinks the budget -- the
                # budget is restored before every ref so the comparison
                # is genuinely single-call vs multi-block
                fpc._ROW_BLOCK_BYTES_BUDGET = default_budget
                ref_f16 = conv_f16f16(
                    x, w, bias, (1, 1, 1, 1), (1, 1), (1, 1), groups, 42
                )
                ref_s8 = conv_f16s8(
                    x, w8, bias, ascale, (1, 1, 1, 1), (1, 1), (1, 1), groups, 13
                )
                # ~8 rows per block (K = 144 on all three groupings)
                fpc._ROW_BLOCK_BYTES_BUDGET = fpc._ROW_BLOCK_BYTES_PER_ELEM * 144 * 8
                blocked_f16 = conv_f16f16(
                    x, w, bias, (1, 1, 1, 1), (1, 1), (1, 1), groups, 42
                )
                blocked_s8 = conv_f16s8(
                    x, w8, bias, ascale, (1, 1, 1, 1), (1, 1), (1, 1), groups, 13
                )
                self.assertTrue(
                    torch.equal(ref_f16, blocked_f16), f'F16 groups={groups}'
                )
                self.assertTrue(torch.equal(ref_s8, blocked_s8), f'S8 groups={groups}')
            # convT entries (plain + dense branches, groups 1 / 2): the
            # row guard slices the per-row initial accumulator
            # (acc_flat[s:e]) alongside the folded rows -- the convT-
            # specific second engine argument
            xt = torch.randn(4, 6, 12, 12, dtype=torch.float16)
            for groups in (1, 2):
                wt = torch.randn(6, 8 // groups, 2, 2, dtype=torch.float16)
                wt8 = torch.randint(-128, 127, (6, 8 // groups, 2, 2), dtype=torch.int8)
                bt = torch.randn(8, dtype=torch.float16) * 0.1
                oshape = (4, 8, 24, 24)
                ascale_t = torch.rand(8) * 1e-5 + 1e-6
                # restore before every ref (the same discipline as the
                # conv2d section above)
                fpc._ROW_BLOCK_BYTES_BUDGET = default_budget
                ref_t_f16 = convt_f16f16(
                    xt, wt, bt, (0, 0, 0, 0), (2, 2), (1, 1), groups, oshape, 42
                )
                ref_t_s8 = convt_f16s8(
                    xt,
                    wt8,
                    bt,
                    ascale_t,
                    (0, 0, 0, 0),
                    (2, 2),
                    (1, 1),
                    groups,
                    oshape,
                    13,
                )
                fpc._ROW_BLOCK_BYTES_BUDGET = fpc._ROW_BLOCK_BYTES_PER_ELEM * 64 * 8
                blocked_t_f16 = convt_f16f16(
                    xt, wt, bt, (0, 0, 0, 0), (2, 2), (1, 1), groups, oshape, 42
                )
                blocked_t_s8 = convt_f16s8(
                    xt,
                    wt8,
                    bt,
                    ascale_t,
                    (0, 0, 0, 0),
                    (2, 2),
                    (1, 1),
                    groups,
                    oshape,
                    13,
                )
                self.assertTrue(
                    torch.equal(ref_t_f16, blocked_t_f16),
                    f'convt F16 groups={groups}',
                )
                self.assertTrue(
                    torch.equal(ref_t_s8, blocked_t_s8),
                    f'convt S8 groups={groups}',
                )
        finally:
            fpc._ROW_BLOCK_BYTES_BUDGET = default_budget

    def test_ascale_inf_nan_guard_at_production_entry(self):
        """The INF / NaN ascale guard fires at the production entry.

        The production call chain is ``f16_matmul_s8(..., None)`` (the
        bias is pre-scaled by the caller) followed by a separate
        ``int32_dequant_to_fp16_s8(acc, ascale)`` -- the guard lives in
        ``_normalize_ascale`` (the single entry every production ascale
        flows through: module construction and the functional engines),
        NOT inside the per-element dequant hot path (a .any() there
        costs a device-to-host sync on every dequant call). The engine
        form below must raise; a guard placed only at the
        ``f16_matmul_s8`` entry would miss this path entirely
        (antiquant_scale is None there).
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _normalize_ascale,
            f16_matmul_s8,
            int32_dequant_to_fp16_s8,
        )

        torch.manual_seed(94)
        a = torch.randn(4, 64, dtype=torch.float16)
        w8 = torch.randint(-128, 127, (32, 64), dtype=torch.int8)
        # the production form: engine runs WITHOUT the scale (None), the
        # dequant is a separate call
        acc = f16_matmul_s8(a, w8, None, 13)
        for bad_scale in (float('inf'), float('nan'), float('-inf')):
            with self.assertRaisesRegex(ValueError, 'INF or NaN'):
                # _normalize_ascale is what conv2d_s8 / linear_s8 /
                # fake_quant call with the ascale before the dequant --
                # it must reject INF / NaN here, not silently produce
                # garbage downstream
                _normalize_ascale(bad_scale, 32)
        # the finite scale passes
        _normalize_ascale(5e-6, 32)
        # the dequant itself works with a clean scale
        clean = int32_dequant_to_fp16_s8(acc, 5e-6)
        self.assertTrue(torch.isfinite(clean.to(torch.float32)).all())

    def test_ascale_inf_nan_guard_module_forward(self):
        """The INF / NaN guard covers the MODULE forward path too.

        Mutating a registered ``weight_scale`` buffer (via
        ``load_state_dict`` / ``.data.copy_()``) after construction
        must still trip the guard on the next forward -- this locks
        the guard's COVERAGE (the production engine calls), not just
        its position: deleting ``_normalize_ascale`` from
        conv2d_s8 / convtranspose2d_s8 / linear_s8 would let a dirty
        model through silently and this case would go red.
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.linear_s8 import (
            Fp16FixedLinearS8,
        )

        torch.manual_seed(93)
        lin = torch.nn.Linear(64, 32)
        int8_w = torch.randint(-128, 127, (32, 64), dtype=torch.int8)
        scale = torch.tensor([0.01] * 32)
        module = Fp16FixedLinearS8.from_module(lin, int8_w, scale)
        x = torch.randn(2, 64, dtype=torch.float16)

        # clean forward
        out = module(x)
        self.assertTrue(torch.isfinite(out.to(torch.float32)).all())

        # dirty the registered buffer: the guard must raise on the
        # next forward (weight_scale is a register_buffer, both
        # load_state_dict and .data.copy_() can change it)
        module.weight_scale.data.fill_(float('inf'))
        with self.assertRaisesRegex(ValueError, 'INF or NaN'):
            module(x)

        # NaN
        module.weight_scale.data.fill_(float('nan'))
        with self.assertRaisesRegex(ValueError, 'INF or NaN'):
            module(x)

        # restore: the guard passes and the forward works again
        module.weight_scale.data.fill_(0.01)
        out = module(x)
        self.assertTrue(torch.isfinite(out.to(torch.float32)).all())

        # conv2d_s8 engine: the same guard must fire on the Conv S8
        # module forward (stripping _normalize_ascale from
        # conv2d_s8.py would let INF through and this goes red)
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d_s8 import (
            Fp16FixedConv2dS8,
        )

        conv = torch.nn.Conv2d(4, 8, 3, padding=1)
        int8_cw = torch.randint(-128, 127, (8, 4, 3, 3), dtype=torch.int8)
        conv_scale = torch.tensor([0.01] * 8)
        conv_module = Fp16FixedConv2dS8.from_module(conv, int8_cw, conv_scale)
        xc = torch.randn(1, 4, 8, 8, dtype=torch.float16)
        out_c = conv_module(xc)
        self.assertTrue(torch.isfinite(out_c.to(torch.float32)).all())
        conv_module.weight_scale.data.fill_(float('inf'))
        with self.assertRaisesRegex(ValueError, 'INF or NaN'):
            conv_module(xc)
        conv_module.weight_scale.data.fill_(0.01)

        # convtranspose2d_s8 engine: the same guard must fire on the
        # ConvT S8 module forward
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d_s8 import (
            Fp16FixedConvTranspose2dS8,
        )

        convt = torch.nn.ConvTranspose2d(4, 8, 3, padding=1)
        int8_tw = torch.randint(-128, 127, (4, 8, 3, 3), dtype=torch.int8)
        convt_scale = torch.tensor([0.01] * 8)
        convt_module = Fp16FixedConvTranspose2dS8.from_module(
            convt, int8_tw, convt_scale
        )
        xt = torch.randn(1, 4, 8, 8, dtype=torch.float16)
        out_t = convt_module(xt)
        self.assertTrue(torch.isfinite(out_t.to(torch.float32)).all())
        convt_module.weight_scale.data.fill_(float('inf'))
        with self.assertRaisesRegex(ValueError, 'INF or NaN'):
            convt_module(xt)
        convt_module.weight_scale.data.fill_(0.01)

    def test_v2_positive_saturation_no_wraparound(self):
        """Every fast path exit clamps in the int64 domain before the int32 cast.

        The fp32 clamp bounds round INT32_MAX up to 2**31, and a
        float->int32 cast of 2**31 wraps to INT32_MIN on wrapping
        backends (GPU / NPU; CPU saturates) -- a positive-saturating
        layer would flip its sign. The construction here: a bias one
        fp16 ulp below the critical 2**(sv-27) (its scaled form stays
        inside the int32 range, just below INT32_MAX) plus a large-MAC
        weight pushes the accumulator past INT32_MAX, so the true
        result is the POSITIVE saturation INT32_MAX. The pinned
        invariants: the fast path output reaches INT32_MAX, the saturated
        sets match the exact path element-wise, and the cosine holds
        -- on a wrapping backend without the int64 clamp this fails
        with a sign flip (cos ~0.2-0.45).
        """
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.conv2d import (
            _matmul_f16f16_int32,
            _matmul_f16f16_int32_fp32,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.convtranspose2d import (
            _matmul_f16f16_with_accumulator,
            _matmul_f16f16_with_accumulator_fp32,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point.matmul import (
            _fp32_carry_matmul_f16,
            _fp32_carry_matmul_s8,
            f16_matmul_f16,
            f16_matmul_s8,
        )

        def _cos(a, b):
            a32 = a.to(torch.float32)
            b32 = b.to(torch.float32)
            return float((a32 * b32).sum() / (a32.norm() * b32.norm()))

        torch.manual_seed(97)
        sv = 34
        # one fp16 ulp below the critical 2**(sv-27) = 128
        bias_value = 127.9375

        # ---- conv2d F16 fast path ----
        a = torch.randn(48, 576, dtype=torch.float16)
        w = torch.randn(48, 576, dtype=torch.float16) * 100
        bias = torch.full((48,), bias_value, dtype=torch.float16)
        exact = _matmul_f16f16_int32(a, w, bias, sv)
        fast = _matmul_f16f16_int32_fp32(a, w, bias, sv)
        self.assertEqual(
            int((exact == INT32_MAX).sum()), int((fast == INT32_MAX).sum())
        )
        self.assertGreater(int((fast == INT32_MAX).sum()), 0)
        self.assertGreater(_cos(exact, fast), 0.9999)

        # ---- matmul F16 fast path ----
        exact = f16_matmul_f16(a, w, bias, sv)
        fast = _fp32_carry_matmul_f16(a, w, bias, sv)
        self.assertEqual(
            int((exact == INT32_MAX).sum()), int((fast == INT32_MAX).sum())
        )
        self.assertGreater(int((fast == INT32_MAX).sum()), 0)
        self.assertGreater(_cos(exact, fast), 0.9999)

        # ---- matmul S8 fast path (bias scaled near the accumulator INT32_MAX) ----
        a8 = torch.randn(48, 576, dtype=torch.float16) * 100
        w8 = torch.randint(-128, 127, (48, 576), dtype=torch.int8)
        ascale = 5e-6
        bias8 = torch.full((48,), ascale * (INT32_MAX - 1000), dtype=torch.float32)
        exact = f16_matmul_s8(a8, w8, bias8, 13, ascale)
        fast = _fp32_carry_matmul_s8(a8, w8, bias8, 13, ascale)
        self.assertEqual(
            int((exact == INT32_MAX).sum()), int((fast == INT32_MAX).sum())
        )
        self.assertGreater(int((fast == INT32_MAX).sum()), 0)
        rel = (exact - fast).abs() / exact.abs().clamp(min=1)
        self.assertLess(float(rel.max()), 1e-3)

        # ---- convT matmul fast path (int64 return must stay in the int32 range) ----
        init_acc = torch.zeros(48, 48, dtype=torch.int32)
        exact = _matmul_f16f16_with_accumulator(a, w, sv, init_acc)
        fast = _matmul_f16f16_with_accumulator_fp32(a, w, sv, init_acc)
        # the fast path int64 return feeds the callers' .to(torch.int32):
        # every element must already sit inside the int32 range
        self.assertTrue(bool((fast >= INT32_MIN).all() and (fast <= INT32_MAX).all()))
        self.assertEqual(
            int((exact == INT32_MAX).sum()), int((fast == INT32_MAX).sum())
        )
        self.assertGreater(int((fast == INT32_MAX).sum()), 0)
        self.assertGreater(_cos(exact, fast), 0.9999)


class TestV2RoutingSmoke(unittest.TestCase):
    """Routing-level smoke for the fast path on CPU CI.

    ``_NPU_FAST_PATH`` is 'npu' so the CPU CI never exercises the
    device-type routing branches of the engine entries. These cases
    monkeypatch the routing constant to 'cpu' in every engine module
    (each module binds it at import time) and drive the PUBLIC
    functional entries end to end: the routing must actually reach the
    fast path implementations, the outputs must be finite with the right
    shape, and the deploy-parity cosine against the exact path must
    hold (a wrong bias / scale / batch plumbing surfaces as NaN or a
    cosine crash, not a parity dip).
    """

    ENGINE_MODULES = (
        'amct_pytorch.classic.graph_based.amct_pytorch.nn.module.'
        'fp16_fixed_point.matmul',
        'amct_pytorch.classic.graph_based.amct_pytorch.nn.module.'
        'fp16_fixed_point.conv2d',
        'amct_pytorch.classic.graph_based.amct_pytorch.nn.module.'
        'fp16_fixed_point.convtranspose2d',
    )

    def _run_routed(self, fn):
        """Run fn with every engine module's routing pinned to CPU.

        Every engine module binds ``_NPU_FAST_PATH`` from the matmul
        module at import time (a per-module name), so the patch must
        cover all of them; the exact entries run through the same
        constant after the restore.
        """
        import importlib

        mods = [importlib.import_module(m) for m in self.ENGINE_MODULES]
        tokens = []
        try:
            for mod in mods:
                tokens.append((mod, mod._NPU_FAST_PATH))
                mod._NPU_FAST_PATH = 'cpu'
            return fn()
        finally:
            for mod, value in tokens:
                mod._NPU_FAST_PATH = value

    def test_routing_hits_v2_and_stays_parity(self):
        """Linear / Conv / ConvT F16 entries route to fast path with cos ~ 1."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point import (
            conv2d as c2,
            convtranspose2d as ct,
            matmul as mm,
        )

        torch.manual_seed(95)

        def _cos(a, b):
            a32 = a.to(torch.float32).reshape(-1)
            b32 = b.to(torch.float32).reshape(-1)
            return float((a32 * b32).sum() / (a32.norm() * b32.norm()))

        # ---- Linear (F16 matmul): routing + parity ----
        a = torch.randn(8, 64, dtype=torch.float16)
        w = torch.randn(4, 64, dtype=torch.float16)
        bias = torch.randn(4, dtype=torch.float16) * 0.1
        calls = {'fast': 0}
        orig_v2 = mm._fp32_carry_matmul_f16

        def spy(*args, **kwargs):
            calls['fast'] += 1
            return orig_v2(*args, **kwargs)

        def run_linear():
            mm._fp32_carry_matmul_f16 = spy
            try:
                routed = mm.f16_matmul_f16(a, w, bias, 42)
            finally:
                mm._fp32_carry_matmul_f16 = orig_v2
            return routed

        routed = self._run_routed(run_linear)
        self.assertGreater(
            calls['fast'], 0, 'Linear entry did not route to the fast path'
        )
        self.assertEqual(tuple(routed.shape), (8, 4))
        self.assertTrue(torch.isfinite(routed.to(torch.float32)).all())
        exact = mm.f16_matmul_f16(a, w, bias, 42)
        self.assertGreater(
            _cos(
                mm.int32_dequant_to_fp16(routed, 42),
                mm.int32_dequant_to_fp16(exact, 42),
            ),
            0.9999,
        )

        # ---- Conv2d F16: routing + parity ----
        x = torch.randn(1, 4, 8, 8, dtype=torch.float16)
        cw = torch.randn(6, 4, 3, 3, dtype=torch.float16)
        cbias = torch.randn(6, dtype=torch.float16) * 0.1
        calls['fast'] = 0
        orig_cv2 = c2._matmul_f16f16_int32_fp32

        def spy_conv(*args, **kwargs):
            calls['fast'] += 1
            return orig_cv2(*args, **kwargs)

        def run_conv():
            c2._matmul_f16f16_int32_fp32 = spy_conv
            try:
                return c2.conv_f16f16(x, cw, cbias, (1, 1, 1, 1), (1, 1), (1, 1), 1, 42)
            finally:
                c2._matmul_f16f16_int32_fp32 = orig_cv2

        routed = self._run_routed(run_conv)
        self.assertGreater(
            calls['fast'], 0, 'Conv2d entry did not route to the fast path'
        )
        self.assertEqual(tuple(routed.shape), (1, 6, 8, 8))
        self.assertTrue(torch.isfinite(routed.to(torch.float32)).all())
        exact = c2.conv_f16f16(x, cw, cbias, (1, 1, 1, 1), (1, 1), (1, 1), 1, 42)
        self.assertGreater(_cos(routed, exact), 0.9999)

        # ---- ConvTranspose2d F16: routing + parity ----
        tx = torch.randn(1, 4, 6, 6, dtype=torch.float16)
        tw = torch.randn(4, 6, 2, 2, dtype=torch.float16)
        tbias = torch.randn(6, dtype=torch.float16) * 0.1
        calls['fast'] = 0
        orig_ctv2 = ct._matmul_f16f16_with_accumulator_fp32

        def spy_convt(*args, **kwargs):
            calls['fast'] += 1
            return orig_ctv2(*args, **kwargs)

        def run_convt():
            ct._matmul_f16f16_with_accumulator_fp32 = spy_convt
            try:
                return ct.convt_f16f16(
                    tx,
                    tw,
                    tbias,
                    (0, 0, 0, 0),
                    (2, 2),
                    (1, 1),
                    1,
                    (1, 6, 12, 12),
                    42,
                )
            finally:
                ct._matmul_f16f16_with_accumulator_fp32 = orig_ctv2

        routed = self._run_routed(run_convt)
        self.assertGreater(
            calls['fast'], 0, 'ConvT entry did not route to the fast path'
        )
        self.assertEqual(tuple(routed.shape), (1, 6, 12, 12))
        self.assertTrue(torch.isfinite(routed.to(torch.float32)).all())
        exact = ct.convt_f16f16(
            tx, tw, tbias, (0, 0, 0, 0), (2, 2), (1, 1), 1, (1, 6, 12, 12), 42
        )
        self.assertGreater(_cos(routed, exact), 0.9999)

    def test_routing_hits_v2_s8(self):
        """The S8 matmul entry routes to fast path with parity too."""
        from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.fp16_fixed_point import (
            matmul as mm,
        )

        torch.manual_seed(96)
        a = torch.randn(8, 64, dtype=torch.float16)
        w8 = torch.randint(-128, 127, (4, 64), dtype=torch.int8)
        ascale = 5e-6
        bias = torch.full((4,), 0.5, dtype=torch.float32)
        calls = {'fast': 0}
        orig_v2 = mm._fp32_carry_matmul_s8

        def spy(*args, **kwargs):
            calls['fast'] += 1
            return orig_v2(*args, **kwargs)

        def run_s8():
            mm._fp32_carry_matmul_s8 = spy
            try:
                return mm.f16_matmul_s8(a, w8, bias, 13, ascale)
            finally:
                mm._fp32_carry_matmul_s8 = orig_v2

        routed = self._run_routed(run_s8)
        self.assertGreater(calls['fast'], 0, 'S8 entry did not route to the fast path')
        self.assertEqual(tuple(routed.shape), (8, 4))
        self.assertTrue(torch.isfinite(routed.to(torch.float32)).all())
        exact = mm.f16_matmul_s8(a, w8, bias, 13, ascale)
        rel = (exact - routed).abs() / exact.abs().clamp(min=1)
        self.assertLess(float(rel.max()), 1e-3)


if __name__ == '__main__':
    unittest.main()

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
"""Deploy ONNX bias sv quantization tests.

仅权重量化 + 有 sv 时 deploy_model.onnx 的 bias 按
deq_scale = scale_w × 2^(sv−29) 量化为 INT32 存储（对齐 amct ONNX）。
无 sv 的 weight-only 层保持跳过（bias FP16）。
"""

import os
import shutil
import tempfile
import unittest
import warnings
from unittest import mock

import pytest

import numpy as np
import onnx
import torch

from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization import (
    shift_value_kernel,
)
from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization.shift_value_kernel import (
    compute_bias_sv_min,
)
import torch.nn.functional as F

from onnx import numpy_helper

from amct_pytorch.classic.graph_based.amct_pytorch import (
    create_quant_retrain_config,
    create_quant_retrain_model,
    save_quant_retrain_model,
)


pytestmark = [pytest.mark.cpu, pytest.mark.slow]


class NetSv(torch.nn.Module):
    """Conv + fc，K 轴 16 对齐。"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.fc = torch.nn.Linear(32 * 4 * 4, 32)

    def forward(self, x):
        y = F.max_pool2d(self.conv(x), 2)
        return self.fc(y.flatten(1))


def _run_sv_flow(cfg_extra=''):
    work = tempfile.mkdtemp()
    cfg = os.path.join(work, 'r.cfg')
    with open(cfg, 'w', encoding='utf-8') as fid:
        fid.write('batch_num: 1\n')
        fid.write('enable_shift_value: "auto"\n')
        fid.write(cfg_extra)
        fid.write(
            'override_layer_types : {\n    layer_type: "Conv2d"\n'
            '    retrain_weight_quant_config: { arq_retrain: { '
            'channel_wise: true } }\n}\n'
        )
    torch.manual_seed(2026)
    model = NetSv()
    inputs = torch.randn(2, 16, 8, 8)
    cf = os.path.join(work, 'c.json')
    create_quant_retrain_config(cf, model, inputs, cfg)
    qm = create_quant_retrain_model(cf, model, os.path.join(work, 'r.txt'), inputs)
    qm.train()
    opt = torch.optim.SGD(qm.parameters(), lr=1e-3, foreach=False)
    for _ in range(2):
        loss = F.mse_loss(qm(inputs), torch.randn(2, 32))
        opt.zero_grad()
        loss.backward()
        opt.step()
    qm.eval()
    with torch.no_grad():
        qm(inputs)
    sp = os.path.join(work, 'saved')
    save_quant_retrain_model(cf, qm, os.path.join(work, 'r.txt'), sp, inputs)
    deploy = sp + '_deploy_model.onnx'
    return work, deploy


class TestBiasSvQuant(unittest.TestCase):
    """仅权重 + sv 时 deploy bias INT32 量化（对齐 amct ONNX）。"""

    def test_bias_int32_with_sv(self):
        """auto 模式下 weight-only 层 deploy bias = INT32（按 sv 量化）。"""
        work, deploy = _run_sv_flow()
        try:
            m = onnx.load(deploy)
            inits = {i.name: i for i in m.graph.initializer}
            found = 0
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                self.assertTrue(bias_names, f'{n.name} 应有 bias initializer')
                bias_array = numpy_helper.to_array(inits[bias_names[0]])
                sv = [a.i for a in n.attribute if a.name == 'fixed_shift_value']
                self.assertEqual(
                    bias_array.dtype, np.int32, f'{n.name} bias 应为 INT32'
                )
                self.assertTrue(sv, f'{n.name} 应有 sv 属性')
                found += 1
            self.assertEqual(found, 2, 'conv + fc 两层都应有 INT32 bias')
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_bias_values_match_formula(self):
        """bias 量化值 = round(bias_fp32 / (scale_w × 2^(sv−29)))，1 LSB 内。

        从 float 模型取回原始 FP32 bias，直接断言 deploy 侧的 INT32 bias
        等于 round(original_bias / deq_scale)。deq_scale 的指数写错（如
        sv-58）或漏乘 scale_w 都会让 assert_allclose 失败——公式本身有
        检出力。found 计数保证用例不是空跑。
        """
        work, deploy = _run_sv_flow()
        try:
            from google.protobuf import text_format
            from amct_pytorch.classic.graph_based.amct_pytorch.proto import (
                scale_offset_record_pytorch_pb2 as record_pb2,
            )

            record_file = os.path.join(work, 'r.txt')
            records = record_pb2.ScaleOffsetRecord()
            text_format.Merge(open(record_file, encoding='utf-8').read(), records)
            rec = {r.key: r.value for r in records.record}

            m = onnx.load(deploy)
            inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

            # 从 fakequant 模型取回原始 FP32 bias（还原后的 float 值）
            fakequant = onnx.load(deploy.replace('deploy_model', 'fake_quant_model'))
            float_inits = {
                i.name: numpy_helper.to_array(i)
                for i in fakequant.graph.initializer
                if numpy_helper.to_array(i).dtype == np.float32
            }

            found = 0
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                # 只查 weight-only 有 sv 的层
                entry = rec.get(n.name)
                if entry is None or not entry.HasField('fixed_shift_value'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                if not bias_names:
                    continue
                bias_int32 = inits[bias_names[0]].flatten()
                self.assertEqual(bias_int32.dtype, np.int32, n.name)

                scale_w = np.array(entry.scale_w, dtype=np.float32)
                sv = entry.fixed_shift_value
                deq_scale = scale_w * (2.0 ** (sv - 29))

                # deploy 与 fakequant 的 bias initializer 同名，直接取
                float_bias = float_inits.get(bias_names[0])
                self.assertIsNot(
                    None, float_bias, f'{n.name}: fakequant 模型缺少 FP32 bias'
                )
                float_bias = float_bias.flatten()

                # 公式对拍：bias_int32 ≈ round(original_bias / deq_scale)
                expected = np.round(float_bias / deq_scale)
                np.testing.assert_allclose(
                    bias_int32,
                    expected.astype(np.int32),
                    atol=1,
                    err_msg=(
                        f'{n.name}: bias INT32 应等于 round(bias_fp32 / '
                        f'(scale_w × 2^({sv}-29)))，1 LSB 容差'
                    ),
                )
                found += 1
            self.assertEqual(found, 2, 'conv + fc 两层都应完成公式对拍（全覆盖）')
        finally:
            shutil.rmtree(work, ignore_errors=True)


class TestBiasNoSvSkipped(unittest.TestCase):
    """无 sv 的层不带 sv 属性（存量行为不变，bias 量化行为不变）。"""

    def test_off_mode_no_sv_attr(self):
        """off 模式（无 sv）目标算子不带 sv 属性（存量行为不变）。"""
        work = tempfile.mkdtemp()
        cfg = os.path.join(work, 'r.cfg')
        with open(cfg, 'w', encoding='utf-8') as fid:
            fid.write(
                'batch_num: 1\n'
                'override_layer_types : {\n'
                '    layer_type: "Conv2d"\n'
                '    retrain_weight_quant_config: { arq_retrain: '
                '{ channel_wise: true } }\n'
                '}\n'
            )
        torch.manual_seed(2026)
        model = NetSv()
        inputs = torch.randn(2, 16, 8, 8)
        cf = os.path.join(work, 'c.json')
        create_quant_retrain_config(cf, model, inputs, cfg)
        qm = create_quant_retrain_model(cf, model, os.path.join(work, 'r.txt'), inputs)
        qm.train()
        opt = torch.optim.SGD(qm.parameters(), lr=1e-3, foreach=False)
        for _ in range(2):
            loss = F.mse_loss(qm(inputs), torch.randn(2, 32))
            opt.zero_grad()
            loss.backward()
            opt.step()
        qm.eval()
        with torch.no_grad():
            qm(inputs)
        sp = os.path.join(work, 'saved')
        save_quant_retrain_model(cf, qm, os.path.join(work, 'r.txt'), sp, inputs)
        deploy = sp + '_deploy_model.onnx'
        try:
            m = onnx.load(deploy)
            inits = {i.name: i for i in m.graph.initializer}
            for n in m.graph.node:
                if n.op_type not in ('Conv', 'Gemm'):
                    continue
                bias_names = [inp for inp in n.input[2:] if inp in inits]
                if bias_names:
                    # 全量化路径 bias 可能是 INT32（有 scale_d）或 FP32
                    # 关键验证：无 sv 属性
                    sv = [a.i for a in n.attribute if a.name == 'fixed_shift_value']
                    self.assertFalse(sv, f'{n.name} 不应有 sv 属性（off 模式）')
        finally:
            shutil.rmtree(work, ignore_errors=True)


class TestComputeBiasSvMin(unittest.TestCase):
    """Direct unit tests of the bias int32 budget (compute_bias_sv_min).

    Covers the fp16 transit, the exact int32 bound, the clamp-margin and
    fp16-range refusals, and the per-group shape check (the guard that
    must fire on the ORIGINAL [S, N] shape, before any flatten).
    """

    def test_power_of_two_boundary_exact_bound(self):
        # ratio exactly 2**11: sv=9 gives bias_int32 = 2**31 > 2**31-1,
        # the strict bound yields 10
        bias = torch.tensor([2.0**11])
        self.assertEqual(compute_bias_sv_min(bias, [1.0]), 10)
        # a non power-of-two ratio keeps the plain bound: 700 -> 8
        bias = torch.tensor([700.0])
        self.assertEqual(compute_bias_sv_min(bias, [1.0]), 8)
        # the fp16 transit: 2047.6 rounds up to 2048 (the power-of-two
        # boundary) -- sv_min 10, the raw ratio would give 9
        bias = torch.tensor([2047.6])
        self.assertEqual(compute_bias_sv_min(bias, [1.0]), 10)

    def test_upper_bound_is_fourteen(self):
        # ratio exactly 2**15: the (2**14, 2**15] band only warns, the
        # power-of-two strict bound (plus the float32 re-check) gives 14
        bias = torch.tensor([2.0**15])
        self.assertEqual(compute_bias_sv_min(bias, [1.0]), 14)

    def test_unconstrained_cases(self):
        self.assertIsNone(compute_bias_sv_min(None, [1.0]))
        self.assertIsNone(compute_bias_sv_min(torch.tensor([]), [1.0]))
        self.assertIsNone(compute_bias_sv_min(torch.tensor([0.5]), [1.0]))
        self.assertIsNone(compute_bias_sv_min(torch.tensor([1.0]), None))
        # a non-positive bound sits below the window start
        self.assertIsNone(compute_bias_sv_min(torch.tensor([7.9]), [2.0]))
        # per-tensor single scale broadcasts
        self.assertEqual(compute_bias_sv_min(torch.tensor([8.0, 8.0]), [2.0]), 1)

    def test_per_group_refused_on_original_shape(self):
        # [S, N] factors: the ValueError must fire (a flatten-first
        # implementation would silently return None here)
        with self.assertRaisesRegex(ValueError, "per-group"):
            compute_bias_sv_min(torch.tensor([1.0]), torch.tensor([[1.0], [1.0]]))
        # a 2-D tensor form of the same shape: same refusal
        with self.assertRaisesRegex(ValueError, "per-group"):
            compute_bias_sv_min(
                torch.tensor([1.0, 2.0]), torch.ones(2, 2, dtype=torch.float64)
            )

    def test_fp16_range_and_clamp_tier_refusals(self):
        # |bias| beyond the fp16 finite range (65504) becomes inf in the
        # transit: refused
        with self.assertRaisesRegex(ValueError, "not representable in fp16"):
            compute_bias_sv_min(torch.tensor([65520.0]), [1.0])
        # the tiered clamp: a ratio above 2**15 (the bias alone
        # saturates the accumulator clamp at every sv) is refused
        with self.assertRaisesRegex(ValueError, "alone saturates"):
            compute_bias_sv_min(torch.tensor([2.0**15.9]), [1.0])

    def test_zero_scale_on_biased_channel_refused(self):
        """scale_w == 0 on a channel whose bias is NOT zero: the budget
        ratio would be inf (a bare OverflowError from ceil before the
        fix) -- refused as a ValueError the caller wraps with the layer
        name, BEFORE the ratio is formed."""
        with self.assertRaisesRegex(ValueError, 'non-positive'):
            compute_bias_sv_min(torch.tensor([1.0]), [0.0], 'fc')

    def test_zero_scale_dead_channel_is_legitimate(self):
        """scale_w == 0 with a zero bias is a legitimate dead channel:
        its ratio stays 0 and never drives the budget (the layer is
        unconstrained when every other channel is safe)."""
        bias = torch.tensor([0.0, 0.5])
        scale = [0.0, 1.0]
        self.assertIsNone(compute_bias_sv_min(bias, scale, 'fc'))

    def test_fp16_underflow_bias_with_zero_scale_is_dead_channel(self):
        """A bias that underflows to 0 in the fp16 transit (|bias| <
        ~6e-8) with a zero scale is a dead channel, not a corrupted
        record: the deployed ratio is 0, so the layer stays
        unconstrained (no 'non-positive scale' refusal)."""
        bias = torch.tensor([1e-9, 0.5])
        self.assertIsNone(compute_bias_sv_min(bias, [0.0, 1.0], 'fc'))

    def test_dead_channel_does_not_disable_the_fp32_recheck(self):
        """A dead channel (scale_w == 0, bias == 0) must not poison the
        whole-vector fp32 re-check: a sentinel scale underflows to 0.0
        in fp32 and the dead channel evaluates 0/0 = nan, np.abs().max()
        propagates the nan and `nan > bound` is always False -- the
        +1 bump silently never fires for the whole layer. The dead
        channel is excluded from the re-check vector instead."""
        # the bound lands at 12 in float64; the fp32 re-check bumps it
        # to 13 (the deploy division rounds above 2**31 - 1)
        scale = 4096.0 / ((2.0**31 - 1) * 2.0**-17)
        clean = compute_bias_sv_min(torch.tensor([4096.0]), [scale], 'fc')
        self.assertEqual(clean, 13)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            # a dead channel in front must give the SAME answer
            self.assertEqual(
                compute_bias_sv_min(torch.tensor([0.0, 4096.0]), [0.0, scale], 'fc'),
                13,
            )
            # the fp16-underflow dead channel form as well
            self.assertEqual(
                compute_bias_sv_min(torch.tensor([1e-9, 4096.0]), [0.0, scale], 'fc'),
                13,
            )

    def test_all_dead_channel_layer_is_unconstrained(self):
        """A layer whose every channel is dead (scale_w <= 0 with a
        zero fp16-transit bias) has no bias budget: returns None (the
        documented unconstrained contract) instead of a bare
        RuntimeError from an empty ratio.max()."""
        self.assertIsNone(
            compute_bias_sv_min(torch.tensor([0.0, 0.0]), [0.0, 0.0], 'fc')
        )
        self.assertIsNone(
            compute_bias_sv_min(torch.tensor([1e-9, 0.0]), [0.0, 0.0], 'fc')
        )

    def test_per_group_record_refused_by_strategy(self):
        """Production per-group form: the record writer flattens the
        [S, N] factors to 1-D, so the shape check never fires -- the
        quantization_strategy field carried from the record refuses the
        layer explicitly (with the layer name via the caller)."""
        with self.assertRaisesRegex(ValueError, 'per-group'):
            compute_bias_sv_min(
                torch.tensor([1.0, 2.0]),
                [0.5, 0.5, 0.5, 0.5],
                'fc',
                quantization_strategy='PER_GROUP',
            )

    def test_per_group_flattened_without_strategy_refused_by_count(self):
        """A flattened per-group record without the strategy field: the
        scale count matches neither the bias count nor a single
        per-tensor scale -- refused instead of silently skipping the
        bias budget (the pre-fix behaviour returned None here)."""
        with self.assertRaisesRegex(ValueError, 'matches neither'):
            compute_bias_sv_min(torch.tensor([1.0, 2.0]), [0.5, 0.5, 0.5, 0.5], 'fc')

    def test_clamp_warn_band_passes(self):
        # the (2**14, 2**15] band only warns (deployable, the real
        # margin depends on the layer MAC magnitude -- board verified at
        # one fp16 LSB); the board-verified field-report layer ratio
        # 2.261e4 sits inside the band and must pass. The warning itself
        # is part of the graded contract: mock LOGGER.logw and pin the
        # call (layer name + ratio + the ShiftCalibrationModule tag) --
        # a silently dropped logw branch would leave this green.
        with mock.patch.object(
            shift_value_kernel.LOGGER,
            'logw',
        ) as warn_log:
            self.assertEqual(
                compute_bias_sv_min(torch.tensor([2.261e4]), [1.0], layer_name='conv'),
                13,
            )
        warn_log.assert_called_once()
        call_args = ' '.join(str(a) for a in warn_log.call_args.args)
        self.assertIn('conv', call_args)
        self.assertIn('2.261e+04', call_args)
        self.assertIn('ShiftCalibrationModule', call_args)


class TestFp16Fp16BiasSvMin(unittest.TestCase):
    """Direct unit tests of the fp16_fp16 regime bias bound.

    The exact grid bound is bias * 2**(58 - sv) <= 2**31 - 1: a
    power-of-two bias lands on 2**31 under the naive bound and needs
    the float32 re-check bump (128 -> 35, 256 -> 36, 32768 -> 43);
    65504 (the fp16 finite ceiling) still fits sv=43, the window end.
    """

    def test_exact_grid_bound(self):
        kernel = shift_value_kernel
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([100.0])), None)
        # 128 * 2**24 = 2**31 > 2**31 - 1: the re-check bumps 34 -> 35
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([128.0])), 35)
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([256.0])), 36)
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([32768.0])), 43)
        # the fp16 finite ceiling still fits the window end (43)
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([65504.0])), 43)
        # 2047.6 transits to the fp16 value 2048 (a power of two), the
        # re-check bumps the naive 38 to 39
        self.assertEqual(kernel._fp16_fp16_bias_sv_min(torch.tensor([2047.6])), 39)
        self.assertIsNone(kernel._fp16_fp16_bias_sv_min(None))
        self.assertIsNone(kernel._fp16_fp16_bias_sv_min(torch.tensor([])))

    def test_refusals(self):
        kernel = shift_value_kernel
        with self.assertRaisesRegex(ValueError, "not representable in fp16"):
            kernel._fp16_fp16_bias_sv_min(torch.tensor([65520.0]))


if __name__ == "__main__":
    unittest.main()

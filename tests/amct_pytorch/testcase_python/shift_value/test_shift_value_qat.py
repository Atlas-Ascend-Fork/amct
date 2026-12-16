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
"""Unit tests of the shift-value-aware QAT (single-op QAT side).

Covers the design contract of the ``*FixedPoint`` operators:

- the regime default fixed_shift_value (42 / 13, QAT never searches)
- the training forward carries the fixed shift error (output differs
  from the float reference) while STE keeps the gradient flowing to
  the weight
- the full-quantization single-op QAT must not carry a fixed_shift_value
- unaligned reduction sizes are SIMULATED, not bypassed: every fp16fixed
  kernel zero pads the reduction axis up to the 16-element tile grid and
  the padding contributes nothing to the MAC, so a 17-wide Linear or a
  3-channel RGB first conv keeps the fixed shift error in training
  (the record / deploy attribute then matches what was trained)
- the ONNX export of both fixed shift value modes: shift-only exports
  a plain float graph, weight-only marks the INT8 weight with Q/DQ on
  every torch version (with the emission API the markers come from the
  exporter, without it the traced ARQ weight pseudo-quant's own ONNX
  symbolic produces the identical nodes -- the export never depends
  on the torch version)
"""

import os
import tempfile
import unittest

import pytest
import torch

from amct_pytorch.classic.graph_based.amct_pytorch.common.shift_value.const import (
    FP16_FP16,
    FP16_INT8,
    default_shift_value,
)
from amct_pytorch.classic.graph_based.amct_pytorch.common.shift_value.fake_quant import (
    conv2d_shift_value_fake_quant,
    linear_shift_value_fake_quant,
)
from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization.fixed_ops import (
    Conv2dQATFixedPoint,
    ConvTranspose2dQATFixedPoint,
    LinearQATFixedPoint,
)
from amct_pytorch.classic.graph_based.amct_pytorch.nn.module.quantization.linear import (
    LinearQAT,
)

LINEAR_QUANT_CONF = {
    'retrain_data_config': {'clip_min': -1.0, 'clip_max': 1.0},
    'retrain_weight_config': {'dst_type': 'INT8', 'channel_wise': False},
}

pytestmark = [pytest.mark.cpu, pytest.mark.slow]


class TestDefaultShiftValue(unittest.TestCase):
    """default_shift_value of the QAT regimes."""

    def test_fp16_fp16_default(self):
        self.assertEqual(default_shift_value(FP16_FP16), 42)

    def test_fp16_int8_default(self):
        self.assertEqual(default_shift_value(FP16_INT8), 13)

    def test_unknown_regime_fails_fast(self):
        """None / a typo must raise, not silently return 42."""
        for bad in (None, 'fp16', 'FP16_FP16', ''):
            with self.assertRaises(ValueError):
                default_shift_value(bad)


class TestUnalignedReductionSimulated(unittest.TestCase):
    """Unaligned reduction sizes are simulated (kernels zero pad the tail).

    The fp16fixed kernels pad the reduction axis up to the 16-element
    tile grid with zeros (matmul: ``_align_and_broadcast``, conv /
    conv transpose: the im2col channel padding), and the padding adds
    nothing to the MAC -- so no layer type or shape skips the fixed
    shift simulation: an unsupported configuration fails fast
    (NotImplementedError) instead of silently bypassing (a bypassed
    layer would still get the regime default fixed_shift_value in the
    record, leaving train and deploy semantics inconsistent).
    """

    def _check_simulated(self, qat, float_module, inputs):
        inputs = inputs.clone().requires_grad_(True)
        output = qat(inputs)
        output.sum().backward()
        with torch.no_grad():
            reference = float_module(inputs)
        self.assertTrue(torch.isfinite(output).all())
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the unaligned layer must carry the shift simulation',
        )
        self.assertIsNotNone(inputs.grad)
        return output

    def test_fp16_int8_unaligned_linear(self):
        """weight-only mode (FixedPoint) on the 17-wide reduction."""
        linear = torch.nn.Linear(17, 8)
        qat = LinearQATFixedPoint.from_float(
            linear,
            config={
                'retrain_weight_config': {'dst_type': 'INT8', 'channel_wise': True}
            },
        )
        self.assertEqual(qat.shift_value_regime, FP16_INT8)
        self._check_simulated(qat, linear, torch.randn(1, 17))

    def test_fp16_fp16_unaligned_linear(self):
        """shift-only mode (FixedPoint) on the 17-wide reduction."""
        linear = torch.nn.Linear(17, 8)
        qat = LinearQATFixedPoint.from_float(linear)
        self.assertEqual(qat.shift_value_regime, FP16_FP16)
        self._check_simulated(qat, linear, torch.randn(1, 17))

    def test_fp16_fp16_rgb_first_conv(self):
        """The 3-channel RGB first conv (reduction 3*3*3 = 27)."""
        conv = torch.nn.Conv2d(3, 8, 3, padding=1)
        qat = Conv2dQATFixedPoint.from_float(conv)
        self.assertEqual(qat.shift_value_regime, FP16_FP16)
        self._check_simulated(qat, conv, torch.randn(2, 3, 8, 8))

    def test_fp16_fp16_grouped_conv_transpose(self):
        """convt with in_channels // groups = 3 (reduction 3*3*3 = 27)."""
        convt = torch.nn.ConvTranspose2d(6, 8, 3, padding=1, groups=2)
        qat = ConvTranspose2dQATFixedPoint.from_float(convt)
        self.assertEqual(qat.shift_value_regime, FP16_FP16)
        self._check_simulated(qat, convt, torch.randn(1, 6, 8, 8))

    def test_unaligned_linear_equals_zero_padded(self):
        """Zero padding the reduction axis does not change the MAC.

        sim(x, w) with K=17 must equal sim([x | 0], [w | 0]) with K=32:
        the kernel pads K up to the same tile grid internally and the
        zero tail contributes nothing -- the exact contract that makes
        the unaligned shapes above simulatable.
        """
        torch.manual_seed(2026)
        weight = torch.randn(8, 17) * 0.1
        bias = torch.randn(8) * 0.1
        inputs = torch.randn(3, 17)
        sv = default_shift_value(FP16_FP16)
        out_unaligned = linear_shift_value_fake_quant(
            inputs, weight, bias, sv, FP16_FP16
        )
        out_padded = linear_shift_value_fake_quant(
            torch.cat([inputs, torch.zeros(3, 15)], dim=1),
            torch.cat([weight, torch.zeros(8, 15)], dim=1),
            bias,
            sv,
            FP16_FP16,
        )
        self.assertTrue(
            torch.equal(out_unaligned, out_padded),
            'the zero tail of the padded tile must not change the MAC',
        )


class TestFakeQuantKernels(unittest.TestCase):
    """Direct kernel-level checks of the shared simulation functions."""

    def _linear_kernel(self, regime):
        torch.manual_seed(2026)
        weight = torch.randn(32, 64) * 0.1
        bias = torch.randn(32) * 0.1
        module = torch.nn.Linear(64, 32)
        module.weight.data, module.bias.data = weight, bias
        inputs = torch.randn(2, 64)
        out = linear_shift_value_fake_quant(
            inputs,
            weight,
            bias,
            default_shift_value(regime),
            regime,
            module,
            None
            if regime == FP16_FP16
            else {
                'scale_w': (weight.abs().max(dim=1).values / 127).tolist(),
                'offset_w': [0.0] * 32,
                'wts_type': 'INT8',
            },
        )
        reference = module(inputs)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.allclose(out, reference))

    def test_linear_fp16_fp16_kernel(self):
        self._linear_kernel(FP16_FP16)

    def test_linear_fp16_int8_kernel(self):
        self._linear_kernel(FP16_INT8)

    def test_conv2d_int_padding_kernel(self):
        """The kernel-level attrs may carry a plain int padding."""
        torch.manual_seed(2026)
        weight = torch.randn(8, 16, 3, 3) * 0.05
        inputs = torch.randn(1, 16, 8, 8)
        out = conv2d_shift_value_fake_quant(
            inputs,
            weight,
            None,
            {'stride': (1, 1), 'padding': 1, 'dilation': (1, 1), 'groups': 1},
            default_shift_value(FP16_FP16),
            FP16_FP16,
        )
        reference = torch.nn.functional.conv2d(inputs, weight, padding=1)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.allclose(out, reference))


class TestFixedPointFailFast(unittest.TestCase):
    """ste.py fail-fast on unsupported module types (recovered)."""

    def test_unknown_module_type_raises(self):
        from amct_pytorch.classic.graph_based.amct_pytorch.common.shift_value.ste import (
            apply_shift_value_fake_quant,
        )

        module = torch.nn.Conv1d(4, 8, 3)
        inputs = torch.randn(2, 4, 16)
        proxy = module(inputs)
        with self.assertRaisesRegex(NotImplementedError, 'no fp16fixed simulation'):
            apply_shift_value_fake_quant(module, inputs, proxy, 'fp16_fp16', 42)


class TestFixedPointShiftOnly(unittest.TestCase):
    """*FixedPoint shift-only (FP16*FP16, fixed shift value 42) forward + backward."""

    def test_linear(self):
        linear = torch.nn.Linear(64, 32)
        qat = LinearQATFixedPoint.from_float(linear)
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        inputs = torch.randn(2, 64, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)
        with torch.no_grad():
            reference = linear(inputs)
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the shift-only forward must carry the fixed shift error',
        )

    def test_conv2d(self):
        """3-channel RGB first conv: the unaligned reduction (3*3*3=27)
        is simulated, the forward carries the fixed shift error and the
        backward reaches the weight."""
        conv = torch.nn.Conv2d(3, 8, 3, padding=1)
        qat = Conv2dQATFixedPoint.from_float(conv)
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        inputs = torch.randn(2, 3, 8, 8, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(qat.weight.grad, 'the conv backward must reach the weight')
        with torch.no_grad():
            reference = conv(inputs)
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the shift-only conv forward must carry the fixed shift error',
        )

    def test_conv_transpose2d(self):
        """groups=2 convt (in_channels // groups = 3, reduction 3*3*3=27):
        the unaligned grouped reduction is simulated, the forward carries
        the fixed shift error and the backward reaches the weight."""
        convt = torch.nn.ConvTranspose2d(6, 8, 3, padding=1, groups=2)
        qat = ConvTranspose2dQATFixedPoint.from_float(convt)
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        inputs = torch.randn(1, 6, 8, 8, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(
            qat.weight.grad, 'the convT backward must reach the weight'
        )
        with torch.no_grad():
            reference = convt(inputs)
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the shift-only convT forward must carry the fixed shift error',
        )

    def test_shift_only_allows_retrain_enable_false(self):
        """shift-only + retrain_enable=False stays a valid combination (the
        pre-FixedPoint 'all' regime semantics): the STE still injects the
        fixed-point error -- only weight-only requires retrain_enable=True."""
        linear = torch.nn.Linear(64, 32)
        qat = LinearQATFixedPoint.from_float(linear, config={'retrain_enable': False})
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        inputs = torch.randn(2, 64, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)
        with torch.no_grad():
            reference = linear(inputs)
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the fixed-point error must be injected with retrain_enable=False',
        )


class TestFixedPointRetrainEnableGuard(unittest.TestCase):
    """weight-only mode with retrain_enable=False fails fast."""

    def test_retrain_enable_false_rejected(self):
        with self.assertRaisesRegex(ValueError, 'retrain_enable=True'):
            LinearQATFixedPoint.from_float(
                torch.nn.Linear(64, 32),
                config={
                    'retrain_enable': False,
                    'retrain_weight_config': {
                        'dst_type': 'INT8',
                        'channel_wise': True,
                    },
                },
            )

    def test_dst_type_int4_rejected(self):
        with self.assertRaisesRegex(ValueError, 'INT8'):
            LinearQATFixedPoint.from_float(
                torch.nn.Linear(64, 32),
                config={
                    'retrain_weight_config': {
                        'dst_type': 'INT4',
                        'channel_wise': True,
                    },
                },
            )


class TestFixedOperators(unittest.TestCase):
    """*FixedPoint QAT operators: fixed shift value via class replacement."""

    def test_linear_weight_only(self):
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32),
            config={
                'retrain_weight_config': {
                    'dst_type': 'INT8',
                    'channel_wise': True,
                },
            },
        )
        self.assertEqual(qat.shift_value_regime, 'fp16_int8')
        self.assertEqual(qat.fixed_shift_value, 13)
        inputs = torch.randn(2, 64, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)

    def test_linear_shift_only(self):
        qat = LinearQATFixedPoint.from_float(torch.nn.Linear(64, 32))
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        inputs = torch.randn(2, 64, requires_grad=True)
        output = qat(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)

    def test_conv2d_weight_only(self):
        qat = Conv2dQATFixedPoint.from_float(
            torch.nn.Conv2d(16, 32, 3, padding=1),
            config={
                'retrain_weight_config': {
                    'dst_type': 'INT8',
                    'channel_wise': True,
                },
            },
        )
        self.assertEqual(qat.shift_value_regime, 'fp16_int8')
        output = qat(torch.randn(1, 16, 8, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_conv2d_shift_only(self):
        qat = Conv2dQATFixedPoint.from_float(torch.nn.Conv2d(16, 32, 3, padding=1))
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        output = qat(torch.randn(1, 16, 8, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_convt_weight_only(self):
        qat = ConvTranspose2dQATFixedPoint.from_float(
            torch.nn.ConvTranspose2d(16, 16, 3, padding=1),
            config={
                'retrain_weight_config': {
                    'dst_type': 'INT8',
                    'channel_wise': True,
                },
            },
        )
        self.assertEqual(qat.shift_value_regime, 'fp16_int8')
        output = qat(torch.randn(1, 16, 8, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_convt_shift_only(self):
        qat = ConvTranspose2dQATFixedPoint.from_float(
            torch.nn.ConvTranspose2d(16, 16, 3, padding=1)
        )
        self.assertEqual(qat.shift_value_regime, 'fp16_fp16')
        self.assertEqual(qat.fixed_shift_value, 42)
        output = qat(torch.randn(1, 16, 8, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_full_quant_rejected(self):
        """Activation + weight quant is a regular QAT case, not a fixed shift value mode."""
        with self.assertRaisesRegex(ValueError, 'full-quantization'):
            LinearQATFixedPoint.from_float(
                torch.nn.Linear(64, 32),
                config={
                    'retrain_data_config': {'dst_type': 'INT8'},
                    'retrain_weight_config': {'dst_type': 'INT8'},
                },
            )

    def test_plain_operators_unchanged(self):
        """The plain QAT operators without the Fixed class stay off."""
        qat = LinearQAT.from_float(
            torch.nn.Linear(64, 32),
            config={
                'retrain_weight_config': {
                    'dst_type': 'INT8',
                    'channel_wise': True,
                },
            },
        )
        self.assertIsNone(qat.shift_value_regime)
        self.assertIsNone(qat.fixed_shift_value)


class TestRemovedShiftValueKey(unittest.TestCase):
    """The removed enable_shift_value config key fails fast, not silently.

    The key had a validated read path before the *FixedPoint classes; a
    silently ignored value would leave the user believing the fixed shift value
    simulation is on while no fixed shift error is injected at all.
    """

    def test_key_rejected_with_pointer_to_fixed_point(self):
        with self.assertRaisesRegex(ValueError, 'FixedPoint'):
            LinearQAT.from_float(
                torch.nn.Linear(64, 32),
                config={'enable_shift_value': 'oops'},
            )


class TestExplicitGranularityIsWeightOnly(unittest.TestCase):
    """An explicitly configured granularity IS a weight-only request.

    The LinearQAT constructor auto-fills ``retrain_weight_config =
    {'channel_wise': False}` (so that exact dict carries no user intent),
    but an explicit ``channel_wise: True`` is the pre-FixedPoint way to
    express weight-only and must not be silently judged shift-only.
    """

    def test_channel_wise_true_is_weight_only(self):
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32),
            config={'retrain_weight_config': {'channel_wise': True}},
        )
        self.assertEqual(qat.shift_value_regime, FP16_INT8)
        self.assertEqual(qat.fixed_shift_value, 13)
        qat(torch.randn(2, 64))
        self.assertTrue(torch.isfinite(qat.wts_scales).all())

    def test_auto_filled_default_is_shift_only(self):
        """{'channel_wise': False} equals the auto-fill: shift-only."""
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32),
            config={'retrain_weight_config': {'channel_wise': False}},
        )
        self.assertEqual(qat.shift_value_regime, FP16_FP16)
        self.assertEqual(qat.fixed_shift_value, 42)


class TestGraphQatShiftValueFallback(unittest.TestCase):
    """The graph-mode QAT wrapper falls back to the regime default when
    the common_config carries a regime but no explicit fixed_shift_value
    (the config assembly layer always fills it; the fallback guards
    direct common_config callers)."""

    def _make_wrapper(self, shift_value_regime):
        from types import SimpleNamespace

        from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.recorder.recorder import (
            Recorder,
        )
        from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.retrain_quant import (
            RetrainQuant,
        )

        quant_module = SimpleNamespace(
            common_config={
                'shift_value_regime': shift_value_regime,
                'fixed_shift_value': None,
                'device': 'cpu',
            },
            act_config={},
            num_scales=1,
            wts_scales=torch.zeros(1),
            wts_offsets=torch.zeros(1),
            acts_scale=torch.zeros(1),
            acts_offset=torch.zeros(1),
            acts_comp_reuse=None,
        )
        record_file = tempfile.NamedTemporaryFile(suffix='.txt', delete=False)
        record_file.close()
        self.addCleanup(os.remove, record_file.name)
        return RetrainQuant(quant_module, Recorder(record_file.name))

    def test_fp16_int8_falls_back_to_default_13(self):
        wrapper = self._make_wrapper(FP16_INT8)
        self.assertEqual(wrapper.fixed_shift_value, 13)
        self.assertFalse(wrapper.do_init)

    def test_fp16_fp16_falls_back_to_default_42(self):
        wrapper = self._make_wrapper(FP16_FP16)
        self.assertEqual(wrapper.fixed_shift_value, 42)
        self.assertFalse(wrapper.do_init)


class TestFixedPointExport(unittest.TestCase):
    """The ONNX export of both fixed shift value modes.

    - shift-only (FP16*FP16): the deployment artifact is the plain float
      op -- the board runs the default fixed shift value 42 fp16fixed pipeline, so the
      exported graph carries no Q/DQ and no sv node, and the STE is
      bypassed (is_dynamo_export covers the Dynamo exporter AND the
      default (non-Dynamo) tracer).
    - weight-only (FP16*INT8): the INT8 weight is marked with Q/DQ on
      every torch version (the emission API or the traced AR weight
      pseudo-quant's own ONNX symbolic -- the graph form is identical),
      and the not-yet-trained module fails fast on the uncomputed
      factors.
    """

    def _export(self, model, inputs, dynamo=False):
        fd, onnx_file = tempfile.mkstemp(suffix='.onnx')
        os.close(fd)
        self.addCleanup(os.remove, onnx_file)
        torch.onnx.export(model, (inputs,), onnx_file, dynamo=dynamo)
        import onnx

        return onnx.load(onnx_file)

    def test_shift_only_exports_plain_float_graph(self):
        """Legacy JIT tracer: the graph is a plain float Gemm."""
        qat = LinearQATFixedPoint.from_float(torch.nn.Linear(64, 32))
        inputs = torch.randn(2, 64)
        qat(inputs)  # a training forward first (factors / state)
        model = self._export(qat, inputs)
        ops = [node.op_type for node in model.graph.node]
        self.assertIn('Gemm', ops)
        self.assertNotIn('QuantizeLinear', ops)
        self.assertNotIn('DequantizeLinear', ops)

    def test_shift_only_exports_plain_float_graph_dynamo(self):
        """Dynamo exporter: the same plain float graph.

        The Dynamo exporter itself needs onnxscript -- skip when the
        environment does not carry it (the routing under test is the
        module-side branch, covered by the default-tracer test above).
        """
        pytest.importorskip('onnxscript', reason='the Dynamo exporter needs onnxscript')
        qat = LinearQATFixedPoint.from_float(torch.nn.Linear(64, 32))
        inputs = torch.randn(2, 64)
        qat(inputs)
        model = self._export(qat, inputs, dynamo=True)
        ops = [node.op_type for node in model.graph.node]
        self.assertIn('Gemm', ops)
        self.assertNotIn('QuantizeLinear', ops)
        self.assertNotIn('DequantizeLinear', ops)

    def test_shift_only_retrain_enable_false_exports_float(self):
        """The pre-FixedPoint 'all' regime semantics: retrain_enable=False
        exported a clean float graph and must keep doing so."""
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32), config={'retrain_enable': False}
        )
        inputs = torch.randn(2, 64)
        qat(inputs)
        model = self._export(qat, inputs)
        ops = [node.op_type for node in model.graph.node]
        self.assertIn('Gemm', ops)
        self.assertNotIn('QuantizeLinear', ops)

    def test_weight_only_export_routes_to_weight_qdq(self):
        """After a training forward the weight export never depends on
        the torch version: with the Q/DQ emission API the graph carries
        the weight Q/DQ; without it the equivalent traced pseudo-quant
        path runs (the amct ONNX side conversion derives the int8
        weight and the dequant factors from it) -- both produce a
        loadable Gemm graph without any version gate."""
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32),
            config={
                'retrain_weight_config': {'dst_type': 'INT8', 'channel_wise': True}
            },
        )
        inputs = torch.randn(2, 64)
        qat(inputs)
        model = self._export(qat, inputs)
        ops = [node.op_type for node in model.graph.node]
        self.assertIn('Gemm', ops)
        # both paths mark the INT8 weight: the dynamo path emits the
        # Q/DQ directly, the traced path via the ARQ weight pseudo-
        # quant's own ONNX symbolic -- the graph form is identical
        self.assertIn('QuantizeLinear', ops, 'the weight Q/DQ must be present')

    def test_torch_compile_keeps_the_fixed_shift_simulation(self):
        """torch.compile must NOT take the export route: is_dynamo_export
        has no torch.onnx exporter frame to find under a plain compile,
        so the traced forward keeps the fixed shift simulation. A false
        positive here would silently route the compiled module through
        the export branch (plain float, no fixed shift error)."""
        qat = LinearQATFixedPoint.from_float(torch.nn.Linear(16, 8))
        inputs = torch.randn(2, 16, requires_grad=True)
        reference = torch.nn.functional.linear(inputs, qat.weight, qat.bias)
        compiled = torch.compile(qat)
        output = compiled(inputs)
        output.sum().backward()
        self.assertIsNotNone(inputs.grad)
        with torch.no_grad():
            reference = torch.nn.functional.linear(inputs, qat.weight, qat.bias)
        self.assertFalse(
            torch.allclose(output.detach(), reference),
            'the compiled forward must carry the fixed shift error',
        )

    def test_weight_only_untrained_export_fails_fast(self):
        """Exporting before any forward fails on the uncomputed factors,
        not on garbage Q/DQ scales."""
        qat = LinearQATFixedPoint.from_float(
            torch.nn.Linear(64, 32),
            config={
                'retrain_weight_config': {'dst_type': 'INT8', 'channel_wise': True}
            },
        )
        with self.assertRaisesRegex(
            RuntimeError, 'Weight quant factors are not computed yet'
        ):
            self._export(qat, torch.randn(2, 64))


if __name__ == '__main__':
    unittest.main()
